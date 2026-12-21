"""Summarize actual CSV histories; failed trials remain in denominators."""
import argparse
import csv
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from campaign_spec import DATASETS, OPTIMIZERS, SWEEPS


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    values = np.asarray([value for value in values if value is not None], dtype=float)
    values = values[np.isfinite(values)]
    return {"n": len(values), "mean": float(values.mean()) if len(values) else None,
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "median": float(np.median(values)) if len(values) else None}


def main(root):
    plan = read(root / "plan.json")
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    rows, histories = [], {}
    for job in plan["trials"]:
        folder = root / "runs" / job["id"]
        metrics, terminal = read(folder / "metrics.json"), read(folder / "terminal.json")
        row = dict(job["config"], id=job["id"], groups=";".join(job["groups"]),
                   status="complete" if metrics else (terminal or {}).get("status", "pending"))
        if metrics:
            for field in ("best_epoch", "best_val_mae", "best_val_rmse", "test_mae", "test_rmse",
                          "final_train_mse_standardized", "final_val_mae", "final_val_rmse",
                          "total_train_seconds", "total_wall_seconds", "total_updates", "peak_device_memory_gib"):
                row[field] = metrics.get(field)
        history = folder / "history.csv"
        if history.exists():
            with history.open(newline="") as handle:
                records = [{key: float(value) for key, value in item.items()} for item in csv.DictReader(handle)]
            histories[job["id"]] = records
            if records:
                losses = np.array([item["train_mse_standardized"] for item in records])
                validation = np.array([item["val_mae"] for item in records])
                row["epochs_recorded"] = len(records)
                row["mean_epoch_val_mae"] = float(validation.mean())
                row["mean_epoch_train_mse"] = float(losses.mean())
                row["last10_val_mae_change"] = float(validation[-1] - validation[max(0, len(validation) - 10)])
                row["best_val_in_last5"] = bool(metrics and metrics["best_epoch"] > 45)
        rows.append(row)
    table(output / "runs.csv", rows)
    summary, sensitivity, pairs = [], [], []
    for task in DATASETS:
        task_rows = [row for row in rows if row["task"] == task]
        for optimizer in OPTIMIZERS:
            group = [row for row in task_rows if row["optimizer"] == optimizer and "main" in row["groups"].split(";")]
            complete = [row for row in group if row["status"] == "complete"]
            result = {"task": task, "optimizer": optimizer, "planned": len(group), "complete": len(complete),
                      "failed": sum(row["status"] not in {"complete", "pending"} for row in group)}
            for metric in ("test_mae", "test_rmse", "best_val_mae", "final_val_mae", "mean_epoch_val_mae", "total_wall_seconds"):
                result.update({f"{metric}_{key}": value for key, value in describe([row.get(metric) for row in complete]).items()})
            summary.append(result)
            for axis, values in SWEEPS.items():
                field = ("beta1" if optimizer in ("adamw", "nadamw") else "momentum") if axis == "momentum_or_beta1" else axis
                for value in values:
                    group = [row for row in task_rows if row["optimizer"] == optimizer
                             and f"sensitivity:{axis}" in row["groups"].split(";") and row[field] == value]
                    successful = [row for row in group if row["status"] == "complete"]
                    result = {"task": task, "optimizer": optimizer, "axis": axis, "value": value,
                              "planned": len(group), "complete": len(successful),
                              "failed": sum(row["status"] not in {"complete", "pending"} for row in group)}
                    for metric in ("best_val_mae", "final_val_mae", "mean_epoch_val_mae", "total_updates", "total_wall_seconds"):
                        result.update({f"{metric}_{key}": item for key, item in describe([row.get(metric) for row in successful]).items()})
                    sensitivity.append(result)
        for left, right in combinations(OPTIMIZERS, 2):
            data = {}
            for optimizer in (left, right):
                data[optimizer] = {(row["fold"], row["seed"]): row["test_mae"] for row in task_rows
                                   if row["optimizer"] == optimizer and "main" in row["groups"].split(";")
                                   and row["status"] == "complete" and row.get("test_mae") is not None}
            common = sorted(set(data[left]) & set(data[right]))
            if not common:
                continue
            by_fold = defaultdict(list)
            for fold, seed in common:
                by_fold[fold].append(data[left][fold, seed] - data[right][fold, seed])
            fold_values = [np.asarray(values) for values in by_fold.values()]
            rng = np.random.default_rng(20261113)
            bootstrap = [np.mean([rng.choice(fold_values[index], size=len(fold_values[index]), replace=True).mean()
                                 for index in rng.integers(0, len(fold_values), size=len(fold_values))]) for _ in range(2000)]
            lo, hi = np.quantile(bootstrap, [0.025, 0.975])
            pairs.append({"task": task, "left": left, "right": right, "matched_pairs": len(common),
                          "folds": len(by_fold), "mean_test_mae_difference": float(np.mean([v.mean() for v in fold_values])),
                          "hierarchical_bootstrap_ci95_low": float(lo), "hierarchical_bootstrap_ci95_high": float(hi),
                          "interpretation": "left minus right; negative favors left; resample folds then paired seeds"})
    table(output / "main_summary.csv", summary)
    table(output / "sensitivity_summary.csv", sensitivity)
    table(output / "main_pairwise.csv", pairs)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for task in DATASETS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        plotted = False
        for optimizer in OPTIMIZERS:
            series = [histories[row["id"]] for row in rows if row["task"] == task and row["optimizer"] == optimizer
                      and "main" in row["groups"].split(";") and row["status"] == "complete" and row["id"] in histories]
            if not series:
                continue
            plotted = True
            for axis, metric in zip(axes, ("train_mse_standardized", "val_mae")):
                array = np.array([[item[metric] for item in history] for history in series])
                epochs = np.arange(1, array.shape[1] + 1)
                axis.plot(epochs, array.mean(axis=0), label=f"{optimizer} (n={len(series)})")
                axis.fill_between(epochs, np.quantile(array, .25, axis=0), np.quantile(array, .75, axis=0), alpha=.15)
                axis.set_xlabel("Epoch")
                axis.set_ylabel(metric)
                axis.grid(alpha=.25)
        if plotted:
            axes[0].legend()
            fig.suptitle(task + ": main configuration, mean and interquartile range")
            fig.tight_layout()
            fig.savefig(output / f"{task}_convergence.png", dpi=160)
        plt.close(fig)
    (output / "analysis_notes.json").write_text(json.dumps({
        "train_loss_source": "history.csv/train_mse_standardized; no rounded console-log fallback",
        "main": "Test metrics only for frozen baseline configurations; checkpoints selected by validation MAE.",
        "sensitivity": "Validation metrics only. Failed runs remain in planned/failed counts, not assigned artificial finite scores.",
        "incomplete": sum(row["status"] == "pending" for row in rows),
        "uncertainty": "Pairwise CI resamples official folds, then paired seeds within each fold; exploratory with five folds.",
        "scope": "50-epoch fixed-budget results; report updates and wall time when comparing batch sizes.",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"analysis": str(output), "complete": sum(row["status"] == "complete" for row in rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", required=True, type=Path)
    main(parser.parse_args().campaign)
