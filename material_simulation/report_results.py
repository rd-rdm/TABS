"""Rebuild the Matbench report figures and numeric tables from campaign outputs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Figure order and line encodings match the four comparisons in the report.
PAIRS = [("mp_e_form", "mp_gap"), ("log_gvrh", "log_kvrh"),
         ("perovskites", "phonons"), ("dielectric", "jdft2d")]
STYLES = {"adamw": ("AdamW", "#0072B2", "-"), "nadamw": ("NAdamW", "#D55E00", "--"),
          "nag": ("NAG", "#009E73", "-."), "sgdm": ("SGDM", "#8B4B88", ":")}
HISTORY = ("epoch", "train_mse_standardized", "val_mae", "train_seconds")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_runs(root, plan):
    groups, counts = defaultdict(dict), Counter()
    for job in plan["trials"]:
        config = job["config"]
        folder = root / "runs" / job["id"]
        path = folder / "metrics.json"
        metrics = read_json(path) if path.is_file() else {}
        status = "complete"
        if metrics.get("status") != status or metrics.get("epochs_ran") != config["epochs"]:
            terminal = folder / "terminal.json"
            status = read_json(terminal)["status"] if terminal.is_file() else "pending"
        main = "main" in job["groups"]
        counts["main" if main else "sensitivity_only", status] += 1
        if not main:
            continue
        if status != "complete":
            raise ValueError(f"Main run {job['id']} is {status}. The report requires a complete main experiment.")
        key = config["task"], config["optimizer"]
        identity = config["fold"], config["seed"]
        recorded_key = metrics["task"], metrics["config"]["optimizer"]
        recorded_identity = metrics["fold"], metrics["config"]["seed"]
        if recorded_key != key or recorded_identity != identity or identity in groups[key]:
            raise ValueError(f"Incorrect or duplicate main run identity: {folder}")
        with (folder / "history.csv").open(newline="", encoding="utf-8") as handle:
            history = np.array([[float(row[k]) for k in HISTORY] for row in csv.DictReader(handle)])
        epochs = np.arange(1, plan["common"]["epochs"] + 1)
        if history.shape != (len(epochs), len(HISTORY)) or not np.array_equal(history[:, 0], epochs):
            raise ValueError(f"Missing or unordered epoch records: {folder}")
        if not np.isfinite(history).all():
            raise ValueError(f"Non-finite main experiment history: {folder}")
        groups[key][identity] = metrics, history

    expected = set(product(plan["protocol"]["main_folds"], plan["seeds"]))
    tasks = ["matbench_" + name for pair in PAIRS for name in pair]
    for key in product(tasks, STYLES):
        if set(groups[key]) != expected:
            raise ValueError(f"Incomplete fold/seed matrix for {key}")
    if counts["main", "complete"] != plan["protocol"]["main_runs"]:
        raise ValueError("Main run count disagrees with the campaign protocol")
    return groups, counts


def status_table(counts, protocol, final_path):
    source = "run_records"
    if final_path:
        final = read_json(final_path)
        failed = final["failure_counts"]
        if (final["state"] != "finished" or final["pending"] != 0 or final.get("active")
                or final.get("preparing") or final["complete"] + final["failed"] != final["total"]
                or sum(failed.values()) != final["failed"] or final["total"] != protocol["unique_runs"]):
            raise ValueError("Final status must be finished and reconcile with the frozen campaign size")
        # Every main run is individually verified above. Shared baselines count as main.
        main = counts["main", "complete"]
        extra = Counter(failed)
        extra["complete"] = final["complete"] - main
        if any(n < 0 for n in extra.values()) or any(
            n > extra[status] for (group, status), n in counts.items()
            if group == "sensitivity_only" and status != "pending"
        ):
            raise ValueError("Final status conflicts with observed run records")
        counts = Counter({("main", "complete"): main})
        counts.update({("sensitivity_only", status): n for status, n in extra.items()})
        source = "final_status_minus_verified_main"
    return [dict(group=group, status=status, runs=n, source=source if group != "main" else "run_records")
            for (group, status), n in sorted(counts.items())]


def summarize(groups, plan):
    summary, folds, thresholds = [], [], []
    for (task, optimizer), runs in groups.items():
        name = STYLES[optimizer][0]
        fold_rows = []
        for fold in plan["protocol"]["main_folds"]:
            metrics = [m for (f, _), (m, _) in runs.items() if f == fold]
            fold_rows.append(dict(dataset=task, optimizer=name, fold=fold, seeds=len(metrics),
                                  test_mae=np.mean([m["test_mae"] for m in metrics]),
                                  test_rmse=np.mean([m["test_rmse"] for m in metrics])))
        folds.extend(fold_rows)
        mae = [row["test_mae"] for row in fold_rows]
        metrics = [m for m, _ in runs.values()]
        row = dict(dataset=task, optimizer=name, runs=len(runs), unit=plan["datasets"][task]["unit"],
                   test_mae_mean=np.mean(mae), test_mae_std_across_fold_means=np.std(mae, ddof=1),
                   test_rmse_mean=np.mean([r["test_rmse"] for r in fold_rows]),
                   wall_seconds_median=np.median([m["total_wall_seconds"] for m in metrics]))
        for field in ("best_epoch", "best_val_mae", "final_val_mae", "final_train_mse_standardized"):
            row[field + "_mean"] = np.mean([m[field] for m in metrics])
        summary.append(row)
        if task == "matbench_mp_e_form":
            hits, train_times = [], []
            for _, history in runs.values():
                indices = np.flatnonzero(history[:, 2] <= 0.10)
                if indices.size:
                    first = indices[0]
                    hits.append(history[first, 0])
                    train_times.append(history[:first + 1, 3].sum())
            thresholds.append(dict(dataset=task, optimizer=name, validation_mae_threshold=0.10,
                                   reached=len(hits), runs=len(runs),
                                   first_epoch_median=np.median(hits) if hits else None,
                                   train_seconds_median=np.median(train_times) if hits else None))
    return summary, folds, thresholds


def draw_figures(groups, plan, output):
    for number, pair in enumerate(PAIRS, start=1):
        fig, panels = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        for name, axes in zip(pair, panels):
            task = "matbench_" + name
            unit = plan["datasets"][task]["unit"]
            for column, (axis, label) in enumerate(zip(axes, ["Training MSE (standardized)", f"Validation MAE ({unit})"]), 1):
                for optimizer, (legend, color, style) in STYLES.items():
                    data = np.stack([h[:, column] for _, h in groups[task, optimizer].values()])
                    epochs = np.arange(1, data.shape[1] + 1)
                    low, high = np.percentile(data, [25, 75], axis=0)
                    axis.fill_between(epochs, low, high, color=color, alpha=0.12, linewidth=0)
                    axis.plot(epochs, data.mean(axis=0), style, color=color, label=legend, linewidth=1.8)
                axis.set(title=name, ylabel=label, yscale="log", xlim=(epochs[0], epochs[-1]))
                axis.grid(True, which="both", axis="y", alpha=0.2)
                for edge in ("top", "right"):
                    axis.spines[edge].set_visible(False)
        for axis in panels[-1]:
            axis.set_xlabel("Epoch")
        fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
        n = len(groups["matbench_" + pair[0], "adamw"])
        fig.text(0.5, 0.012, f"Mean across {n} runs per optimizer. Shading shows the 25th to 75th percentiles.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 0.94))
        fig.savefig(output / f"fig_{number}.png", dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True, help="Directory containing the plan and runs/")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for PNG and CSV files")
    parser.add_argument("--final-status", type=Path, help="Optional final campaign status.json for aggregate scan counts")
    args = parser.parse_args()
    plan_path = args.campaign / "plan.json"
    if not plan_path.is_file():
        plan_path = args.campaign / "main_plan.json"
    plan = read_json(plan_path)
    groups, counts = load_runs(args.campaign, plan)
    statuses = status_table(counts, plan["protocol"], args.final_status)
    main_rows, fold_rows, thresholds = summarize(groups, plan)
    design = [dict(parameter=parameter, value=v) for parameter, values in plan["sweeps"].items() for v in values]
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("main_summary", main_rows), ("main_folds", fold_rows), ("formation_threshold", thresholds),
                           ("sensitivity_design", design), ("status_counts", statuses)):
        write_table(args.output / (filename + ".csv"), rows)
    draw_figures(groups, plan, args.output)
    print(f"Wrote 4 figures and 5 tables to {args.output}")


if __name__ == "__main__":
    main()
