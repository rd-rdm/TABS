#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import RandomSampler
from torch_geometric.loader import DataLoader

from ascend_bench.data import load_graph_cache, split_train_val, target_mean_std
from ascend_bench.model import CrystalGraphRegressor
from ascend_bench.optim import build_optimizer
from ascend_bench.runtime import (
    autocast_context,
    cpu_state_dict,
    environment_snapshot,
    make_grad_scaler,
    peak_memory_gib,
    reset_peak_memory,
    resolve_device,
    resolve_precision,
    seed_everything,
    synchronize,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one optimizer configuration")
    parser.add_argument(
        "--cache", default="cache/matbench_log_gvrh_fold0_r6_n12_s05.pt"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--optimizer", required=True, choices=["adamw", "nadamw", "nag", "sgdm"])
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--scheduler", choices=["cosine", "constant"], default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=20260903)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto"
    )
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="0 disables early stopping, which is preferred for fair fixed-budget comparisons",
    )
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int, default=0,
                        help="Pause after an epoch checkpoint without changing the schedule")
    return parser.parse_args()


def make_loader(graphs, batch_size: int, shuffle: bool, workers: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        sampler=RandomSampler(graphs, generator=generator) if shuffle else None,
        num_workers=workers,
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed + 1),
        pin_memory=False,
    )


def make_scheduler(optimizer, total_steps: int, name: str, warmup_ratio: float, min_ratio: float):
    if name == "constant":
        return None
    warmup_steps = int(round(total_steps * warmup_ratio))

    def multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1.0e-8)
        denominator = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / denominator))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


@torch.no_grad()
def evaluate(model, loader, device, precision, target_mean: float, target_std: float):
    model.eval()
    absolute_error = 0.0
    squared_error = 0.0
    predictions = []
    count = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        with autocast_context(device, precision):
            normalized_prediction = model(batch)
        prediction = normalized_prediction.float() * target_std + target_mean
        target = batch.y.reshape(-1).float()
        error = prediction - target
        absolute_error += error.abs().sum().item()
        squared_error += error.square().sum().item()
        predictions.extend(prediction.cpu().tolist())
        count += target.numel()
    return {
        "mae": absolute_error / count,
        "rmse": math.sqrt(squared_error / count),
        "predictions": predictions,
    }


def save_history(path: Path, history: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def atomic_torch_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def rng_state(device):
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if device.type == "npu":
        state["device"] = torch.npu.get_rng_state(device).cpu()
    elif device.type == "cuda":
        state["device"] = torch.cuda.get_rng_state(device).cpu()
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "npu":
        torch.npu.set_rng_state(state["device"], device)
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state["device"], device)


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    session_started = time.perf_counter()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    seed_everything(args.seed)
    precision = resolve_precision(args.precision, device)
    cache = load_graph_cache(args.cache)
    train_graphs, val_graphs = split_train_val(
        cache["train_graphs"], args.val_fraction, args.split_seed
    )
    test_graphs = cache["test_graphs"]
    target_mean, target_std = target_mean_std(train_graphs)

    train_loader = make_loader(
        train_graphs, args.batch_size, True, args.num_workers, args.seed
    )
    val_loader = make_loader(
        val_graphs, args.batch_size * 2, False, args.num_workers, args.seed
    )
    test_loader = make_loader(
        test_graphs, args.batch_size * 2, False, args.num_workers, args.seed
    )

    model = CrystalGraphRegressor(
        edge_dim=int(cache["edge_dim"]),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = build_optimizer(
        args.optimizer,
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        beta1=args.beta1,
        beta2=args.beta2,
    )
    total_steps = args.epochs * len(train_loader)
    scheduler = make_scheduler(
        optimizer, total_steps, args.scheduler, args.warmup_ratio, args.min_lr_ratio
    )
    scaler = make_grad_scaler(device, precision)

    atomic_json(output_dir / "config.json", vars(args))
    atomic_json(output_dir / "environment.json", environment_snapshot(device, precision))

    best_path = output_dir / "best.pt"
    history = []
    best_val_mae = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    last_path = output_dir / "last.pt"
    previous_wall_seconds = 0.0
    previous_peak_memory = 0.0
    start_epoch = 1
    if args.resume and last_path.exists():
        # This is a locally generated trusted checkpoint, including Python/NumPy RNG state.
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        ignored = {"resume", "stop_after_epoch", "device"}
        expected = {key: value for key, value in vars(args).items() if key not in ignored}
        actual = {key: value for key, value in saved["config"].items() if key not in ignored}
        if actual != expected:
            raise ValueError("Resume configuration does not match the checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        best_val_mae, best_epoch = saved["best_val_mae"], saved["best_epoch"]
        epochs_without_improvement = saved["epochs_without_improvement"]
        start_epoch = saved["epoch"] + 1
        previous_wall_seconds = saved["wall_seconds"]
        previous_peak_memory = saved["peak_memory_gib"] or 0.0
        train_loader.sampler.generator.set_state(saved["sampler_rng"])
        restore_rng(saved["rng"], device)
        if not best_path.exists():
            raise FileNotFoundError("Resume requires the matching best.pt checkpoint")
        save_history(output_dir / "history.csv", history)
        print(f"Resuming at epoch {start_epoch}", flush=True)
    reset_peak_memory(device)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        sample_count = 0
        synchronize(device)
        start = time.perf_counter()
        first_lr = optimizer.param_groups[0]["lr"]

        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            target = (batch.y.reshape(-1).float() - target_mean) / target_std
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                prediction = model(batch)
                loss = F.mse_loss(prediction.float(), target)
            if scaler is None:
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            if scheduler is not None:
                scheduler.step()

            batch_count = int(batch.num_graphs)
            loss_sum.add_(loss.detach() * batch_count)
            sample_count += batch_count

        synchronize(device)
        train_seconds = time.perf_counter() - start
        mean_train_loss = float(loss_sum) / sample_count
        if not math.isfinite(mean_train_loss):
            raise FloatingPointError(
                f"Non-finite loss at epoch {epoch}; try a smaller learning rate"
            )
        validation = evaluate(
            model, val_loader, device, precision, target_mean, target_std
        )
        if not all(math.isfinite(validation[key]) for key in ("mae", "rmse")):
            raise FloatingPointError(f"Non-finite validation metric at epoch {epoch}")
        synchronize(device)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_mse_standardized": mean_train_loss,
            "val_mae": validation["mae"],
            "val_rmse": validation["rmse"],
            "train_seconds": train_seconds,
            "samples_per_second": sample_count / train_seconds,
            "lr_first_update": first_lr,
            "updates": epoch * len(train_loader),
            "cumulative_train_seconds": sum(item["train_seconds"] for item in history) + train_seconds,
            "epoch_seconds_including_validation": time.perf_counter() - start,
            "cumulative_wall_seconds": previous_wall_seconds + time.perf_counter() - session_started,
        }
        history.append(row)

        if validation["mae"] < best_val_mae:
            best_val_mae = validation["mae"]
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(
                {
                    "model": cpu_state_dict(model),
                    "epoch": epoch,
                    "val_mae": best_val_mae,
                    "target_mean": target_mean,
                    "target_std": target_std,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1

        save_history(output_dir / "history.csv", history)
        atomic_torch_save({
            "model": cpu_state_dict(model),
            "optimizer": cpu_tree(optimizer.state_dict()),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "rng": rng_state(device),
            "sampler_rng": train_loader.sampler.generator.get_state(),
            "epoch": epoch, "history": history,
            "best_val_mae": best_val_mae, "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "wall_seconds": previous_wall_seconds + time.perf_counter() - session_started,
            "peak_memory_gib": max(previous_peak_memory, peak_memory_gib(device) or 0.0),
            "config": vars(args),
        }, last_path)

        print(
            f"epoch={epoch:03d} lr={row['lr']:.3e} "
            f"train_mse={row['train_mse_standardized']:.10g} "
            f"val_mae={row['val_mae']:.10g} samples/s={row['samples_per_second']:.1f}",
            flush=True,
        )
        if args.stop_after_epoch > 0 and epoch >= args.stop_after_epoch and epoch < args.epochs:
            print("Paused after durable epoch checkpoint", flush=True)
            return
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            break

    checkpoint = load_checkpoint(best_path)
    model.load_state_dict(checkpoint["model"])
    final_validation = evaluate(model, val_loader, device, precision, target_mean, target_std)
    test_result = None
    if args.eval_test:
        test_result = evaluate(model, test_loader, device, precision, target_mean, target_std)
        with (output_dir / "test_predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["mbid", "prediction", "target"])
            for mbid, prediction, graph in zip(
                cache["test_ids"], test_result["predictions"], test_graphs
            ):
                writer.writerow([mbid, prediction, float(graph.y.item())])

    train_targets = torch.cat([graph.y.reshape(-1) for graph in train_graphs])
    val_targets = torch.cat([graph.y.reshape(-1) for graph in val_graphs])
    baseline = float(train_targets.median())
    baseline_val_mae = float((val_targets - baseline).abs().mean())
    stable_epoch_times = [row["train_seconds"] for row in history[1:]] or [history[0]["train_seconds"]]
    stable_throughput = [row["samples_per_second"] for row in history[1:]] or [history[0]["samples_per_second"]]

    metrics = {
        "status": "complete",
        "task": cache["task_name"],
        "fold": cache["fold"],
        "train_size": len(train_graphs),
        "val_size": len(val_graphs),
        "test_size": len(test_graphs),
        "target_mean": target_mean,
        "target_std": target_std,
        "best_epoch": best_epoch,
        "best_val_mae": final_validation["mae"],
        "best_val_rmse": final_validation["rmse"],
        "test_mae": None if test_result is None else test_result["mae"],
        "test_rmse": None if test_result is None else test_result["rmse"],
        "constant_baseline_val_mae": baseline_val_mae,
        "epochs_ran": len(history),
        "total_train_seconds": sum(row["train_seconds"] for row in history),
        "median_epoch_seconds_excluding_first": statistics.median(stable_epoch_times),
        "median_samples_per_second_excluding_first": statistics.median(stable_throughput),
        "peak_device_memory_gib": max(previous_peak_memory, peak_memory_gib(device) or 0.0),
        "total_wall_seconds": previous_wall_seconds + time.perf_counter() - session_started,
        "total_updates": history[-1]["updates"],
        "final_train_mse_standardized": history[-1]["train_mse_standardized"],
        "final_val_mae": history[-1]["val_mae"],
        "final_val_rmse": history[-1]["val_rmse"],
        "actual_nesterov": args.optimizer == "nag" and args.momentum > 0,
        "config": vars(args),
        "environment": environment_snapshot(device, precision),
    }
    save_history(output_dir / "history.csv", history)
    atomic_json(output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import sys
        if "--output-dir" in sys.argv:
            folder = Path(sys.argv[sys.argv.index("--output-dir") + 1])
            folder.mkdir(parents=True, exist_ok=True)
            message = str(error)
            status = "diverged" if isinstance(error, FloatingPointError) else (
                "out_of_memory" if "out of memory" in message.lower() else "failed")
            atomic_json(folder / "failure.json", {
                "status": status, "type": type(error).__name__, "message": message,
                "traceback": traceback.format_exc(), "timestamp": time.time(),
            })
        raise
