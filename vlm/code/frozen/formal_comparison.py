#!/usr/bin/env python3
"""Prepare, audit and summarize the isolated stage-1 optimizer comparison."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import statistics
import subprocess
from pathlib import Path

ROOT = Path("/storage/home/maysh/vlm_c4_fsdp3")
BASE = Path("/mnt/liuyx_data/vlm_optimizer_bench")
SEEDS = (42, 43, 44)
OPTIMIZERS = ("adamw", "muon", "signsgd")
STEPS = 20000
TRAIN_POOL = 196608


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def image_key(row):
    return hashlib.sha256(json.dumps(row["images"], sort_keys=True).encode()).digest()


def prepare(suite):
    if suite.exists():
        raise RuntimeError(f"refusing to overwrite {suite}")
    suite.mkdir(parents=True)
    code = suite / "code"
    code.mkdir()
    for path in Path(__file__).parent.iterdir():
        if path.suffix in (".py", ".sh"):
            shutil.copy2(path, code / path.name)
    assets = BASE / "formal_pretrain_v1" / "assets"
    for name in ("pretrain_qwen2vl_initial.py", "pretrain_qwen2vl_full.py",
                 "benchmark_optimizers.py", "prepare_vlm_initial_run.py"):
        shutil.copy2(assets / name, code / name)

    manifests = BASE / "datasets/mindspeed_qwen2vl_formal_v1/manifests"
    if not (manifests / "_READY").is_file():
        raise RuntimeError("source manifests are not READY")
    train_files = sorted((manifests / "train").glob("*.jsonl"))
    validation_files = sorted((manifests / "validation").glob("*.jsonl"))
    if len(train_files) != 3299 or len(validation_files) != 17:
        raise RuntimeError("unexpected source manifest counts")
    ready = json.loads((manifests / "validation_runtime32/_READY.json").read_text())
    if not ready["ok"]:
        raise RuntimeError("runtime validation manifests failed readiness")
    source_hashes = {}
    excluded = set()
    data = suite / "data"
    validation = data / "validation"
    validation.mkdir(parents=True)
    for path in sorted((manifests / "validation_runtime32").glob("*.jsonl"))[:8]:
        shutil.copy2(path, validation / path.name)
        source_hashes[str(path)] = digest(path)
        with path.open() as handle:
            for line in handle:
                excluded.add(image_key(json.loads(line)))

    reservoir = []
    seen = set()
    rng = random.Random(20260911)
    candidates = 0
    excluded_count = 0
    # Keep membership fixed across seeds; only the training order changes.
    for path in train_files[:32]:
        source_hashes[str(path)] = digest(path)
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                key = image_key(row)
                if key in excluded:
                    excluded_count += 1
                    continue
                if key in seen:
                    continue
                seen.add(key)
                candidates += 1
                if len(reservoir) < TRAIN_POOL:
                    reservoir.append(row)
                else:
                    index = rng.randrange(candidates)
                    if index < TRAIN_POOL:
                        reservoir[index] = row
    if len(reservoir) < TRAIN_POOL:
        raise RuntimeError(f"need {TRAIN_POOL} unique training images, found {len(reservoir)}")
    for seed in SEEDS:
        ordered = list(reservoir)
        random.Random(seed).shuffle(ordered)
        directory = data / f"seed_{seed}" / "train"
        directory.mkdir(parents=True)
        per_shard = TRAIN_POOL // 32
        for shard in range(32):
            with (directory / f"train_{shard:05d}.jsonl").open("w") as handle:
                for row in ordered[shard * per_shard:(shard + 1) * per_shard]:
                    handle.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
    print(f"Prepared {TRAIN_POOL} training images; validation overlap excluded={excluded_count}", flush=True)

    source = ROOT / "runs/qwen2vl2b_initial_181_20260910_language_100k/checkpoints/iter_0020000"
    target = suite / "initial_checkpoint" / source.name
    shutil.copytree(source, target)
    (target.parent / "latest_checkpointed_iteration.txt").write_text("20000\n")
    checkpoint = {}
    for path in sorted(target.iterdir()):
        if path.is_file():
            original = source / path.name
            sha = digest(path)
            if sha != digest(original):
                raise RuntimeError(f"checkpoint copy mismatch: {path.name}")
            checkpoint[path.name] = {"bytes": path.stat().st_size, "sha256": sha}
    if not {".metadata", "common.pt", "metadata.json"}.issubset(checkpoint):
        raise RuntimeError("checkpoint metadata incomplete")
    order = [(seed, OPTIMIZERS[(offset + index) % 3])
             for index, seed in enumerate(SEEDS) for offset in range(3)]
    runs = [{"seed": seed, "optimizer": opt,
             "run_id": f"{suite.name}_{opt}_s{seed}"} for seed, opt in order]
    protocol = {
        "suite": suite.name, "stage": "stage1_vision_only",
        "scope": "fixed-preset paired-seed optimizer comparison, not tuned-best ranking",
        "model": "Qwen2-VL-2B custom FSDP optim_grads_params; untied embeddings",
        "initialization": "C4-20k model-only finetune, identical private checkpoint copy",
        "checkpoint_source": str(source), "checkpoint": checkpoint,
        "train_iters": STEPS, "global_batch_size": 8, "micro_batch_size": 1,
        "world_size": 8, "node": "10.1.0.181", "seeds": SEEDS, "runs": runs,
        "sequence_length": 2048, "image_resolution": 224,
        "train_pool_size": TRAIN_POOL, "training_examples_per_run": STEPS * 8,
        "training_membership": "reservoir seed 20260911 from first 32 sorted training manifests",
        "training_order": "same fixed shuffled manifest per seed across all optimizers",
        "validation": "first 64 processed batches per DP rank cached and replayed; 512 total examples",
        "validation_interval": 1000, "eval_iters": 64, "save_interval": 5000,
        "primary_metric": "mean per-example supervised text-token CE over fixed validation",
        "secondary_metrics": ["zero-image CE delta", "median steady-state step milliseconds", "wall-clock seconds"],
        "report": "matched-step curves and final mean/sample-SD across three paired seeds",
        "lr": 1e-5, "min_lr": 1e-6, "warmup_iters": 100, "schedule": "cosine to step 20000",
        "weight_decay": 0.01, "clip_grad": 1.0, "precision": "bf16",
        "adamw": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8},
        "muon": {"matrix_lr_multiplier": 20, "momentum": 0.95, "nesterov": True,
                 "ns_steps": 5, "fallback_beta1": 0.9, "fallback_beta2": 0.95, "fallback_eps": 1e-8},
        "signsgd": {"momentum": 0},
        "checkpoints": "model and RNG only, all optimizers identical; no automatic partial-run resume",
        "stop_rule": "fixed budget; halt entire queue on failure or audit mismatch, never silently discard a trial",
        "limitations": ["restricted data subset and fixed initialization", "no hyperparameter search",
                        "three order/randomness seeds do not cover initialization variance",
                        "512-example subset is not the entire validation corpus",
                        "zero-image control is a diagnostic, not a downstream capability score"],
        "source_hashes": source_hashes,
        "excluded_validation_overlap": excluded_count,
    }
    dump(suite / "protocol.json", protocol)
    hashes = {str(p.relative_to(suite)): digest(p)
              for directory in (code, data) for p in directory.rglob("*") if p.is_file()}
    hashes["protocol.json"] = digest(suite / "protocol.json")
    dump(suite / "READY.json", {"ok": True, "sha256": hashes})
    print(f"READY {suite}", flush=True)


def preflight(suite):
    ready = json.loads((suite / "READY.json").read_text())
    if not ready["ok"]:
        raise RuntimeError("suite not ready")
    for name, expected in ready["sha256"].items():
        if digest(suite / name) != expected:
            raise RuntimeError(f"frozen file changed: {name}")
    for mount in ("/storage", "/mnt/liuyx_data"):
        subprocess.run(["mountpoint", "-q", mount], check=True)
        if shutil.disk_usage(mount).free < 200 * 1024**3:
            raise RuntimeError(f"insufficient space: {mount}")
    # Read/write only our own probe; never modify storage mounts or source files.
    probe = suite / "storage_probe.tmp"
    probe.write_text("formal-storage-check\n")
    if probe.read_text() != "formal-storage-check\n":
        raise RuntimeError("storage read/write check failed")
    probe.unlink()
    output = subprocess.check_output(["npu-smi", "info"], text=True)
    if len(re.findall(r"\|\s*OK\s*\|", output)) != 8:
        raise RuntimeError("expected eight healthy NPU chips")
    if re.search(r"\|\s*\d+\s+\d+\s*\|\s*\d+\s*\|", output):
        raise RuntimeError("NPU processes exist; no preemption is allowed by this queue")
    print("PREFLIGHT_PASS", flush=True)


def metrics(run):
    text = (run / "logs/node0.log").read_text(errors="replace")
    curve = []
    for match in re.finditer(r"validation loss at (?:iteration |the end of training for validation data).*", text):
        line = match.group()
        step = re.search(r"iteration\s+(\d+)", line)
        loss = re.search(r"\| loss value: ([\d.eE+-]+)", line)
        delta = re.search(r"zero image delta value: ([\d.eE+-]+)", line)
        if loss:
            curve.append({"step": int(step.group(1)) if step else STEPS,
                          "loss": float(loss.group(1)),
                          "zero_image_delta": float(delta.group(1)) if delta else None})
    times = []
    train_curve = []
    for line in text.splitlines():
        step = re.search(r"iteration\s+(\d+)\s*/", line)
        loss = re.search(r"\| loss: ([\d.eE+-]+)", line)
        timing = re.search(r"elapsed time per iteration \(ms\): ([\d.]+)", line)
        if step and loss:
            train_curve.append({"step": int(step.group(1)), "loss": float(loss.group(1))})
        if step and timing and int(step.group(1)) > 100:
            times.append(float(timing.group(1)))
    return text, curve, train_curve, statistics.median(times) if times else None


def audit(suite, run_id):
    protocol = json.loads((suite / "protocol.json").read_text())
    trial = next(item for item in protocol["runs"] if item["run_id"] == run_id)
    run = ROOT / "runs" / run_id
    if "phase=complete" not in (run / "latest.status").read_text():
        raise RuntimeError("run did not complete")
    step = int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text().strip())
    if step != STEPS or not (run / f"checkpoints/iter_{STEPS:07d}/.metadata").is_file():
        raise RuntimeError("final checkpoint missing or incomplete")
    text, curve, _, _ = metrics(run)
    if not curve or curve[-1]["step"] != STEPS or not math.isfinite(curve[-1]["loss"]):
        raise RuntimeError("final validation metric missing")
    if re.search(r"Traceback|out of memory|number of (?:skipped|nan) iterations:\s*[1-9]", text):
        raise RuntimeError("training error, skipped iteration or NaN detected")
    records = {}
    for rank in range(8):
        lines = (run / f"data_order_rank{rank}.jsonl").read_text().splitlines()
        records[rank] = [json.loads(line) for line in lines]
        expected_batches = STEPS * protocol["global_batch_size"] // (8 * protocol["micro_batch_size"])
        if records[rank][-1]["batches"] != expected_batches:
            raise RuntimeError("training data budget mismatch")
    for other in protocol["runs"]:
        previous = ROOT / "runs" / other["run_id"]
        if other["seed"] != trial["seed"] or previous == run or not (previous / "audit.json").exists():
            continue
        for rank in range(8):
            expected = [json.loads(line) for line in (previous / f"data_order_rank{rank}.jsonl").read_text().splitlines()]
            if records[rank] != expected:
                raise RuntimeError(f"paired seed training order differs: rank {rank}")
    dump(run / "audit.json", {"ok": True, "final_validation": curve[-1], "paired_seed": trial["seed"]})
    print(f"AUDIT_PASS {run_id}", flush=True)


def report(suite):
    protocol = json.loads((suite / "protocol.json").read_text())
    rows = []
    curves = {}
    for trial in protocol["runs"]:
        run = ROOT / "runs" / trial["run_id"]
        if not (run / "logs/node0.log").exists():
            continue
        _, curve, train, timing = metrics(run)
        curves[trial["run_id"]] = {"validation": curve, "training": train}
        final = curve[-1] if curve else {}
        rows.append({**trial, "audited": (run / "audit.json").is_file(),
                     "last_step": train[-1]["step"] if train else 0,
                     "validation_loss": final.get("loss"),
                     "zero_image_delta": final.get("zero_image_delta"),
                     "median_step_ms": timing})
    fields = ["seed", "optimizer", "run_id", "audited", "last_step", "validation_loss", "zero_image_delta", "median_step_ms"]
    with (suite / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    aggregates = {}
    for opt in dict.fromkeys(trial["optimizer"] for trial in protocol["runs"]):
        values = [row["validation_loss"] for row in rows if row["optimizer"] == opt and row["audited"]]
        aggregates[opt] = {"n": len(values), "mean": statistics.mean(values) if values else None,
                           "sample_sd": statistics.stdev(values) if len(values) > 1 else None}
    dump(suite / "results.json", {"trials": rows, "aggregate": aggregates, "curves": curves})
    if not curves:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    colors = {"adamw": "#2563eb", "muon": "#be123c", "signsgd": "#15803d", "lamb": "#a16207"}
    for trial in protocol["runs"]:
        item = curves.get(trial["run_id"])
        if not item:
            continue
        for axis, key in zip(axes, ("training", "validation")):
            points = item[key]
            if key == "training":
                points = [{"step": points[i:i+100][-1]["step"],
                           "loss": statistics.mean(p["loss"] for p in points[i:i+100])}
                          for i in range(0, len(points), 100)]
            axis.plot([p["step"] for p in points], [p["loss"] for p in points],
                      color=colors[trial["optimizer"]], alpha=0.75,
                      label=f"{trial['optimizer']} seed {trial['seed']}")
    for axis, title in zip(axes, ("Training CE (100-step means)", "Fixed 512-example validation CE")):
        axis.set(title=title, xlabel="Optimizer step", ylabel="Loss")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(suite / "loss_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "preflight", "audit", "report"))
    parser.add_argument("suite", type=Path)
    parser.add_argument("run_id", nargs="?")
    args = parser.parse_args()
    if args.command == "audit":
        audit(args.suite, args.run_id)
    else:
        globals()[args.command](args.suite)
