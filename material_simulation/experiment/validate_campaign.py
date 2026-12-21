"""Exercise interrupted training, optimizer state, sampler state and NPU resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from ascend_bench.data import load_graph_cache
from ascend_bench.model import CrystalGraphRegressor
from ascend_bench.optim import build_optimizer
from campaign_spec import OPTIMIZERS

CODE = Path(__file__).resolve().parent


def invoke(folder, cache, optimizer, device="cpu", extra=()):
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(CODE / "train.py"), "--cache", str(cache),
               "--output-dir", str(folder), "--optimizer", optimizer, "--lr", "0.01",
               "--epochs", "2", "--batch-size", "8", "--num-workers", "0",
               "--hidden-dim", "16", "--num-layers", "1", "--seed", "123",
               "--device", device, "--precision", "fp32" if device == "cpu" else "bf16",
               "--resume", *extra]
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (folder / "validation.log").open("a") as handle:
        result = subprocess.run(command, cwd=CODE, env=environment, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Validation process failed: {folder}; inspect validation.log")


def equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_tree(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_tree(a, b) for a, b in zip(left, right))
    return left == right


def check_optimizer(optimizer, root, cache):
    whole, resumed = root / (optimizer + "_whole"), root / (optimizer + "_resumed")
    invoke(whole, cache, optimizer)
    invoke(resumed, cache, optimizer, extra=("--stop-after-epoch", "1"))
    assert not (resumed / "metrics.json").exists()
    invoke(resumed, cache, optimizer)
    left = torch.load(whole / "last.pt", map_location="cpu", weights_only=False)
    right = torch.load(resumed / "last.pt", map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "scheduler", "sampler_rng"):
        assert equal_tree(left[key], right[key]), (optimizer, key)
    for a, b in zip(left["history"], right["history"]):
        for key in ("train_mse_standardized", "val_mae", "val_rmse", "updates", "lr", "lr_first_update"):
            assert a[key] == b[key], (optimizer, key, a[key], b[key])
    return {"optimizer": optimizer, "cpu_continuous_vs_resumed": "bitwise_equal"}


def main(root, source):
    root.mkdir(parents=True, exist_ok=True)
    cache = load_graph_cache(source)
    cache["train_graphs"], cache["train_ids"] = cache["train_graphs"][:32], cache["train_ids"][:32]
    cache["test_graphs"], cache["test_ids"] = cache["test_graphs"][:8], cache["test_ids"][:8]
    for graph in cache["train_graphs"] + cache["test_graphs"]:
        graph.num_nodes = len(graph.z)
    path = root / "tiny_real_cache.pt"
    torch.save(cache, path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda optimizer: check_optimizer(optimizer, root, path), OPTIMIZERS))
    zero = build_optimizer("nag", CrystalGraphRegressor(cache["edge_dim"]), lr=.01, weight_decay=1e-5, momentum=0)
    assert not zero.param_groups[0]["nesterov"]
    results.append({"nag_zero_momentum": "valid_plain_sgd_endpoint"})
    folder = root / "npu_resumed"
    invoke(folder, path, "nadamw", "npu:0", ("--stop-after-epoch", "1"))
    invoke(folder, path, "nadamw", "npu:0")
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["epochs_ran"] == 2 and metrics["total_updates"] == 8
    results.append({"npu_bf16_optimizer_state_resume": "passed"})
    (root / "validation_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-cache", required=True, type=Path)
    args = parser.parse_args()
    main(args.output.resolve(), args.source_cache.resolve())
