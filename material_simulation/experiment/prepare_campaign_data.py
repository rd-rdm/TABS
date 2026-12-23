"""Prepare one graph bank per dataset plus the five official fold views."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import torch
from matbench.bench import MatbenchBenchmark

from ascend_bench.data import GraphConfig, build_graphs, load_graph_cache
from campaign_spec import DATASETS


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def prepare(name, root, source_cache, workers):
    folder = root / "cache" / name
    folder.mkdir(parents=True, exist_ok=True)
    ready = folder / "ready.json"
    if ready.exists():
        print(f"Already prepared: {name}", flush=True)
        return
    started = time.time()
    meta = DATASETS[name]
    config = GraphConfig(cutoff=meta["cutoff"], max_neighbors=meta["max_neighbors"], rbf_step=0.5)
    task = getattr(MatbenchBenchmark(autoload=False, subset=[name]), name)
    existing = list(source_cache.glob(f"{name}_fold0_*.pt"))
    origin = "constructed_from_official_raw_data"
    bank_path = folder / "graphs.pt"
    if bank_path.exists():
        bank = torch.load(bank_path, map_location="cpu", weights_only=False)
        ids, graphs = bank["ids"], bank["graphs"]
        origin = bank["origin"]
    elif existing:
        cache = load_graph_cache(existing[0])
        if cache["graph_config"] != asdict(config):
            raise ValueError(f"Unexpected existing graph configuration for {name}")
        ids = cache["train_ids"] + cache["test_ids"]
        graphs = cache["train_graphs"] + cache["test_graphs"]
        origin = str(existing[0])
    else:
        task.load()
        ids = list(task.df.index)
        graphs = build_graphs(task.df["structure"].tolist(), task.df[task.metadata.target].tolist(),
                              config, workers=workers, description=name)
    assert len(ids) == len(graphs) == meta["samples"]
    assert len(set(ids)) == len(ids)
    for graph in graphs:
        graph.num_nodes = len(graph.z)
        assert graph.num_nodes > 0 and graph.num_edges > 0
        assert bool(torch.isfinite(graph.y).all()) and bool(torch.isfinite(graph.edge_attr).all())
        assert int(graph.edge_index.min()) >= 0 and int(graph.edge_index.max()) < graph.num_nodes
    if not bank_path.exists():
        atomic_save({"ids": ids, "graphs": graphs, "graph_config": asdict(config), "origin": origin}, bank_path)
    available = set(ids)
    folds = []
    for fold in range(5):
        split = task.validation[task.folds_map[fold]]
        train_ids, test_ids = list(split.train), list(split.test)
        assert set(train_ids).isdisjoint(test_ids)
        assert set(train_ids) | set(test_ids) == available
        payload = {"task_name": name, "fold": fold, "graph_config": asdict(config),
                   "edge_dim": config.edge_dim, "graph_bank_path": "graphs.pt",
                   "train_ids": train_ids, "test_ids": test_ids}
        path = folder / f"fold{fold}.pt"
        atomic_save(payload, path)
        folds.append({"fold": fold, "train_val": len(train_ids), "test": len(test_ids),
                      "sha256": digest(path)})
    record = {"task": name, "samples": len(ids), "graph_config": asdict(config),
              "bank_sha256": digest(bank_path), "origin": origin, "folds": folds,
              "elapsed_seconds": time.time() - started}
    temporary = ready.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(ready)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--source-cache", required=True, type=Path)
    parser.add_argument("--task", choices=list(DATASETS), required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare(args.task, args.campaign, args.source_cache, args.workers)
