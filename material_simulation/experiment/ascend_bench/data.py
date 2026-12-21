from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm


@dataclass(frozen=True)
class GraphConfig:
    cutoff: float = 6.0
    max_neighbors: int = 12
    rbf_step: float = 0.5

    @property
    def edge_dim(self) -> int:
        return len(np.arange(0.0, self.cutoff + 1.0e-8, self.rbf_step))


def _atomic_number(site) -> int:
    if site.is_ordered:
        return int(site.specie.Z)
    # The elasticity set is normally ordered. This fallback makes a sensible
    # graph for a partially occupied site by selecting its dominant species.
    specie = max(site.species.items(), key=lambda item: float(item[1]))[0]
    return int(specie.Z)


def _crystal_to_graph(item) -> Data:
    sample_index, structure, target, config = item
    center, neighbor, _, distance = structure.get_neighbor_list(
        r=config.cutoff,
        numerical_tol=1.0e-8,
        exclude_self=True,
    )
    center = np.asarray(center, dtype=np.int64)
    neighbor = np.asarray(neighbor, dtype=np.int64)
    distance = np.asarray(distance, dtype=np.float32)

    if len(center) == 0:
        raise ValueError(f"Structure {sample_index} has no neighbors at cutoff={config.cutoff}")

    # Keep the nearest max_neighbors for every center atom. The neighbor list
    # is directed, which is exactly what message aggregation below expects.
    order = np.lexsort((distance, center))
    center, neighbor, distance = center[order], neighbor[order], distance[order]
    keep = np.zeros(len(center), dtype=bool)
    counts = np.zeros(len(structure), dtype=np.int32)
    for k, atom_index in enumerate(center):
        if counts[atom_index] < config.max_neighbors:
            keep[k] = True
            counts[atom_index] += 1
    center, neighbor, distance = center[keep], neighbor[keep], distance[keep]

    centers = np.arange(0.0, config.cutoff + 1.0e-8, config.rbf_step, dtype=np.float32)
    edge_attr = np.exp(-((distance[:, None] - centers[None, :]) / config.rbf_step) ** 2)
    atomic_numbers = [_atomic_number(site) for site in structure]

    return Data(
        num_nodes=len(atomic_numbers),
        z=torch.tensor(atomic_numbers, dtype=torch.long),
        edge_index=torch.tensor(np.stack([center, neighbor]), dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        y=torch.tensor([float(target)], dtype=torch.float32),
        sample_index=torch.tensor([sample_index], dtype=torch.long),
    )


def build_graphs(
    structures: Sequence,
    targets: Sequence,
    config: GraphConfig,
    workers: int = 0,
    description: str = "Building graphs",
) -> list[Data]:
    items: Iterable = (
        (i, structure, float(target), config)
        for i, (structure, target) in enumerate(zip(structures, targets))
    )
    total = len(structures)
    if workers <= 1:
        return [_crystal_to_graph(item) for item in tqdm(items, total=total, desc=description)]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        mapped = executor.map(_crystal_to_graph, items, chunksize=8)
        return list(tqdm(mapped, total=total, desc=description))


def save_graph_cache(
    path: str | Path,
    train_graphs: list[Data],
    test_graphs: list[Data],
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    task_name: str,
    fold: int,
    config: GraphConfig,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "task_name": task_name,
            "fold": fold,
            "graph_config": asdict(config),
            "edge_dim": config.edge_dim,
            "train_ids": list(train_ids),
            "test_ids": list(test_ids),
            "train_graphs": train_graphs,
            "test_graphs": test_graphs,
        },
        path,
    )


def load_graph_cache(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Graph cache not found: {path}. Run prepare_data.py first."
        )
    # PyTorch 2.6 changed torch.load's default to weights_only=True. PyG Data
    # objects are trusted here because this cache is produced locally.
    def read(source):
        try:
            return torch.load(source, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(source, map_location="cpu")

    cache = read(path)
    if "graph_bank_path" in cache:
        bank = read(path.parent / cache["graph_bank_path"])
        by_id = dict(zip(bank["ids"], bank["graphs"]))
        cache["train_graphs"] = [by_id[key] for key in cache["train_ids"]]
        cache["test_graphs"] = [by_id[key] for key in cache["test_ids"]]
    return cache


def split_train_val(
    graphs: Sequence[Data], val_fraction: float, split_seed: int
) -> tuple[list[Data], list[Data]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    generator = torch.Generator().manual_seed(split_seed)
    order = torch.randperm(len(graphs), generator=generator).tolist()
    n_val = max(1, int(round(len(graphs) * val_fraction)))
    val_indices, train_indices = order[:n_val], order[n_val:]
    return [graphs[i] for i in train_indices], [graphs[i] for i in val_indices]


def target_mean_std(graphs: Sequence[Data]) -> tuple[float, float]:
    target = torch.cat([graph.y.reshape(-1).double() for graph in graphs])
    return float(target.mean()), float(target.std(unbiased=False).clamp_min(1.0e-12))
