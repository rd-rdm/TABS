#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from matbench.bench import MatbenchBenchmark

from ascend_bench.data import GraphConfig, build_graphs, save_graph_cache


TASK_NAME = "matbench_log_gvrh"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reusable Matbench crystal-graph cache")
    parser.add_argument("--task", default=TASK_NAME)
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument(
        "--output", default="cache/matbench_log_gvrh_fold0_r6_n12_s05.pt"
    )
    parser.add_argument("--cutoff", type=float, default=6.0)
    parser.add_argument("--max-neighbors", type=int, default=12)
    parser.add_argument("--rbf-step", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.force:
        print(f"Cache already exists: {output}. Use --force to rebuild it.")
        return

    benchmark = MatbenchBenchmark(autoload=False, subset=[args.task])
    task = getattr(benchmark, args.task)
    task.load()
    train_structures, train_targets = task.get_train_and_val_data(args.fold)
    test_structures, test_targets = task.get_test_data(args.fold, include_target=True)

    config = GraphConfig(
        cutoff=args.cutoff,
        max_neighbors=args.max_neighbors,
        rbf_step=args.rbf_step,
    )
    train_graphs = build_graphs(
        list(train_structures),
        list(train_targets),
        config,
        workers=args.workers,
        description="Official train+validation split",
    )
    test_graphs = build_graphs(
        list(test_structures),
        list(test_targets),
        config,
        workers=args.workers,
        description="Official test split",
    )
    save_graph_cache(
        output,
        train_graphs,
        test_graphs,
        train_structures.index,
        test_structures.index,
        args.task,
        args.fold,
        config,
    )
    print(
        f"Saved {len(train_graphs)} train+validation and {len(test_graphs)} test "
        f"graphs to {output} (edge_dim={config.edge_dim})."
    )


if __name__ == "__main__":
    main()
