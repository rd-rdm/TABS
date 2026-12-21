#!/usr/bin/env python3
"""Create strict JSON, CSV and Markdown reports from all 20 formal slots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from conformer_benchmark.runner.summarize import summarize_matrix


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs" / "formal_protocol.yaml")
    parser.add_argument("--workload", type=Path, default=ROOT / "configs" / "workload.yaml")
    args = parser.parse_args()
    result = summarize_matrix(
        args.matrix_root.resolve(),
        protocol_path=args.protocol.resolve(),
        workload_path=args.workload.resolve(),
        report_dir=args.report_dir.resolve(),
    )
    print(json.dumps(result, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()

