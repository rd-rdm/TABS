#!/usr/bin/env python3
"""Download, preprocess, validate and freeze the benchmark LibriSpeech data."""

from __future__ import annotations

import argparse
from pathlib import Path

from conformer_benchmark.data.prepare import prepare_librispeech
from conformer_benchmark.data.manifest import verify_data_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workload",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "workload.yaml",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--raw-librispeech-root",
        type=Path,
        help="Use an already extracted LibriSpeech directory; archives remain unverified.",
    )
    parser.add_argument("--workers", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = prepare_librispeech(
        workload_path=args.workload,
        data_root=args.data_root,
        raw_librispeech_root=args.raw_librispeech_root,
        workers=args.workers,
    )
    manifest = verify_data_manifest(manifest_path)
    print(f"verified data manifest: {manifest_path}")
    for name, split in manifest["splits"].items():
        print(
            f"{name}: raw={split['raw_examples']} "
            f"effective={split['effective_examples']} "
            f"rejections={split['rejections']}"
        )
    if not manifest["source"]["archives_verified"]:
        print("WARNING: official archive checksums are not verified; formal runs remain blocked")


if __name__ == "__main__":
    main()
