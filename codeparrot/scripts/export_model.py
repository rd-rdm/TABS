#!/usr/bin/env python3
"""Export a complete checkpoint and verify the model reloaded from disk."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("cpu", "npu", "ddp"), default="npu")
    args = parser.parse_args()
    from codeparrot_training.exporting import export_model
    from codeparrot_training.runtime import project_path

    export_model(
        checkpoint=project_path(args.checkpoint),
        output=project_path(args.output),
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
