#!/usr/bin/env python3
"""Download pinned CodeParrot inputs without downloading pretrained weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "codeparrot/codeparrot-small"
MODEL_REVISION = "e7e4f5d39319551a760f07c0e1035e379617c721"
DATA_REPO = "codeparrot/codeparrot-clean"
DATA_REVISION = "35a59fb025bc0a102f7d96eac09d145b896d487b"
MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)


def resolve(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def file_info(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def publish(path, value):
    temporary = path.with_suffix(".json.part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def tokenizer_assets(target):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    manifest_path = target / "artifact_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["repository"] != MODEL_REPO
            or manifest["revision"] != MODEL_REVISION
        ):
            raise ValueError("existing tokenizer has a different source revision")
        for name, info in manifest["files"].items():
            if file_info(target / name) != info:
                raise ValueError(f"existing tokenizer changed: {name}")
        print(f"Tokenizer already prepared: {target}")
        return
    snapshot_download(
        MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=target,
        allow_patterns=list(MODEL_FILES),
    )
    if any(
        p.suffix in (".bin", ".pt", ".pth", ".safetensors") for p in target.iterdir()
    ):
        raise ValueError("tokenizer directory must not contain model weights")
    config = AutoConfig.from_pretrained(target, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        target, local_files_only=True, use_fast=True
    )
    if (
        config.vocab_size,
        config.n_layer,
        config.n_head,
        config.n_embd,
        config.n_positions,
    ) != (32768, 12, 12, 768, 1024):
        raise ValueError("unexpected CodeParrot model architecture")
    if not tokenizer.is_fast or len(tokenizer) != 32768 or tokenizer.eos_token_id != 0:
        raise ValueError("unexpected CodeParrot tokenizer")
    (target / "REPOSITORY").write_text(MODEL_REPO + "\n")
    (target / "REVISION").write_text(MODEL_REVISION + "\n")
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": MODEL_REPO,
        "revision": MODEL_REVISION,
        "files": {
            name: file_info(target / name)
            for name in (*MODEL_FILES, "REPOSITORY", "REVISION")
        },
        "tokenizer": {
            "is_fast": True,
            "vocab_size": tokenizer.vocab_size,
            "length_with_added_tokens": len(tokenizer),
            "eos_token_id": tokenizer.eos_token_id,
        },
        "policy": {
            "model_weights_downloaded": False,
            "weights_initialization": "random_from_local_config",
        },
    }
    publish(manifest_path, manifest)
    print(f"Tokenizer prepared: {target}")


def raw_data(target):
    from huggingface_hub import snapshot_download

    names = [f"file-{index:012d}.json.gz" for index in range(1, 55)]
    snapshot_download(
        DATA_REPO,
        repo_type="dataset",
        revision=DATA_REVISION,
        local_dir=target,
        allow_patterns=names,
        max_workers=4,
    )
    publish(
        target / "source_manifest.json",
        {
            "schema_version": 1,
            "repository": DATA_REPO,
            "revision": DATA_REVISION,
            "files": {name: file_info(target / name) for name in names},
        },
    )
    print(f"54 raw shards prepared: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=("tokenizer", "data", "all"), default="tokenizer"
    )
    parser.add_argument(
        "--tokenizer-dir", default="artifacts/codeparrot-small-tokenizer"
    )
    parser.add_argument("--raw-dir", default="data/raw/codeparrot-clean")
    args = parser.parse_args()
    if args.only in ("tokenizer", "all"):
        tokenizer_assets(resolve(args.tokenizer_dir))
    if args.only in ("data", "all"):
        raw_data(resolve(args.raw_dir))


if __name__ == "__main__":
    main()
