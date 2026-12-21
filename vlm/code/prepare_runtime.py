"""Relocate the frozen experiment snapshot into a separate working directory."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys


def prepare(args):
    release = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.exists():
        raise ValueError("refusing to overwrite an existing runtime")
    for path in (args.suite / "READY.json", args.suite / "protocol.json",
                 args.suite / "initial_checkpoint/latest_checkpointed_iteration.txt"):
        if not path.is_file():
            raise ValueError("missing prepared experiment artifact: " + str(path))
    protocol = json.loads((args.suite / "protocol.json").read_text())
    if protocol["train_iters"] != 100000 or len(protocol["runs"]) != 12:
        raise ValueError("expected the prepared 100k, 12-trial suite")
    reference = json.loads((release / "results/protocol.json").read_text())
    if protocol["checkpoint"] != reference["checkpoint"]:
        raise ValueError("initial checkpoint metadata differs from the published experiment")
    ready = json.loads((args.suite / "READY.json").read_text())
    if not ready.get("ok"):
        raise ValueError("suite is not READY")
    paths = [(args.suite / "initial_checkpoint/iter_0020000" / name, info["sha256"])
             for name, info in protocol["checkpoint"].items()]
    paths += [(args.suite / name, expected) for name, expected in ready["sha256"].items()
              if name.startswith("data/")]
    for path, expected in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("experiment artifact hash mismatch: " + str(path))
    output.mkdir(parents=True)
    replacements = {
        "/storage/home/maysh/vlm_c4_fsdp3": str(args.root),
        "/storage/home/liuyx/vlm_c4_fsdp3": str(args.root),
        "/mnt/liuyx_data/miniconda/envs/cosmos3/bin/python": args.python,
        "/mnt/liuyx_data/code/Share/Megatron-LM": str(args.megatron),
        "/mnt/liuyx_data/code/Share/MindSpeed": str(args.mindspeed),
        "/mnt/liuyx_data/vlm_optimizer_bench/repos/MindSpeed-MM-1.0.0": str(args.mindspeed_mm),
        "/mnt/liuyx_data/vlm_optimizer_bench": str(args.assets),
        "/storage/Ascend/cann/set_env.sh": str(args.cann_env),
        "/mnt/liuyx_data/ImageNet_imagefolder": str(args.assets / "ImageNet_imagefolder"),
    }

    def relocate(text):
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    def write_text(path, text):
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)

    for source in (release / "code/frozen").iterdir():
        if source.suffix not in (".py", ".sh"):
            continue
        text = relocate(source.read_text(encoding="utf-8"))
        if source.name == "launch_vlm_fsdp3_stage.sh":
            text = text.replace('REPO="$BASE/repos/MindSpeed-MM-1.0.0"',
                                'REPO="' + str(args.mindspeed_mm) + '"')
            text = text.replace('MASTER_ADDR="${MASTER_ADDR:-10.1.0.154}"',
                                'MASTER_ADDR="${MASTER_ADDR:?set MASTER_ADDR to this node address}"')
            text = text.replace('BASE=' + str(args.assets), 'BASE="' + str(args.assets) + '"', 1)
            text = text.replace('[[ -d "$IMAGENET_ROOT/train" && -d "$IMAGENET_ROOT/val" ]]',
                                '[[ "$STAGE" != "vision" || ( -d "$IMAGENET_ROOT/train" && -d "$IMAGENET_ROOT/val" ) ]]')
            # Storage mount names are installation-specific; retain existence checks.
            start = text.index('for mount_path in /mnt/liuyx_data /storage; do')
            end = text.index('\ndone', start) + len('\ndone')
            text = text[:start] + '[[ -d "$ROOT" && -d "$BASE" ]] || exit 11' + text[end:]
        if source.name == "prepare_vlm_fsdp3_stage.py":
            text = text.replace('str(args.formal_root / "runs" / "formal_full_adamw_5b_v1")',
                                'str(Path(__file__).resolve().parent / "templates")')
        write_text(output / source.name, text)
    templates = output / "templates/config"
    templates.mkdir(parents=True)
    for source in (release / "config").glob("*.json"):
        write_text(templates / source.name, relocate(source.read_text(encoding="utf-8")))
    shutil.copy2(release / "code/run.sh", output / "run.sh")
    metadata = {"suite": str(args.suite.resolve()), "root": str(args.root.resolve()),
                "assets": str(args.assets.resolve()), "python": args.python,
                "algorithm_code_changed": False,
                "changes": ["installation paths", "base config location", "node address requirement",
                            "storage existence checks", "ImageNet check limited to vision-classifier stage"]}
    (output / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Prepared runtime:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--mindspeed-mm", type=Path, required=True)
    parser.add_argument("--mindspeed", type=Path, required=True)
    parser.add_argument("--megatron", type=Path, required=True)
    parser.add_argument("--cann-env", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    prepare(parser.parse_args())
