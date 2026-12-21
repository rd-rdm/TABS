#!/usr/bin/env python3
"""Atomically export and evaluate the offline-reloaded model."""

from __future__ import annotations
import importlib.util
import math
import os
import shutil
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from . import runtime as base
from .engine import runtime_for, evaluate, model_digest, consensus
from .recovery import verify_files, finite_state
from .data import MemmapTokenDataset
from .reporting import (
    atomic_write_json,
    atomic_write_bytes,
    load_json,
    sha256_file,
    utc_now,
)

LOSS_ATOL = 1e-6
POLICY = dict(
    schema_version=1,
    npu_attention_fp32=True,
    parameter_dtype="float32",
    npu_autocast_dtype="float16",
)


def verify_export(path):
    manifest = load_json(path / "export_manifest.json")
    if (path / "COMPLETED").read_text().strip() != sha256_file(
        path / "export_manifest.json"
    ):
        raise ValueError("export marker SHA mismatch")
    required = {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "provenance.json",
    }
    if manifest.get("schema_version") == 2:
        required.update(
            {
                "numerical_policy.json",
                "export_loading.py",
                "npu_attention.py",
                "README.md",
            }
        )
        if load_json(path / "numerical_policy.json") != POLICY:
            raise ValueError("export numerical policy mismatch")
    if not required <= set(manifest["files"]):
        raise ValueError("export inventory is incomplete")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or sha256_file(path / name) != digest:
            raise ValueError("export file SHA mismatch")
    return manifest


def compare_validation(source, actual):
    for key in ("contexts", "target_tokens", "sample_id_digest", "kind"):
        if actual[key] != source[key]:
            raise ValueError("reload validation coverage mismatch: " + key)
    if not math.isfinite(actual["loss"]) or not math.isclose(
        source["loss"], actual["loss"], rel_tol=0, abs_tol=LOSS_ATOL
    ):
        raise ValueError("reload full validation loss mismatch")


def rank_zero(runtime, action):
    error = None
    if runtime.rank == 0:
        try:
            action()
        except Exception as exc:
            error = exc
            print("rank zero export failure: " + repr(exc), flush=True)
    consensus(runtime, error is None, "rank zero export operation failed")


def load_shipped(path, device):
    spec = importlib.util.spec_from_file_location(
        "_shipped_export_loading", path / "export_loading.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_export_model(path, device=device)


def probe(model, ids, autocast):
    model.eval()
    with torch.no_grad(), autocast():
        output = model(input_ids=ids, use_cache=False)
        tail = output.logits[:, -1].float().cpu()
        prefix = model(input_ids=ids[:, :-1], use_cache=True)
        cached = (
            model(
                input_ids=ids[:, -1:],
                past_key_values=prefix.past_key_values,
                use_cache=True,
            )
            .logits.float()
            .cpu()
        )
    if not torch.isfinite(tail).all() or not torch.isfinite(cached).all():
        raise FloatingPointError("non-finite 1024-token or cached decoding probe")
    return tail, cached


def export_model(*, checkpoint, output, mode):
    from types import SimpleNamespace

    args = SimpleNamespace(checkpoint=checkpoint, output=output, mode=mode)
    cfg = load_json(checkpoint / "normalized_config.json")["config"]
    if mode == "cpu":
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("CPU export requires one process")
    if (
        output == checkpoint
        or checkpoint in output.parents
        or output in checkpoint.parents
    ):
        raise ValueError("export output must be separate from the checkpoint")
    runtime = runtime_for(args.mode)
    temporary = args.output.with_name("." + args.output.name + ".part")
    owns_temporary = False
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(cfg["training"]["deterministic_algorithms"])
        if not cfg["model"].get("npu_attention_fp32"):
            raise ValueError("export requires the FP32 attention policy")
        rank_zero(runtime, lambda: verify_files(args.checkpoint))
        manifest_sha = sha256_file(args.checkpoint / "checkpoint_manifest.json")
        if args.output.exists():
            exported = verify_export(args.output)
            if (
                exported["checkpoint_manifest_sha256"] != manifest_sha
                or exported.get("schema_version") != 2
                or (
                    runtime.device_type == "npu"
                    and not exported.get("npu_reload_verified")
                )
                or not exported.get("full_reload_validation_verified")
            ):
                raise ValueError(
                    "existing export has different lineage or lacks NPU reload acceptance"
                )
            return

        def create():
            temporary.parent.mkdir(parents=True, exist_ok=True)
            temporary.mkdir(exist_ok=False)

        rank_zero(runtime, create)
        owns_temporary = True
        model, model_config = base.build_model(cfg, cfg["training"]["seed"])
        state = load_file(str(args.checkpoint / "model.safetensors"))
        if not finite_state(state):
            raise FloatingPointError("non-finite export weights")
        model.load_state_dict(state, strict=True)
        del state
        expected_digest = model_digest(model)
        model.to(runtime.device)
        autocast, _ = base._amp_components(runtime, cfg["training"]["precision"])
        dataset = MemmapTokenDataset(
            cfg["data"]["input_dir"], cfg["data"]["manifest"], "validation"
        )
        print(f"rank {runtime.rank}: evaluating source checkpoint", flush=True)
        validation = evaluate(model, dataset, runtime, cfg, autocast, "full")
        ids = (
            dataset[runtime.rank % len(dataset)]["input_ids"]
            .unsqueeze(0)
            .to(runtime.device)
        )
        expected_probe = probe(model, ids, autocast)
        tokenizer = AutoTokenizer.from_pretrained(
            cfg["data"]["tokenizer_dir"], local_files_only=True
        )

        def save(model=model):
            model.config.npu_attention_fp32 = True
            model.cpu().save_pretrained(
                temporary, safe_serialization=True, max_shard_size="2GB"
            )
            tokenizer.save_pretrained(temporary)
            atomic_write_json(temporary / "numerical_policy.json", POLICY)
            package = Path(__file__).resolve().parent
            for name in ("export_loading.py", "npu_attention.py"):
                shutil.copy2(package / name, temporary / name)
            (temporary / "README.md").write_text("""# CodeParrot offline export

Weights are FP32. For NPU FP16 autocast, use the supplied loader to restore
FP32 upcast attention; ordinary Transformers from_pretrained does not install it.

```python
import importlib.util
from pathlib import Path
path = Path("/absolute/path/to/this/export")
spec = importlib.util.spec_from_file_location("export_loader", path / "export_loading.py")
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)
model = loader.load_export_model(path, device="npu:0")
```

Import torch_npu and select the NPU before loading. Wrap inference in
`torch_npu.npu.amp.autocast()` for the validated FP16 mixed precision policy.
Keep model parameters FP32; do not call model.half(). For generation specify
`use_cache=True` and decoding settings explicitly. Tokenizer and model use
BOS/EOS token 0, a 32768-token vocabulary and a 1024-token context.
Full evaluation and a 1024-token plus cached next-token probe were performed
on the disk-reloaded model. The verification device is recorded in
export_manifest.json together with results and hashes.
""")
            atomic_write_json(
                temporary / "provenance.json",
                dict(
                    created_at_utc=utc_now(),
                    config=cfg,
                    normalized_model=model_config,
                    checkpoint=str(args.checkpoint),
                    checkpoint_manifest_sha256=manifest_sha,
                    validation=validation,
                    model_sha256=expected_digest,
                    lineage=load_json(args.checkpoint / "lineage.json"),
                    exporter_sha256=sha256_file(Path(__file__)),
                ),
            )

        rank_zero(runtime, save)
        del save, model
        if runtime.device_type == "npu":
            torch.npu.empty_cache()
        reloaded = load_shipped(temporary, runtime.device)
        consensus(
            runtime,
            model_digest(reloaded) == expected_digest,
            "reload model SHA mismatch",
        )
        actual_tokenizer = AutoTokenizer.from_pretrained(
            temporary, local_files_only=True
        )
        consensus(
            runtime,
            actual_tokenizer.get_vocab() == tokenizer.get_vocab()
            and actual_tokenizer.special_tokens_map == tokenizer.special_tokens_map,
            "reload tokenizer mismatch",
        )
        actual_probe = probe(reloaded, ids, autocast)
        differences = [
            float((a - b).abs().max()) for a, b in zip(expected_probe, actual_probe)
        ]
        consensus(
            runtime,
            max(differences) == 0,
            "long-context/cache reload logits differ",
        )
        probe_difference = torch.tensor([max(differences)], device=runtime.device)
        if runtime.distributed:
            torch.distributed.all_reduce(
                probe_difference, op=torch.distributed.ReduceOp.MAX
            )
        print(f"rank {runtime.rank}: evaluating disk-reloaded model", flush=True)
        reloaded_validation = evaluate(
            reloaded, dataset, runtime, cfg, autocast, "full"
        )
        compare_validation(validation, reloaded_validation)

        def publish():
            export = dict(
                schema_version=2,
                checkpoint_manifest_sha256=manifest_sha,
                validation=reloaded_validation,
                source_validation=validation,
                reload_verified=True,
                tokenizer_reload_verified=True,
                npu_reload_verified=runtime.device_type == "npu",
                full_reload_validation_verified=True,
                validation_loss_atol=LOSS_ATOL,
                npu_probe=dict(
                    context_tokens=1024,
                    cached_next_token=True,
                    ranks=runtime.world_size,
                    max_abs_logit_difference=float(probe_difference.item()),
                ),
                runtime=dict(
                    torch=torch.__version__,
                    device_type=runtime.device_type,
                    world_size=runtime.world_size,
                    versions=base.runtime_versions(),
                ),
                files={
                    p.name: sha256_file(p) for p in temporary.iterdir() if p.is_file()
                },
            )
            atomic_write_json(temporary / "export_manifest.json", export)
            atomic_write_bytes(
                temporary / "COMPLETED",
                (sha256_file(temporary / "export_manifest.json") + "\n").encode(),
            )
            verify_export(temporary)
            os.replace(temporary, args.output)
            print("export completed: " + str(args.output), flush=True)

        rank_zero(runtime, publish)
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
        if runtime.rank == 0 and owns_temporary and temporary.exists():
            shutil.rmtree(temporary)
        if runtime.distributed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
