"""Strict, read-only restoration of a clean step-limited parent run.

The resume manifest contains only paths relative to the separately supplied
parent_run mount. Protocol changes are reported; training-input changes, crash
recovery and checkpoint selection by guesswork are rejected. Launcher exit
evidence remains the launcher's responsibility in addition to these run files.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from ..reproducibility import canonical_json_bytes, sha256_file
from .checkpoint import load_checkpoint
from .events import verify_event_log


TRAINING_HASH_KEYS = ("workload", "runtime", "optimizer", "data_manifest")
POLICY = "continue_clean_max_steps_v1"
PARENT_FILES = ("run_manifest.json", "result.json", "events.jsonl")


@dataclass(frozen=True)
class PreparedResume:
    parent_run: Path
    manifest: dict[str, Any]
    parent_manifest: dict[str, Any]
    parent_result: dict[str, Any]
    common_checkpoint: dict[str, Any]
    rank_checkpoints: dict[int, dict[str, Any]]
    protocol_changed: bool
    resume_manifest_sha256: str


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _mapping(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"expected mapping: {path}")
    return value


def _integer(value: Any, *, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool) and isinstance(value, (int, float))
        and math.isfinite(value) and value >= 0
    )


def _digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        char in "0123456789abcdef" for char in value
    )


def _inside(root: Path, relative: str) -> Path:
    _require(isinstance(relative, str) and bool(relative), "empty parent-relative path")
    candidate = PurePosixPath(relative)
    _require(
        not candidate.is_absolute() and ".." not in candidate.parts
        and "\\" not in relative and ":" not in relative,
        f"unsafe parent-relative path: {relative}",
    )
    path = root.joinpath(*candidate.parts).resolve(strict=True)
    _require(root in path.parents and path.is_file(), f"parent path escapes run: {relative}")
    return path


def _training_hashes(values: Mapping[str, str]) -> dict[str, str]:
    _require(isinstance(values, Mapping), "training hashes must be a mapping")
    output = {key: values.get(key) for key in TRAINING_HASH_KEYS}
    _require(all(_digest(value) for value in output.values()), "missing or invalid training hash")
    return output


def _integrity(manifest: Mapping[str, Any]) -> str:
    unsigned = {key: value for key, value in manifest.items() if key != "integrity_sha256"}
    return hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()


def _validate_target_state(value: Any, thresholds: dict[str, float], *, final_step: int) -> None:
    _require(
        isinstance(value, dict) and set(value) == {"targets", "first"}
        and value.get("targets") == thresholds and isinstance(value.get("first"), dict)
        and set(value["first"]) <= set(thresholds), "invalid first-target state structure",
    )
    for split, observation in value["first"].items():
        _require(
            isinstance(observation, dict)
            and set(observation) == {"split", "wer", "target", "training_seconds", "global_step"}
            and observation["split"] == split
            and all(_finite(observation[name]) for name in ("wer", "target", "training_seconds"))
            and observation["target"] == thresholds[split]
            and observation["wer"] <= thresholds[split]
            and _integer(observation["global_step"], minimum=1)
            and observation["global_step"] <= final_step,
            "invalid first-target observation",
        )


def _reconstruct_evaluations(
    events: list[dict[str, Any]], *, thresholds: dict[str, float], final_step: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    history: list[dict[str, Any]] = []
    first: dict[str, Any] = {}
    previous_step = 0
    previous_times = {name: 0.0 for name in ("training_seconds", "evaluation_seconds", "wall_seconds")}
    for event in events:
        if event["event_type"] != "evaluation":
            continue
        payload = event["payload"]
        step, metrics = payload.get("global_step"), payload.get("metrics")
        _require(
            _integer(step, minimum=1) and previous_step < step <= final_step
            and isinstance(metrics, list) and len(metrics) == 2
            and all(isinstance(metric, dict) for metric in metrics)
            and {metric.get("split") for metric in metrics} == {"validation", "test"},
            "parent evaluation events have invalid steps or incomplete splits",
        )
        for name, previous in previous_times.items():
            _require(_finite(payload.get(name)) and payload[name] >= previous, "parent evaluation timing is invalid")
        timing = {name: payload[name] for name in previous_times}
        for metric in metrics:
            _require(
                _finite(metric.get("wer")) and _finite(metric.get("ctc_loss")),
                "parent evaluation event contains non-finite metrics",
            )
            split = metric["split"]
            history.append({"global_step": step, **timing, **metric})
            if split not in first and metric["wer"] <= thresholds[split]:
                first[split] = {
                    "split": split, "wer": float(metric["wer"]), "target": thresholds[split],
                    "training_seconds": float(payload["training_seconds"]), "global_step": step,
                }
        _validate_target_state(payload.get("targets"), thresholds, final_step=final_step)
        _require(
            payload["targets"] == {"targets": thresholds, "first": first},
            "parent evaluation first-target state differs from observed history",
        )
        previous_step, previous_times = step, timing
    return history, first


def _inspect_parent(
    root: Path, *, optimizer: str, seed: int, world_size: int,
    training_hashes: Mapping[str, str], expected_files: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    _require(_integer(seed) and _integer(world_size, minimum=1), "invalid requested seed/topology")
    hashes = _training_hashes(training_hashes)
    paths = {name: _inside(root, name) for name in PARENT_FILES}
    actual_files = {name: sha256_file(path) for name, path in paths.items()}
    if expected_files is not None:
        _require(dict(expected_files) == actual_files, "parent source file hash mismatch")
    parent = _mapping(paths["run_manifest.json"])
    result = _mapping(paths["result.json"])
    events = verify_event_log(paths["events.jsonl"])
    _require(
        parent.get("continuation") is None and result.get("continuation") is None,
        "recursive continuation parents are unsupported; require a single original segment",
    )
    _require(
        parent.get("mode") in {"smoke", "formal"}
        and parent.get("optimizer") == optimizer and parent.get("seed") == seed
        and parent.get("rank_topology", {}).get("world_size") == world_size
        and result.get("optimizer") == optimizer and result.get("seed") == seed,
        "parent optimizer, seed, mode, or world size mismatch",
    )
    _require(_training_hashes(parent.get("hashes", {})) == hashes, "parent training-input hashes differ")
    _require(_digest(parent.get("hashes", {}).get("protocol")), "parent protocol hash missing")
    _require(
        len(events) >= 4 and events[0]["event_type"] == "run_started"
        and events[0]["payload"] == parent
        and events[-1]["event_type"] == "run_finished"
        and events[-1]["payload"] == result
        and not any(event["event_type"] in {"run_failed", "run_finished"} for event in events[:-1])
        and sum(event["event_type"] == "run_started" for event in events) == 1,
        "parent events are incomplete, contradictory, or contain a crash",
    )
    _require(not any((root / "failures").glob("*.json")), "parent has rank failure evidence")
    step = result.get("global_step")
    _require(
        result.get("status") == "algorithm_failure" and result.get("stop_reason") == "max_steps"
        and _integer(step, minimum=1) and parent.get("limits", {}).get("max_steps") == step
        and parent.get("limits", {}).get("eval_max_batches") is None,
        "only a clean full-evaluation max_steps parent can continue",
    )
    for name in ("training_seconds", "evaluation_seconds", "wall_seconds"):
        _require(_finite(result.get(name)), f"invalid parent {name}")
    _require(
        result["training_seconds"] + result["evaluation_seconds"] <= result["wall_seconds"] + 1e-6,
        "parent timing totals are contradictory",
    )
    targets = result.get("targets")
    _require(
        isinstance(targets, dict) and isinstance(targets.get("targets"), dict)
        and set(targets["targets"]) == {"validation", "test"}
        and all(_finite(value) for value in targets["targets"].values())
        and isinstance(targets.get("first"), dict) and "test" not in targets["first"],
        "parent target state is invalid or already reached test target",
    )
    _validate_target_state(targets, targets["targets"], final_step=step)
    history = result.get("evaluation_history")
    evaluations = result.get("evaluations")
    _require(isinstance(history, list) and bool(history), "parent lacks evaluation history")
    _require(
        isinstance(evaluations, list) and len(evaluations) == 2
        and all(isinstance(metric, dict) for metric in evaluations), "parent lacks full final metrics",
    )
    _require({item.get("split") for item in evaluations} == {"validation", "test"}, "parent final splits differ")
    for metric in [*history, *evaluations]:
        _require(
            isinstance(metric, dict) and metric.get("split") in {"validation", "test"}
            and _finite(metric.get("wer")) and _finite(metric.get("ctc_loss")),
            "parent has invalid evaluation metrics",
        )
    reconstructed_history, reconstructed_first = _reconstruct_evaluations(
        events, thresholds=targets["targets"], final_step=step,
    )
    _require(history == reconstructed_history, "parent evaluation_history differs from evaluation events")
    _require(targets["first"] == reconstructed_first, "parent first-target result differs from history")
    checkpoint_event, evaluation_event = events[-2], events[-3]
    _require(
        checkpoint_event["event_type"] == "checkpoint"
        and checkpoint_event["payload"].get("global_step") == step
        and checkpoint_event["payload"].get("all_ranks_checkpointed") is True
        and evaluation_event["event_type"] == "evaluation"
        and evaluation_event["payload"].get("global_step") == step
        and evaluation_event["payload"].get("training_seconds") == result["training_seconds"]
        and evaluation_event["payload"].get("metrics") == evaluations
        and evaluation_event["payload"].get("targets") == targets,
        "parent does not end with the final full evaluation and all-rank checkpoint",
    )
    _require(actual_files == {name: sha256_file(path) for name, path in paths.items()}, "parent changed during validation")
    return parent, result, events, actual_files


def _read_checkpoints(
    root: Path, bindings: list[dict[str, Any]], *, parent: dict[str, Any],
    result: dict[str, Any], final_event: dict[str, Any], world_size: int,
) -> dict[int, dict[str, Any]]:
    _require(
        isinstance(bindings, list) and len(bindings) == world_size
        and all(isinstance(item, dict) for item in bindings)
        and [item.get("rank") for item in bindings] == list(range(world_size)),
        "resume must bind each checkpoint rank exactly once in rank order",
    )
    states: dict[int, dict[str, Any]] = {}
    step = result["global_step"]
    for rank, item in enumerate(bindings):
        digest, relative = item.get("sha256"), item.get("path")
        _require(_digest(digest), f"invalid checkpoint hash for rank {rank}")
        expected_name = f"checkpoints/rank-{rank:02d}/checkpoint-step-{step:07d}-{digest[:16]}.pt"
        _require(relative == expected_name, f"checkpoint path is not final rank {rank} step {step}")
        path = _inside(root, relative)
        # This hashes before trusted pickle loading. All ranks are checked once
        # in this process, and the loaded state is reused by load_resume_state.
        state = load_checkpoint(path, expected_sha256=digest)
        _require(
            state.get("schema_version") == 1 and state.get("rank") == rank
            and state.get("world_size") == world_size and state.get("global_step") == step,
            f"checkpoint identity mismatch for rank {rank}",
        )
        iterator, rng, timer = state.get("train_iterator"), state.get("rng"), state.get("timer")
        _require(
            isinstance(iterator, dict) and set(iterator) == {"epoch", "batches_in_epoch"}
            and all(_integer(value) for value in iterator.values()),
            f"invalid iterator state for rank {rank}",
        )
        _require(isinstance(rng, dict) and {"python", "numpy", "torch"} <= set(rng), f"missing RNG state for rank {rank}")
        if parent.get("device", {}).get("kind") == "npu":
            _require(isinstance(rng.get("npu"), (list, tuple)) and bool(rng["npu"]), f"missing NPU RNG for rank {rank}")
        _require(
            isinstance(timer, dict) and set(timer) == {"accumulated_seconds"}
            and _finite(timer["accumulated_seconds"]), f"invalid timer state for rank {rank}",
        )
        _require(
            isinstance(state.get("targets"), dict)
            and state["targets"].get("targets") == result["targets"]["targets"],
            f"checkpoint targets differ for rank {rank}",
        )
        states[rank] = state
    common = states[0]
    _require(
        final_event.get("rank0_path") == bindings[0]["path"]
        and final_event.get("rank0_sha256") == bindings[0]["sha256"],
        "rank-zero checkpoint differs from final checkpoint event",
    )
    _require(
        common["timer"]["accumulated_seconds"] == result["training_seconds"]
        and common["targets"] == result["targets"], "rank-zero checkpoint timing or targets differ from result",
    )
    _require(
        all(isinstance(common.get(key), dict) for key in ("model", "optimizer", "scheduler"))
        and "scaler" in common and (common["scaler"] is None or isinstance(common["scaler"], dict)),
        "rank-zero checkpoint lacks complete shared training state",
    )
    return states


def build_resume_manifest(
    parent_run: str | Path, *, optimizer: str, seed: int, world_size: int,
    training_hashes: Mapping[str, str],
) -> dict[str, Any]:
    """Return a verified binding; caller writes it with write_json_exclusive."""
    root = Path(parent_run).resolve(strict=True)
    parent, result, events, files = _inspect_parent(
        root, optimizer=optimizer, seed=seed, world_size=world_size,
        training_hashes=training_hashes,
    )
    bindings = []
    for rank in range(world_size):
        directory = root / "checkpoints" / f"rank-{rank:02d}"
        candidates = list(directory.glob(f"checkpoint-step-{result['global_step']:07d}-*.pt"))
        _require(len(candidates) == 1, f"rank {rank} has missing or ambiguous final checkpoint")
        relative = candidates[0].relative_to(root).as_posix()
        path = _inside(root, relative)
        bindings.append({"rank": rank, "path": relative, "sha256": sha256_file(path)})
    _read_checkpoints(root, bindings, parent=parent, result=result, final_event=events[-2]["payload"], world_size=world_size)
    manifest = {
        "schema_version": 1, "kind": "conformer_resume_manifest", "policy": POLICY,
        "optimizer": optimizer, "seed": seed, "world_size": world_size,
        "parent_global_step": result["global_step"], "parent_files": files,
        "training_hashes": _training_hashes(training_hashes),
        "parent_protocol_sha256": parent["hashes"]["protocol"],
        "checkpoints": bindings,
    }
    manifest["integrity_sha256"] = _integrity(manifest)
    return manifest


def prepare_resume(
    resume_manifest_path: str | Path, *, parent_run: str | Path,
    optimizer: str, seed: int, world_size: int, training_hashes: Mapping[str, str],
    protocol_sha256: str | None = None,
) -> PreparedResume:
    root = Path(parent_run).resolve(strict=True)
    source = Path(resume_manifest_path)
    manifest = _mapping(source)
    _require(
        manifest.get("schema_version") == 1 and manifest.get("kind") == "conformer_resume_manifest"
        and manifest.get("policy") == POLICY and manifest.get("integrity_sha256") == _integrity(manifest),
        "invalid resume manifest schema or integrity",
    )
    _require(
        manifest.get("optimizer") == optimizer and manifest.get("seed") == seed
        and manifest.get("world_size") == world_size
        and manifest.get("training_hashes") == _training_hashes(training_hashes),
        "resume binding identity or training hashes differ",
    )
    _require(isinstance(manifest.get("parent_files"), dict), "resume parent hashes missing")
    parent, result, events, _ = _inspect_parent(
        root, optimizer=optimizer, seed=seed, world_size=world_size,
        training_hashes=training_hashes, expected_files=manifest["parent_files"],
    )
    _require(
        manifest.get("parent_global_step") == result["global_step"]
        and manifest.get("parent_protocol_sha256") == parent["hashes"]["protocol"],
        "resume binding parent step or protocol differs",
    )
    states = _read_checkpoints(
        root, manifest.get("checkpoints"), parent=parent, result=result,
        final_event=events[-2]["payload"], world_size=world_size,
    )
    if protocol_sha256 is not None:
        _require(_digest(protocol_sha256), "invalid current protocol hash")
    return PreparedResume(
        parent_run=root, manifest=manifest, parent_manifest=parent, parent_result=result,
        common_checkpoint=states[0], rank_checkpoints=states,
        protocol_changed=protocol_sha256 is not None and protocol_sha256 != parent["hashes"]["protocol"],
        resume_manifest_sha256=sha256_file(source),
    )


def load_resume_state(prepared: PreparedResume, *, rank: int) -> dict[str, Any]:
    """Expose verified state without re-reading or re-hashing large files.

Call once per process. The caller builds the optimizer/scheduler and data
iterator first, restores their states, then restores rng last. No training
object is modified by this function.
"""
    _require(_integer(rank) and rank in prepared.rank_checkpoints, "resume rank out of range")
    own, common, parent = prepared.rank_checkpoints[rank], prepared.common_checkpoint, prepared.parent_result
    return {
        **{key: common[key] for key in ("model", "optimizer", "scheduler", "scaler")},
        "rng": own["rng"], "train_iterator": own["train_iterator"],
        "global_step": common["global_step"], "timer": common["timer"], "targets": common["targets"],
        "evaluation_history": parent["evaluation_history"], "evaluations": parent["evaluations"],
        "parent_training_seconds": parent["training_seconds"],
        "parent_wall_seconds": parent["wall_seconds"],
        "parent_evaluation_seconds": parent["evaluation_seconds"],
        "protocol_changed": prepared.protocol_changed,
    }
