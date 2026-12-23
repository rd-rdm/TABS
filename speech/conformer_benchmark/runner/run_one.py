"""One auditable Conformer-CTC run on CPU or torchrun/HCCL."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import islice
import math
from pathlib import Path
import traceback
from typing import Any, Iterable

import torch

from ..config import (
    canonical_hash,
    load_optimizer,
    load_protocol,
    load_workload,
)
from ..data.loader import (
    CyclingTrainIterator,
    build_eval_loader,
    build_train_loader,
    load_prepared_data,
)
from ..evaluation.evaluator import EvaluationResult, evaluate_split
from ..evidence import formal_evidence_report
from ..model.conformer import build_historical_model, parameter_signature
from ..optim.factory import (
    build_optimizer, model_dropout_overrides, scheduler_target_steps, gradient_clip_override,
    effective_values,
)
from ..reproducibility import read_verified_evidence, sha256_file, write_json_exclusive
from ..runtime.checkpoint import capture_rng_state, restore_rng_state, save_checkpoint
from ..runtime.config import load_runtime_config
from ..runtime.device import device_evidence, resolve_device, seed_everything
from ..runtime.distributed import (
    RankInfo,
    barrier,
    broadcast_primary_decision,
    destroy_distributed,
    initialize_distributed,
)
from ..runtime.events import EventWriter
from ..runtime.model_state import average_model_state, unwrap_model
from ..runtime.timer import FirstTargetTracker, TargetObservation, TrainingTimer
from ..runtime.resume import prepare_resume, load_resume_state
from ..runtime.plateau import POLICY_NAME, ValidationPlateau, decay_endpoint
from .train import TrainingStepResult, train_step
from .observation import RunObservation, failure_status, require_finite_metric


@dataclass(frozen=True)
class RunRequest:
    workload_path: Path
    protocol_path: Path
    runtime_path: Path
    optimizer_path: Path
    data_manifest_path: Path
    output_dir: Path
    seed: int
    mode: str
    max_steps: int | None = None
    max_training_seconds: float | None = None
    eval_period_seconds: float | None = None
    eval_max_batches: int | None = None
    environment_manifest: Path | None = None
    model_signature_manifest: Path | None = None
    hardware_manifest: Path | None = None
    disable_step_limit: bool = False
    resume_manifest: Path | None = None
    resume_source: Path = Path('/resume_source')
    stop_policy: str = "legacy"
    plateau_min_delta: float = 0.0005
    plateau_patience: int = 6


def _data_matches_workload(prepared, workload, *, require_archives: bool) -> bool:
    source = prepared.manifest["source"]
    if source.get("workload_config_hash") != canonical_hash(workload):
        return False
    if require_archives and not source.get("archives_verified"):
        return False
    for name in ("train", "validation", "test"):
        actual = prepared.manifest["splits"][name]
        expected = workload.splits[name]
        if (
            actual["raw_examples"] != expected.raw_examples
            or actual["effective_examples"] != expected.effective_examples
        ):
            return False
    return True


def _optimizer_set(optimizer_path: Path, protocol) -> list:
    directory = optimizer_path.parent
    return [load_optimizer(directory / f"{name}.yaml") for name in protocol.optimizer_order]


def static_formal_report(request: RunRequest):
    workload = load_workload(request.workload_path)
    protocol = load_protocol(request.protocol_path)
    runtime = load_runtime_config(request.runtime_path)
    prepared = load_prepared_data(request.data_manifest_path)
    return formal_evidence_report(
        protocol=protocol,
        optimizer_configs=_optimizer_set(request.optimizer_path, protocol),
        runtime=runtime,
        data_manifest_verified=_data_matches_workload(
            prepared, workload, require_archives=True
        ),
        environment_manifest=request.environment_manifest,
        model_signature_manifest=request.model_signature_manifest,
        hardware_manifest=request.hardware_manifest,
        workload_path=request.workload_path,
        runtime_path=request.runtime_path,
        environment_plan_path=(
            Path(__file__).resolve().parents[2]
            / "provenance" / "formal_environment_plan.json"
        ),
    )


def _limited(batches: Iterable, maximum: int | None):
    return batches if maximum is None else islice(batches, maximum)

def _positive_limit(
    value: int | float | None, default: int | float, label: str
) -> int | float:
    result = default if value is None else value
    if isinstance(result, bool) or result <= 0:
        raise ValueError(f"{label} must be positive")
    return result



def _evaluate(
    *,
    model: torch.nn.Module,
    prepared,
    workload,
    runtime_config,
    runtime,
    rank,
    maximum_batches: int | None,
) -> list[EvaluationResult]:
    average_model_state(model)
    module = unwrap_model(model)
    results = []
    for split in ("validation", "test"):
        loader = build_eval_loader(
            prepared,
            split,
            rank=rank,
            global_batch_size=workload.global_batch_size,
            workers=runtime_config.dataloader_workers,
            pin_memory=runtime_config.pin_memory,
            prefetch_factor=runtime_config.prefetch_factor,
            persistent_workers=runtime_config.persistent_workers,
        )
        results.append(
            evaluate_split(
                split=split,
                model=module,
                batches=_limited(loader, maximum_batches),
                tokenizer=prepared.tokenizer,
                runtime=runtime,
                blank_id=workload.tokenizer.blank_id,
            )
        )
    return results


def _checkpoint_payload(
    *,
    rank: RankInfo,
    global_step: int,
    model: torch.nn.Module,
    optimizer_bundle,
    scaler,
    timer: TrainingTimer,
    tracker: FirstTargetTracker,
    train_iterator: CyclingTrainIterator,
    plateau: ValidationPlateau | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "rank": rank.rank,
        "world_size": rank.world_size,
        "global_step": global_step,
        "timer": timer.state_dict(),
        "targets": tracker.state_dict(),
        "train_iterator": train_iterator.state_dict(),
        "rng": capture_rng_state(),
    }
    if plateau is not None:
        payload["stopping"] = plateau.state_dict()
    if rank.is_primary:
        payload.update(
            {
                "model": unwrap_model(model).state_dict(),
                "optimizer": optimizer_bundle.optimizer.state_dict(),
                "scheduler": optimizer_bundle.scheduler.state_dict(),
                "scaler": None if scaler is None else scaler.state_dict(),
            }
        )
    return payload


def _plateau_for_request(request, optimizer_config, runtime_config, effective_horizon):
    if request.stop_policy not in {"legacy", "plateau"}:
        raise ValueError("unknown stop policy")
    if request.stop_policy == "legacy":
        return None
    if request.mode != "smoke":
        raise ValueError("plateau mode is a project protocol, not legacy formal certification")
    if request.max_steps is not None or request.max_training_seconds is not None:
        raise ValueError("plateau mode has no step/time cap; remove the explicit limits")
    if request.eval_max_batches is not None:
        raise ValueError("plateau stopping requires full validation/test evaluation")
    if request.eval_period_seconds not in (None, 2400):
        raise ValueError("approved plateau policy requires 2400 training seconds per evaluation")
    if not runtime_config.checkpoint_at_evaluation:
        raise ValueError("plateau mode requires evaluation checkpoints")
    if request.resume_manifest is not None:
        raise ValueError("legacy continuation is not a verified plateau migration; do not relabel a parent run")
    return ValidationPlateau(
        start_step=decay_endpoint(optimizer_config.name, effective_values(optimizer_config), effective_horizon),
        min_delta=request.plateau_min_delta, patience=request.plateau_patience,
    )


def run_one(request: RunRequest) -> dict[str, Any] | None:
    observation = RunObservation()
    if request.mode not in {"smoke", "formal"}:
        raise ValueError("run mode must be smoke or formal")
    workload = load_workload(request.workload_path)
    protocol = load_protocol(request.protocol_path)
    runtime_config = load_runtime_config(request.runtime_path)
    optimizer_config = load_optimizer(request.optimizer_path)
    effective_horizon = scheduler_target_steps(optimizer_config, workload.target_setting_step_hint)
    effective_clip = gradient_clip_override(optimizer_config, runtime_config.gradient_clip_norm)
    plateau = _plateau_for_request(request, optimizer_config, runtime_config, effective_horizon)
    prepared = load_prepared_data(request.data_manifest_path)
    if request.disable_step_limit and request.max_steps is not None:
        raise ValueError('max_steps and disable_step_limit are mutually exclusive')
    if request.mode == 'formal' and (request.resume_manifest or request.disable_step_limit):
        raise ValueError('project continuations are not externally certified formal runs')

    if request.mode == "formal":
        static_formal_report(request).require_ready()
        if request.seed not in protocol.seeds:
            raise ValueError("formal seed is not in the frozen protocol")
        if any(
            value is not None
            for value in (
                request.max_steps,
                request.max_training_seconds,
                request.eval_period_seconds,
                request.eval_max_batches,
            )
        ):
            raise ValueError("formal runs cannot override limits or truncate evaluation")

    rank = RankInfo.from_environment()
    if request.mode == "formal" and rank.world_size != protocol.world_size:
        raise ValueError("formal torchrun world size differs from protocol")
    runtime = resolve_device(
        runtime_config.device_kind,
        local_rank=rank.local_rank,
        precision=runtime_config.precision,
    )
    initialize_distributed(
        runtime, rank, timeout_seconds=runtime_config.distributed_timeout_sec
    )
    writer: EventWriter | None = None
    output_ready = False
    try:
        if rank.is_primary:
            request.output_dir.mkdir(parents=True, exist_ok=False)
            writer = EventWriter(request.output_dir / "events.jsonl", create=True)
        barrier()
        output_ready = True

        seed_everything(request.seed)
        dropout_rate, aux_dropout_rate = model_dropout_overrides(optimizer_config)
        model = build_historical_model(
            workload.model,
            vocab_size=workload.tokenizer.vocab_size,
            seed=request.seed,
            dropout_rate=dropout_rate,
            aux_dropout_rate=aux_dropout_rate,
        )
        signature = parameter_signature(model)
        if request.mode == "formal":
            expected = read_verified_evidence(
                request.model_signature_manifest, kind="model_signature"
            )
            expected_signature = expected["payload"].get("signature_sha256")
            if expected_signature != signature["sha256"]:
                raise ValueError("model signature differs from frozen evidence")
        model.to(runtime.device)
        if rank.world_size > 1:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[rank.local_rank] if runtime.kind == "npu" else None,
                output_device=rank.local_rank if runtime.kind == "npu" else None,
                broadcast_buffers=True,
            )
        optimizer_bundle = build_optimizer(
            optimizer_config,
            model.parameters(),
            target_steps=workload.target_setting_step_hint,
            allow_unfrozen=request.mode == "smoke",
        )
        scaler = runtime.make_grad_scaler()
        train_loader, train_sampler = build_train_loader(
            prepared,
            rank=rank,
            global_batch_size=workload.global_batch_size,
            seed=request.seed,
            workers=runtime_config.dataloader_workers,
            pin_memory=runtime_config.pin_memory,
            prefetch_factor=runtime_config.prefetch_factor,
            persistent_workers=runtime_config.persistent_workers,
        )
        train_iterator = CyclingTrainIterator(train_loader, train_sampler)

        max_steps = None if plateau is not None or request.disable_step_limit else int(_positive_limit(
            request.max_steps, workload.target_setting_step_hint, "max_steps"
        ))
        max_training_seconds = None if plateau is not None else float(_positive_limit(
            request.max_training_seconds, workload.max_runtime_sec, "max_training_seconds"
        ))
        eval_period = 2400.0 if plateau is not None else float(_positive_limit(
            request.eval_period_seconds, workload.eval_period_sec, "eval_period_seconds"
        ))
        evidence_paths = {
            "environment_manifest": request.environment_manifest,
            "model_signature_manifest": request.model_signature_manifest,
            "hardware_manifest": request.hardware_manifest,
        }
        evidence_hashes = {
            name: sha256_file(path)
            for name, path in evidence_paths.items() if path is not None
        }
        run_manifest = {
            "schema_version": 1,
            "mode": request.mode,
            "optimizer": optimizer_config.name,
            "seed": request.seed,
            "rank_topology": asdict(rank),
            "device": device_evidence(runtime),
            "hashes": {
                "workload": sha256_file(request.workload_path),
                "protocol": sha256_file(request.protocol_path),
                "runtime": sha256_file(request.runtime_path),
                "optimizer": sha256_file(request.optimizer_path),
                "data_manifest": sha256_file(request.data_manifest_path),
            },
            "evidence_hashes": evidence_hashes,
            "model_signature": signature,
            "limits": {
                "max_steps": max_steps,
                "scheduler_target_steps": None if optimizer_bundle.effective_values.get('scheduler') == 'linear_warmup_inverse_sqrt' else effective_horizon,
                "max_training_seconds": max_training_seconds,
                "eval_period_seconds": eval_period,
                "eval_max_batches": request.eval_max_batches,
            },
            "training_policy": {
                "gradient_clip_norm": effective_clip,
                "clip_foreach": False if effective_clip is not None else None,
                "clip_error_if_nonfinite": True if effective_clip is not None else None,
                "clipping_position": "after_ddp_backward_before_optimizer" if effective_clip is not None else None,
                "scheduler_class": type(optimizer_bundle.scheduler).__name__,
                "effective_optimizer_values": dict(optimizer_bundle.effective_values),
                "learning_rate_semantics": "learning_rate_used is this update; learning_rate is the next update",
            },
        }
        if plateau is not None:
            run_manifest["stopping_policy"] = {
                "name": POLICY_NAME, "monitor": "validation.wer", "units": "ratio",
                "min_delta": plateau.min_delta, "patience_evaluations": plateau.patience,
                "start_step": plateau.start_step, "test_target_stops_training": False,
                "time_limit_enabled": False, "step_limit_enabled": False,
                "reference": "last_effective_improvement_not_previous_observation",
                "best_model_selection": "lowest_full_validation_wer_earliest_tie",
            }
        timer = TrainingTimer()
        tracker = FirstTargetTracker(
            validation_target=workload.targets.validation_wer,
            test_target=workload.targets.test_wer,
        )
        global_step = 0
        next_evaluation = float(eval_period)
        last_step: TrainingStepResult | None = None
        final_evaluations: list[EvaluationResult] = []
        evaluation_history: list[dict[str, Any]] = []
        parent_training_seconds = 0.0
        resume_state = None
        best_evaluation = None
        best_checkpoint = None
        if request.resume_manifest is not None:
            resumed = prepare_resume(
                request.resume_manifest, parent_run=request.resume_source,
                optimizer=optimizer_config.name, seed=request.seed,
                world_size=rank.world_size,
                training_hashes={key: run_manifest['hashes'][key] for key in
                                 ('workload', 'runtime', 'optimizer', 'data_manifest')},
                protocol_sha256=run_manifest['hashes']['protocol'],
            )
            resume_state = load_resume_state(resumed, rank=rank.rank)
            if resumed.parent_manifest['model_signature'] != signature:
                raise ValueError('resume model signature changed')
            unwrap_model(model).load_state_dict(resume_state['model'], strict=True)
            optimizer_bundle.scheduler.load_state_dict(resume_state['scheduler'])
            optimizer_bundle.optimizer.load_state_dict(resume_state['optimizer'])
            if (scaler is None) != (resume_state['scaler'] is None):
                raise ValueError('resume scaler/precision mismatch')
            if scaler is not None:
                scaler.load_state_dict(resume_state['scaler'])
            train_iterator.load_state_dict(resume_state['train_iterator'])
            timer = TrainingTimer.from_state_dict(resume_state['timer'])
            if resume_state['targets']['targets'] != tracker.targets:
                raise ValueError('resume WER targets changed')
            tracker.first = {name: TargetObservation(**value) for name, value in
                             resume_state['targets']['first'].items()}
            global_step = resume_state['global_step']
            parent_training_seconds = timer.elapsed_seconds
            if parent_training_seconds >= max_training_seconds or tracker.formal_success:
                raise ValueError('parent already meets a terminal time/target condition')
            if max_steps is not None and global_step >= max_steps:
                raise ValueError('resume step limit must exceed parent global step')
            next_evaluation = (math.floor(parent_training_seconds / eval_period) + 1) * eval_period
            evaluation_history = list(resume_state['evaluation_history'])
            run_manifest['continuation'] = {
                'manifest_sha256': sha256_file(request.resume_manifest),
                'binding': resumed.manifest,
                'logical_run_key': f'{optimizer_config.name}:seed{request.seed}',
                'count_credit': 0, 'parent_global_step': global_step,
                'parent_training_seconds': parent_training_seconds,
                'parent_wall_seconds': resume_state['parent_wall_seconds'],
                'parent_evaluation_seconds': resume_state['parent_evaluation_seconds'],
                'protocol_changed': resume_state['protocol_changed'],
                'scheduler_policy': 'restore_unchanged_and_continue_naturally',
            }
            # Iterator construction/fast-forward consumes CPU RNG. Restore RNG last.
            restore_rng_state(resume_state['rng'])
            del resumed, resume_state
        if rank.is_primary:
            write_json_exclusive(request.output_dir / 'run_manifest.json', run_manifest)
            writer.append('run_started', run_manifest)
            if request.resume_manifest is not None:
                writer.append('checkpoint_restored', {
                    'global_step': global_step, 'training_seconds': parent_training_seconds,
                    'next_evaluation_training_seconds': next_evaluation,
                    'learning_rates': [group['lr'] for group in optimizer_bundle.optimizer.param_groups],
                    'train_iterator': train_iterator.state_dict(),
                    'world_size': rank.world_size, 'count_credit': 0,
                })
        # Restore/setup is explicitly outside cumulative training time.
        barrier()
        runtime.synchronize()
        stop_reason = 'max_training_seconds' if plateau is None else 'validation_plateau'
        timer.start()
        while max_steps is None or global_step < max_steps:
            last_step = train_step(
                model=model,
                batch=next(train_iterator),
                optimizer_bundle=optimizer_bundle,
                runtime=runtime,
                scaler=scaler,
                gradient_clip_norm=effective_clip,
                blank_id=workload.tokenizer.blank_id,
            )
            global_step += 1
            require_finite_metric(last_step.loss, "training CTC loss")
            due = bool(broadcast_primary_decision(
                int(rank.is_primary and (
                    timer.elapsed_seconds >= next_evaluation
                    or (max_training_seconds is not None and timer.elapsed_seconds >= max_training_seconds)
                    or (max_steps is not None and global_step >= max_steps)
                )),
                runtime,
            ))
            if not due:
                if rank.is_primary and (global_step <= 10 or global_step % 100 == 0):
                    writer.append("training_step", {"global_step": global_step, **asdict(last_step)})
                continue

            runtime.synchronize()
            training_seconds = timer.stop()
            with observation.measure_evaluation():
                final_evaluations = _evaluate(
                    model=model,
                    prepared=prepared,
                    workload=workload,
                    runtime_config=runtime_config,
                    runtime=runtime,
                    rank=rank,
                    maximum_batches=request.eval_max_batches,
                )
            timing_fields = observation.timing_fields()
            for metric in final_evaluations:
                require_finite_metric(metric.ctc_loss, f"{metric.split} CTC loss")
                require_finite_metric(metric.wer, f"{metric.split} WER")
            evaluation_history.extend(
                {
                    "global_step": global_step,
                    "training_seconds": training_seconds,
                    **timing_fields,
                    **asdict(result),
                }
                for result in final_evaluations
            )
            for result in final_evaluations:
                tracker.observe(
                    split=result.split,
                    wer=result.wer,
                    training_seconds=training_seconds,
                    global_step=global_step,
                )
            if plateau is not None:
                validation = next(value for value in final_evaluations if value.split == "validation")
                plateau.observe(wer=validation.wer, global_step=global_step, training_seconds=training_seconds)
                if plateau.best_step == global_step:
                    best_evaluation = {
                        "global_step": global_step, "training_seconds": training_seconds,
                        "metrics": [asdict(value) for value in final_evaluations],
                    }
            if rank.is_primary:
                writer.append(
                    "evaluation",
                    {
                        "global_step": global_step,
                        "training_seconds": training_seconds,
                        **timing_fields,
                        "metrics": [asdict(result) for result in final_evaluations],
                        "targets": tracker.state_dict(),
                        **({"stopping": plateau.state_dict()} if plateau is not None else {}),
                    },
                )
            if runtime_config.checkpoint_at_evaluation:
                checkpoint_path, checkpoint_hash = save_checkpoint(
                    request.output_dir / "checkpoints" / f"rank-{rank.rank:02d}",
                    global_step=global_step,
                    payload=_checkpoint_payload(
                        rank=rank,
                        global_step=global_step,
                        model=model,
                        optimizer_bundle=optimizer_bundle,
                        scaler=scaler,
                        timer=timer,
                        tracker=tracker,
                        train_iterator=train_iterator,
                        plateau=plateau,
                    ),
                )
                barrier()
                if rank.is_primary:
                    writer.append(
                        "checkpoint",
                        {
                            "global_step": global_step,
                            "rank0_path": checkpoint_path.relative_to(request.output_dir).as_posix(),
                            "rank0_sha256": checkpoint_hash,
                            "all_ranks_checkpointed": True,
                        },
                    )
                    if plateau is not None and plateau.best_step == global_step:
                        best_checkpoint = {
                            "global_step": global_step,
                            "rank0_path": checkpoint_path.relative_to(request.output_dir).as_posix(),
                            "rank0_sha256": checkpoint_hash,
                            "rank_checkpoint_pattern": f"checkpoints/rank-*/checkpoint-step-{global_step:07d}-*.pt",
                            "world_size": rank.world_size, "all_ranks_checkpointed": True,
                            "selection": "lowest_full_validation_wer_earliest_tie",
                            "evaluation": best_evaluation,
                        }
            # Rank-zero time is the scored time. Non-primary clocks must not
            # independently stop or continue the distributed training loop.
            stop_code = 0
            if rank.is_primary:
                if plateau is not None:
                    stop_code = 4 if plateau.converged else 0
                elif tracker.formal_success:
                    stop_code = 1
                elif training_seconds >= max_training_seconds:
                    stop_code = 2
                elif max_steps is not None and global_step >= max_steps:
                    stop_code = 3
            stop_code = broadcast_primary_decision(stop_code, runtime)
            if stop_code:
                stop_reason = {
                    1: "test_target_reached",
                    2: "max_training_seconds",
                    3: "max_steps",
                    4: "validation_plateau",
                }[stop_code]
                break
            while next_evaluation <= training_seconds:
                next_evaluation += eval_period
            timer.start()

        result = {
            "schema_version": 1,
            "status": ("converged" if plateau is not None and plateau.converged else
                       "success" if tracker.formal_success else "algorithm_failure"),
            "stop_reason": stop_reason,
            "optimizer": optimizer_config.name,
            "seed": request.seed,
            "global_step": global_step,
            "training_seconds": timer.elapsed_seconds,
            "segment_training_seconds": timer.elapsed_seconds - parent_training_seconds,
            "parent_training_seconds": parent_training_seconds,
            **observation.timing_fields(),
            "last_training_step": None if last_step is None else asdict(last_step),
            "evaluations": [asdict(value) for value in final_evaluations],
            "evaluation_history": evaluation_history,
            "targets": tracker.state_dict(),
        }
        if plateau is not None:
            result.update({
                "stopping_policy": run_manifest["stopping_policy"],
                "stopping": plateau.state_dict(),
                "best_validation_evaluation": best_evaluation,
                "best_checkpoint": best_checkpoint,
                "convergence_meaning": "declared_validation_early_stopping_rule_not_former_test_target",
            })
        if request.resume_manifest is not None:
            result['continuation'] = run_manifest['continuation']
        if rank.is_primary:
            if plateau is not None:
                if best_checkpoint is None:
                    raise RuntimeError("plateau termination lacks the selected checkpoint")
                write_json_exclusive(request.output_dir / "best_checkpoint.json", best_checkpoint)
            writer.append("run_finished", result)
            write_json_exclusive(request.output_dir / "result.json", result)
        barrier()
        return result if rank.is_primary else None
    except Exception as exc:
        failure = {
            "status": failure_status(exc),
            "rank": rank.rank,
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            **observation.timing_fields(),
        }
        if output_ready:
            # Do not run another collective after a rank-local OOM: peers can
            # already be blocked in backward. Keep its originating evidence.
            failure_dir = request.output_dir / "failures"
            try:
                failure_dir.mkdir(parents=True, exist_ok=True)
                write_json_exclusive(failure_dir / f"rank-{rank.rank:02d}.json", failure)
                if rank.is_primary and writer is not None:
                    writer.append("run_failed", failure)
            except OSError:
                pass  # Preserve the original error if the output storage failed.
        raise
    finally:
        destroy_distributed()
