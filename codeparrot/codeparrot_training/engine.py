"""Long-running, fail-fast training with periodic evaluation and exact recovery."""

from __future__ import annotations
import contextlib
import copy
import hashlib
import math
import os
import signal
import time
import traceback
from pathlib import Path
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from . import runtime as base
from .runtime import initialize_runtime as runtime_for
from .checkpoint import (
    capture_rng_state,
    restore_rng_state,
    unwrap_model,
    load_checkpoint,
    save_checkpoint,
)
from .data import MemmapTokenDataset
from .recovery import (
    finite_state,
    resolve_valid,
    publish_pointer,
    retain_checkpoints,
    abandon_future,
)
from .contract import STAGE, budget, validation_ids, classify_failure, canonical_events
from .loss import next_token_loss
from .optimizers import build_optimizer, parameter_group_manifest
from .reporting import (
    atomic_write_json,
    append_jsonl,
    load_json,
    read_jsonl,
    sha256_file,
    canonical_json_sha256,
    utc_now,
    percentile,
)
from .sampler import sample_id_digest


def consensus(runtime, okay, message):
    value = torch.tensor([int(bool(okay))], dtype=torch.int32, device=runtime.device)
    if runtime.distributed:
        torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MIN)
    if not value.item():
        raise FloatingPointError(message)


def tensors_finite(values):
    flags = [torch.isfinite(t).all() for t in values if t is not None]
    return bool(torch.stack(flags).all().item()) if flags else True


def evaluate(model, dataset, runtime, config, autocast, kind="subset"):
    """Uneven, non-padding validation; no DDP forwards or training RNG mutation."""
    rng = capture_rng_state(runtime.device_type)
    was_training = model.training
    started = time.perf_counter()
    all_ids = validation_ids(
        len(dataset),
        None if kind == "full" else config["validation"]["subset_contexts"],
    )
    ids = all_ids[runtime.rank :: runtime.world_size]
    raw_model = unwrap_model(model)
    raw_model.eval()
    (loss_sum, tokens) = (0.0, 0)
    local_finite = True
    try:
        loader = DataLoader(
            dataset,
            sampler=base.ListSampler(ids),
            batch_size=config["training"]["micro_batch_size"],
            drop_last=False,
            num_workers=0,
            generator=torch.Generator().manual_seed(90000 + runtime.rank),
        )
        with torch.no_grad():
            for batch in loader:
                targets = batch["targets"].to(runtime.device)
                with autocast():
                    logits = raw_model(
                        input_ids=batch["input_ids"].to(runtime.device), use_cache=False
                    ).logits
                    loss = next_token_loss(logits, targets)
                scalar = float(loss.item())
                local_finite = local_finite and math.isfinite(scalar)
                loss_sum += scalar * targets.numel() if math.isfinite(scalar) else 0.0
                tokens += targets.numel()
        consensus(runtime, local_finite, "non-finite validation loss")
        sums = torch.tensor([loss_sum], dtype=torch.float32, device=runtime.device)
        counts = torch.tensor([tokens], dtype=torch.int64, device=runtime.device)
        if runtime.distributed:
            torch.distributed.all_reduce(sums)
            torch.distributed.all_reduce(counts)
        total_tokens = int(counts.item())
        mean = float(sums.item()) / total_tokens
        if not math.isfinite(mean) or mean > 700:
            raise FloatingPointError("non-finite validation perplexity")
        return dict(
            kind=kind,
            loss=mean,
            perplexity=math.exp(mean),
            contexts=total_tokens // 1024,
            target_tokens=total_tokens,
            sample_id_digest=sample_id_digest(all_ids),
            seconds=time.perf_counter() - started,
        )
    finally:
        model.train(was_training)
        restore_rng_state(rng, runtime.device_type)


def model_digest(model):
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(name.encode())
        digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_config(config, world_size):
    if world_size < 1:
        raise ValueError("world size must be positive")


def run_training(
    *,
    mode,
    config_path,
    run_id,
    output_dir,
    checkpoint_dir,
    state_dir,
    report_path,
    script_path,
    resume="none",
    stop_after_step=None,
    config=None,
):
    config = config if config is not None else base.load_normalized_config(config_path)
    rank = int(os.environ.get("RANK", "0"))
    for directory in (output_dir, checkpoint_dir, state_dir):
        directory.mkdir(parents=True, exist_ok=True)
    metrics_path = state_dir / "metrics.jsonl"
    progress_path = state_dir / f"progress_rank_{rank:03d}.json"
    segment = f"{time.time_ns()}-{os.getpid()}"
    (started, segment_clock) = (utc_now(), time.monotonic())
    runtime = None
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    state = dict(
        global_step=0,
        attempted_steps=0,
        successful_updates=0,
        epoch=0,
        sampler_cursor=0,
        trained_contexts=0,
        trained_target_tokens=0,
        best_step=None,
        best_loss=None,
        validations={},
        optimizer_steps_skipped=0,
        training_seconds=0.0,
    )
    report = dict(
        schema_version=1,
        training_version=STAGE,
        run_id=run_id,
        optimizer=config["optimizer"]["name"],
        status="running",
        started_at_utc=started,
        effective_config=config,
        segment_id=segment,
        segments=[],
    )
    previous = (
        load_json(report_path) if resume != "none" and report_path.is_file() else {}
    )
    report["segments"] = list(previous.get("segments", []))
    report["segments"].append(
        dict(segment_id=segment, started_at_utc=started, status="running")
    )
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    handlers = {
        s: signal.signal(s, request_stop) for s in (signal.SIGTERM, signal.SIGINT)
    }

    def event(event_type, **values):
        if rank == 0:
            append_jsonl(
                metrics_path,
                dict(
                    event=event_type,
                    timestamp_utc=utc_now(),
                    run_id=run_id,
                    segment_id=segment,
                    global_step=state["global_step"],
                    **values,
                ),
            )

    def progress(phase, status="running"):
        atomic_write_json(
            progress_path,
            dict(
                status=status,
                phase=phase,
                pid=os.getpid(),
                process_start_ticks=Path(f"/proc/{os.getpid()}/stat")
                .read_text()
                .split()[21],
                segment_id=segment,
                updated_at_utc=utc_now(),
                **{k: v for (k, v) in state.items() if k != "validations"},
            ),
        )

    try:
        if rank == 0 and resume != "none" and metrics_path.exists():
            with metrics_path.open("rb+") as stream:
                stream.seek(0, 2)
                end = stream.tell()
                if end:
                    stream.seek(end - 1)
                    if stream.read(1) != b"\n":
                        stream.seek(max(0, end - 1024 * 1024))
                        tail = stream.read()
                        boundary = tail.rfind(b"\n")
                        if boundary < 0 and end > len(tail):
                            raise ValueError("JSONL trailing record exceeds 1 MiB")
                        cut = end - len(tail) + boundary + 1
                        (state_dir / f"truncated_tail_{segment}.bin").write_bytes(
                            tail[boundary + 1 :]
                        )
                        stream.truncate(cut)
                        stream.flush()
                        os.fsync(stream.fileno())
        progress("startup")
        if rank == 0:
            atomic_write_json(report_path, report)
        torch.use_deterministic_algorithms(
            config["training"].get("deterministic_algorithms", True)
        )
        runtime = runtime_for(mode)
        validate_config(config, runtime.world_size)
        lineage = base.build_lineage(config_path, config, script_path)
        (model, model_config) = base.build_model(config, config["training"]["seed"])
        initial_model_sha = model_digest(model)
        model.to(runtime.device)
        optimizer = build_optimizer(model, config)
        groups = parameter_group_manifest(optimizer)
        scheduler = base.build_scheduler(optimizer, config)
        (autocast, scaler) = base._amp_components(
            runtime, config["training"]["precision"]
        )
        if scaler is not None:
            scaler = type(scaler)(
                enabled=True,
                init_scale=config["training"]["amp_init_scale"],
                growth_interval=config["training"]["amp_growth_interval"],
            )
        normalized = dict(
            config=copy.deepcopy(config),
            normalized_model=model_config,
            runtime_world_size=runtime.world_size,
            runtime_mode=mode,
            optimizer_groups=groups,
            stage=STAGE,
        )
        if runtime.distributed:
            model = DistributedDataParallel(
                model,
                device_ids=[runtime.local_rank],
                broadcast_buffers=False,
                find_unused_parameters=config["training"]["ddp_find_unused_parameters"],
                static_graph=config["training"]["ddp_static_graph"],
            )
        data = config["data"]
        train = MemmapTokenDataset(
            data["input_dir"], data["manifest"], "train", context_length=1024
        )
        validation = MemmapTokenDataset(
            data["input_dir"], data["manifest"], "validation", context_length=1024
        )
        if len(train) < runtime.world_size:
            raise ValueError("training data must contain at least world_size contexts")
        base.seed_everything(config["training"]["seed"] + 10000 + rank)
        if resume != "none":
            (path, rejected) = resolve_valid(
                checkpoint_dir,
                resume,
                normalized_config=normalized,
                lineage=lineage,
                world_size=runtime.world_size,
            )
            state = load_checkpoint(
                path,
                rank=rank,
                world_size=runtime.world_size,
                device_type=runtime.device_type,
                device=runtime.device,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                normalized_config=normalized,
                lineage=lineage,
            )
            consensus(
                runtime,
                finite_state(optimizer.state_dict())
                and tensors_finite(model.parameters()),
                "non-finite restored state",
            )
            if rank == 0:
                abandon_future(
                    checkpoint_dir, state["global_step"], segment, state["best_step"]
                )
                for rejection in rejected:
                    event("checkpoint_rejected", **rejection)
            if runtime.distributed:
                torch.distributed.barrier()
        report.update(
            lineage=lineage,
            normalized_config_sha256=canonical_json_sha256(normalized),
            normalized_model_config_sha256=canonical_json_sha256(model_config),
            initial_model_sha256=initial_model_sha,
            parameter_count=base.EXPECTED_PARAMETERS,
            parameter_groups=groups,
            world_size=runtime.world_size,
            runtime=base.runtime_versions(),
            budget=budget(
                len(train),
                runtime.world_size,
                config["training"]["micro_batch_size"],
                config["training"]["gradient_accumulation_steps"],
                config["training"]["max_steps"],
            ),
            mode=mode,
        )
        event("segment_start", resume=resume, optimizer=config["optimizer"]["name"])
        report["segments"][-1]["start_global_step"] = state["global_step"]
        if rank == 0:
            atomic_write_json(report_path, report)

        def validation_at_step(kind):
            key = f"{state['global_step']}:{kind}"
            if key in state["validations"]:
                return (state["validations"][key], False)
            progress("validation")
            value = evaluate(model, validation, runtime, config, autocast, kind)
            state["validations"][key] = value
            event(
                "validation",
                **value,
                cumulative_target_tokens=state["trained_target_tokens"],
                training_seconds=state["training_seconds"],
            )
            improved = False
            if kind == "subset" and state["global_step"] > 0:
                if state["best_loss"] is None or value["loss"] < state["best_loss"]:
                    (state["best_loss"], state["best_step"]) = (
                        value["loss"],
                        state["global_step"],
                    )
                    improved = True
            return (value, improved)

        if state["global_step"] == 0:
            validation_at_step("subset")
            if 0 in config["validation"]["full_steps"]:
                validation_at_step("full")
        training = config["training"]
        (batch, accumulation) = (
            training["micro_batch_size"],
            training["gradient_accumulation_steps"],
        )
        local_contexts = batch * accumulation
        endpoint = training["max_steps"]
        if stop_after_step is not None and (
            not state["global_step"] < stop_after_step <= endpoint
        ):
            raise ValueError(
                "stop step must be after checkpoint and no later than run endpoint"
            )
        remaining = endpoint - state["global_step"]
        if remaining < 0:
            raise ValueError("checkpoint exceeds run endpoint")
        model.train()
        if runtime.device_type == "npu":
            torch.npu.reset_peak_memory_stats(runtime.device)
        sequence = base.TrainingSequenceSampler(
            dataset_size=len(train),
            count=remaining * local_contexts,
            rank=rank,
            world_size=runtime.world_size,
            seed=training["seed"],
            epoch=state["epoch"],
            cursor=state["sampler_cursor"],
            fingerprint=lineage["data_manifest"]["sha256"],
        )
        loader = DataLoader(
            train,
            sampler=sequence,
            batch_size=batch,
            drop_last=True,
            num_workers=data["num_workers"],
            pin_memory=False,
            generator=torch.Generator().manual_seed(training["seed"] + 20000 + rank),
            **dict(
                persistent_workers=data.get("persistent_workers", True),
                prefetch_factor=data.get("prefetch_factor", 2),
            )
            if data["num_workers"]
            else {},
        )
        iterator = iter(loader)
        initial_parameter = next(model.parameters()).detach().clone()
        first_update = None
        stopped = False
        while state["global_step"] < endpoint:
            progress("training")
            clock = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            state["attempted_steps"] += 1
            (ids, local_loss) = ([], 0.0)
            timing = dict(
                data_wait_seconds=0.0,
                host_to_device_seconds=0.0,
                forward_seconds=0.0,
                backward_seconds=0.0,
                optimizer_seconds=0.0,
            )
            for micro in range(accumulation):
                before = time.perf_counter()
                item = next(iterator)
                timing["data_wait_seconds"] += time.perf_counter() - before
                ids.extend(item["sample_id"].tolist())
                before = time.perf_counter()
                (inputs, targets) = (
                    item["input_ids"].to(runtime.device),
                    item["targets"].to(runtime.device),
                )
                base.synchronize(runtime)
                timing["host_to_device_seconds"] += time.perf_counter() - before
                context = (
                    model.no_sync()
                    if runtime.distributed and micro < accumulation - 1
                    else contextlib.nullcontext()
                )
                with context:
                    before = time.perf_counter()
                    with autocast():
                        logits = model(input_ids=inputs, use_cache=False).logits
                        raw_loss = next_token_loss(logits, targets)
                    consensus(
                        runtime,
                        torch.isfinite(raw_loss).item(),
                        "non-finite training loss",
                    )
                    base.synchronize(runtime)
                    timing["forward_seconds"] += time.perf_counter() - before
                    before = time.perf_counter()
                    loss = raw_loss / accumulation
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    base.synchronize(runtime)
                    timing["backward_seconds"] += time.perf_counter() - before
                local_loss += float(raw_loss.item()) / accumulation
            before = time.perf_counter()
            if scaler is not None:
                scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["optimizer"]["gradient_clip"]
            )
            consensus(
                runtime,
                torch.isfinite(norm).item(),
                "non-finite gradient norm after AMP unscale",
            )
            used_lrs = [group["lr"] for group in optimizer.param_groups]
            old_scale = float(scaler.get_scale()) if scaler else 1.0
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            new_scale = float(scaler.get_scale()) if scaler else 1.0
            consensus(runtime, new_scale >= old_scale, "AMP skipped optimizer step")
            consensus(
                runtime, tensors_finite(model.parameters()), "non-finite updated model"
            )
            consensus(
                runtime,
                finite_state(optimizer.state_dict()),
                "non-finite updated optimizer state",
            )
            scheduler.step()
            base.synchronize(runtime)
            timing["optimizer_seconds"] += time.perf_counter() - before
            seconds = base._all_reduce_value(
                runtime,
                time.perf_counter() - clock,
                torch.distributed.ReduceOp.MAX if runtime.distributed else None,
            )
            loss_value = (
                base._all_reduce_value(runtime, local_loss) / runtime.world_size
            )
            local_epoch_size = (
                len(train) - len(train) % runtime.world_size
            ) // runtime.world_size
            epoch_ids = [
                (state["epoch"] + (state["sampler_cursor"] + i) // local_epoch_size)
                * len(train)
                + sample
                for (i, sample) in enumerate(ids)
            ]
            summary = base._global_sample_summary(runtime, epoch_ids)
            if summary["duplicate_count"]:
                raise RuntimeError("duplicate (epoch, sample_id) in optimizer step")
            raw_summary = base._global_sample_summary(runtime, ids)
            (epoch, cursor) = base._advance_position(
                len(train),
                config=config,
                fingerprint=lineage["data_manifest"]["sha256"],
                runtime=runtime,
                epoch=state["epoch"],
                cursor=state["sampler_cursor"],
                count=local_contexts,
            )
            tokens = local_contexts * runtime.world_size * 1024
            state.update(
                global_step=state["global_step"] + 1,
                successful_updates=state["successful_updates"] + 1,
                epoch=epoch,
                sampler_cursor=cursor,
                trained_contexts=state["trained_contexts"] + tokens // 1024,
                trained_target_tokens=state["trained_target_tokens"] + tokens,
                last_loss=loss_value,
                last_gradient_norm=float(norm.item()),
                last_amp_scale=new_scale,
                last_learning_rate=used_lrs[0],
                training_seconds=state["training_seconds"] + seconds,
            )
            if first_update is None:
                first_update = float(
                    (next(model.parameters()).detach() - initial_parameter)
                    .abs()
                    .sum()
                    .item()
                )
            memory = base._memory_by_rank(runtime)
            event(
                "optimizer_step",
                loss=loss_value,
                learning_rate=used_lrs[0],
                learning_rates=used_lrs,
                gradient_norm=float(norm.item()),
                amp_scale=new_scale,
                optimizer_step_skipped=False,
                successful_updates=state["successful_updates"],
                attempted_steps=state["attempted_steps"],
                contexts=tokens // 1024,
                target_tokens=tokens,
                cumulative_target_tokens=state["trained_target_tokens"],
                epoch=epoch,
                sampler_cursor=cursor,
                sample_id_digest=raw_summary["global_digest"],
                epoch_sample_id_digest=summary["global_digest"],
                sampler=summary,
                step_seconds=seconds,
                tokens_per_second=tokens / seconds,
                training_seconds=state["training_seconds"],
                timing=timing,
                memory_by_rank=memory,
                timing_semantics="synchronized_host_spans",
                parameter_update_l1=first_update,
            )
            step = state["global_step"]
            flag = torch.tensor(
                [
                    int(
                        stop_requested
                        or (state_dir / "stop.request").exists()
                        or (stop_after_step is not None and step >= stop_after_step)
                    )
                ],
                dtype=torch.int32,
                device=runtime.device,
            )
            if runtime.distributed:
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            stopped = bool(flag.item())
            improved = False
            if step % config["validation"]["every"] == 0 or step == endpoint or stopped:
                (_, improved) = validation_at_step("subset")
            if step in config["validation"]["full_steps"] or step == endpoint:
                validation_at_step("full")
            save = (
                step % training["checkpoint_every"] == 0
                or improved
                or stopped
                or (step == endpoint)
                or (step in config["checkpoint"]["milestone_steps"])
            )
            if save:
                progress("checkpoint")
                consensus(
                    runtime,
                    finite_state(optimizer.state_dict())
                    and finite_state(scheduler.state_dict()),
                    "non-finite optimizer state before checkpoint",
                )
                before = time.perf_counter()
                save_checkpoint(
                    checkpoint_dir,
                    step=step,
                    rank=rank,
                    world_size=runtime.world_size,
                    device_type=runtime.device_type,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    trainer_state=state,
                    normalized_config=normalized,
                    lineage=lineage,
                )
                if rank == 0:
                    if state["best_step"]:
                        publish_pointer(checkpoint_dir, "best", state["best_step"])
                    removed = retain_checkpoints(
                        checkpoint_dir,
                        keep_recent=config["checkpoint"]["keep_recent"],
                        best_step=state["best_step"],
                        milestones=config["checkpoint"]["milestone_steps"],
                    )
                    event(
                        "checkpoint",
                        seconds=time.perf_counter() - before,
                        removed=removed,
                    )
                if runtime.distributed:
                    torch.distributed.barrier()
            progress("training")
            if stopped:
                break
        (final_validation, _) = validation_at_step("subset")
        if (
            state["global_step"] in config["validation"]["full_steps"]
            or state["global_step"] == endpoint
        ):
            (final_full, _) = validation_at_step("full")
        else:
            final_full = None
        is_completed = state["global_step"] == endpoint
        status = "completed" if is_completed else "stopped"
        progress("idle", status)
        event("segment_end", status=status, seconds=time.monotonic() - segment_clock)
        if rank == 0:
            active = canonical_events(read_jsonl(metrics_path))
            steps = [e for e in active if e["event"] == "optimizer_step"]
            losses = [e["loss"] for e in steps]
            report["segments"][-1].update(
                status=status,
                completed_at_utc=utc_now(),
                global_step=state["global_step"],
                seconds=time.monotonic() - segment_clock,
            )
            report.update(
                status=status,
                completed_at_utc=utc_now(),
                **state,
                validation=final_validation,
                full_validation=final_full,
                initial_full_validation=state["validations"].get("0:full"),
                initial_loss=losses[0] if losses else None,
                final_loss=losses[-1] if losses else None,
                first_parameter_update_l1=first_update
                or previous.get("first_parameter_update_l1")
                or (steps[0].get("parameter_update_l1") if steps else None),
                controlled_stop=status == "stopped",
                nonfinite_gradient_steps=0,
                throughput=dict(
                    tokens_per_second_p50=percentile(
                        [e["tokens_per_second"] for e in steps[5:]], 0.5
                    ),
                    tokens_per_second_p95=percentile(
                        [e["tokens_per_second"] for e in steps[5:]], 0.95
                    ),
                ),
                checks=dict(
                    finite_loss="ok",
                    finite_gradients="ok",
                    checkpoint_complete="ok",
                    next_token_targets="ok",
                    model_parameter_count="ok",
                    parameter_update="ok",
                ),
            )
            atomic_write_json(report_path, report)
            atomic_write_json(
                output_dir / "run_summary.json",
                dict(
                    schema_version=1,
                    training_version=STAGE,
                    status=status,
                    run_id=run_id,
                    mode=mode,
                    world_size=runtime.world_size,
                    global_step=state["global_step"],
                    normalized_config_sha256=report["normalized_config_sha256"],
                    data_manifest_sha256=lineage["data_manifest"]["sha256"],
                    metrics=dict(
                        file=str(metrics_path), sha256=sha256_file(metrics_path)
                    ),
                    report=dict(file=str(report_path), sha256=sha256_file(report_path)),
                    checkpoint_root=str(checkpoint_dir),
                    latest_checkpoint=load_json(checkpoint_dir / "latest.json"),
                    checkpoint_required=True,
                    completed_at_utc=utc_now(),
                ),
            )
    except BaseException as exc:
        failure = dict(
            type=type(exc).__name__,
            category=classify_failure(str(exc)),
            message=str(exc),
            traceback=traceback.format_exc(),
        )
        atomic_write_json(state_dir / f"failure_rank_{rank:03d}.json", failure)
        progress("failed", "failed")
        if rank == 0:
            report["segments"][-1].update(
                status="failed", seconds=time.monotonic() - segment_clock
            )
            report.update(
                status="failed",
                failed_at_utc=utc_now(),
                failure=failure,
                global_step=state["global_step"],
                attempted_steps=state["attempted_steps"],
                successful_updates=state["successful_updates"],
            )
            atomic_write_json(report_path, report)
            event(
                "segment_end",
                status="failed",
                failure=failure,
                attempted_steps=state["attempted_steps"],
                successful_updates=state["successful_updates"],
                seconds=time.monotonic() - segment_clock,
            )
        raise
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        if (
            runtime is not None
            and runtime.distributed
            and torch.distributed.is_initialized()
        ):
            torch.distributed.destroy_process_group()
