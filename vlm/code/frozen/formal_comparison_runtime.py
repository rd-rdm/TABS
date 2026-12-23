"""Fixed evaluation batches and data-order fingerprints for paired trials."""

import copy
import hashlib
import json
import os
from pathlib import Path


def batch_digest(batch):
    digest = hashlib.sha256()
    for key in sorted(batch):
        value = batch[key]
        digest.update(key.encode())
        if hasattr(value, "detach"):
            value = value.detach().cpu().contiguous()
            digest.update(str((value.dtype, tuple(value.shape))).encode())
            digest.update(value.numpy().tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


class FixedCycle:
    def __init__(self, source, count, on_ready=None):
        if count < 1:
            raise ValueError("fixed validation must contain at least one batch")
        self.source = iter(source)
        self.count = count
        self.cache = []
        self.position = 0
        self.on_ready = on_ready

    def __iter__(self):
        return self

    def __next__(self):
        if len(self.cache) < self.count:
            batch = next(self.source)
            self.cache.append(copy.deepcopy(batch))
            if len(self.cache) == self.count and self.on_ready:
                self.on_ready([batch_digest(item) for item in self.cache])
        batch = self.cache[self.position]
        self.position = (self.position + 1) % self.count
        return copy.deepcopy(batch)


class AuditedTrain:
    def __init__(self, source, audit):
        self.source = iter(source)
        self.audit = audit
        self.count = 0
        self.digest = hashlib.sha256()

    def __iter__(self):
        return self

    def __next__(self):
        batch = next(self.source)
        self.digest.update(batch_digest(batch).encode())
        self.count += 1
        if self.count == 1 or self.count % 500 == 0:
            self.audit(self.count, self.digest.hexdigest())
        return batch


def fixed_provider(provider):
    def wrapped(*args, **kwargs):
        import torch.distributed as dist
        from megatron.training import get_args

        config = get_args()
        train, valid, test = provider(*args, **kwargs)
        run = Path(config.save).parent
        rank = dist.get_rank()
        count = config.eval_iters * config.global_batch_size // (
            config.micro_batch_size * config.data_parallel_size
        )

        def validation_ready(fingerprints):
            (run / f"validation_rank{rank}.json").write_text(
                json.dumps({"batches": count, "fingerprints": fingerprints}) + "\n"
            )

        def train_audit(batches, fingerprint):
            with (run / f"data_order_rank{rank}.jsonl").open("a") as handle:
                handle.write(json.dumps({"batches": batches, "sha256": fingerprint}) + "\n")

        return AuditedTrain(train, train_audit), FixedCycle(valid, count, validation_ready), test

    wrapped.is_distributed = True
    return wrapped


def evaluate_initial(forward_step, iterator, model, process_non_loss, config):
    import torch.distributed as dist
    from megatron.training import get_args, print_rank_0
    from megatron.training.training import evaluate

    args = get_args()
    if args.iteration != 0:
        raise RuntimeError("formal trials must start fresh from the pinned model")
    losses, _, timed_out = evaluate(
        forward_step, iterator, model, process_non_loss, config, verbose=False,
    )
    values = {key: float(value.item()) for key, value in losses.items()}
    if timed_out or not all(__import__("math").isfinite(v) for v in values.values()):
        raise RuntimeError("invalid baseline evaluation")
    error = [None]
    if dist.get_rank() == 0:
        suite = Path(os.environ["VLM_FORMAL_SUITE"])
        run = Path(args.save).parent
        fingerprints = [json.loads((run / f"validation_rank{rank}.json").read_text())
                        for rank in range(dist.get_world_size())]
        reference = suite / "baseline.json"
        record = {"losses": values, "validation": fingerprints, "run": run.name}
        if reference.exists():
            baseline = json.loads(reference.read_text())
            if baseline["validation"] != fingerprints:
                error[0] = "validation batches differ from the suite reference"
            elif any(abs(values[key] - baseline["losses"][key]) > 5e-4 for key in values):
                error[0] = "initial losses differ from the suite reference"
        else:
            reference.write_text(json.dumps(record, indent=2) + "\n")
        (run / "baseline.json").write_text(json.dumps(record, indent=2) + "\n")
    dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(error[0])
    print_rank_0("FORMAL_BASELINE " + json.dumps(values, sort_keys=True))
