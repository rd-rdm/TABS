"""Verify released metrics, paired data order, baselines and source hashes."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_steps(points):
    steps = [point["step"] for point in points]
    periodic = list(range(1000, 100001, 1000))
    # Megatron evaluates once periodically and once again at the final step.
    if steps not in (periodic, periodic + [100000]):
        raise ValueError("unexpected validation step sequence")


def verify(root):
    manifest = load(root / "results/release_manifest.json")
    for name, expected_hash in manifest["sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected_hash:
            raise ValueError("release file hash mismatch: " + name)
    results = load(root / "results/results.json")
    protocol = load(root / "results/protocol.json")
    reference = load(root / "results/baseline.json")
    provenance = load(root / "results/source_snapshot.json")
    for name, expected in provenance["frozen_source_sha256"].items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("source hash mismatch: " + name)
    if hashlib.sha256((root / "results/protocol.json").read_bytes()).hexdigest() != provenance["source_protocol_sha256"]:
        raise ValueError("protocol hash mismatch")
    with gzip.open(root / "results/curves.json.gz", "rt", encoding="utf-8") as handle:
        curves = json.load(handle)
    trials = results["trials"]
    expected = {(opt, seed) for opt in ("adamw", "muon", "lamb", "signsgd") for seed in (42, 43, 44)}
    actual = {(row["optimizer"], row["seed"]) for row in trials}
    if len(trials) != 12 or actual != expected:
        raise ValueError("missing or duplicate optimizer/seed trials")
    paired_order = {}
    for row in trials:
        run = root / "results/audits" / row["run_id"]
        audit = load(run / "audit.json")
        baseline = load(run / "baseline.json")
        if not row["audited"] or not audit["ok"] or row["last_step"] != 100000:
            raise ValueError("incomplete or unaudited trial")
        if baseline["validation"] != reference["validation"]:
            raise ValueError("validation fingerprints differ")
        for metric, value in reference["losses"].items():
            if abs(baseline["losses"][metric] - value) > 5e-4:
                raise ValueError("initial loss differs")
        item = curves[row["run_id"]]
        training = item["training"]
        validation = item["validation"]
        if [point["step"] for point in training] != list(range(1, 100001)):
            raise ValueError("training steps missing or duplicated")
        validate_steps(validation)
        if any(not math.isfinite(point["loss"]) for points in (training, validation) for point in points):
            raise ValueError("nonfinite loss")
        if abs(validation[-1]["loss"] - row["validation_loss"]) > 1e-10:
            raise ValueError("final loss does not match curve")
        if abs(audit["final_validation"]["loss"] - row["validation_loss"]) > 1e-10:
            raise ValueError("final loss does not match audit")
        for rank in range(protocol["world_size"]):
            records = (run / ("data_order_rank%d.jsonl" % rank)).read_bytes()
            key = (row["seed"], rank)
            if key in paired_order and paired_order[key] != records:
                raise ValueError("paired training order differs")
            paired_order[key] = records
    for opt in ("adamw", "muon", "lamb", "signsgd"):
        values = [row["validation_loss"] for row in trials if row["optimizer"] == opt]
        record = results["aggregate"][opt]
        if record["n"] != 3 or abs(record["mean"] - statistics.mean(values)) > 1e-12:
            raise ValueError("aggregate mean mismatch")
        if abs(record["sample_sd"] - statistics.stdev(values)) > 1e-12:
            raise ValueError("aggregate SD mismatch")
    return {"ok": True, "trials": len(trials), "steps_per_trial": 100000,
            "source_files": len(provenance["frozen_source_sha256"]),
            "paired_seeds": [42, 43, 44]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(verify(parser.parse_args().root)))
