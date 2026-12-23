"""Persistent single-node queue: one independent trial on each of eight NPUs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from campaign_spec import BASE, COMMON, DATASETS, OPTIMIZERS, SEEDS, SWEEPS

CODE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def source_hashes():
    return {str(path.relative_to(CODE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(CODE.rglob("*.py"))}


def make_plan(root):
    hashes = source_hashes()
    source_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    records = {}

    def add(task, fold, seed, optimizer, parameters, group):
        config = dict(COMMON, **parameters, task=task, fold=fold, seed=seed, optimizer=optimizer)
        identity = json.dumps({"config": config, "source_id": source_id}, sort_keys=True)
        key = f"{task}_{optimizer}_f{fold}_s{seed}_" + hashlib.sha256(identity.encode()).hexdigest()[:16]
        if key not in records:
            records[key] = {"id": key, "config": config, "groups": []}
        if group not in records[key]["groups"]:
            records[key]["groups"].append(group)

    # Main runs are queued first, interleaving datasets and optimizers.
    for fold in range(5):
        for seed in SEEDS:
            for task in DATASETS:
                for optimizer in OPTIMIZERS:
                    add(task, fold, seed, optimizer, BASE.copy(), "main")
    for axis, values in SWEEPS.items():
        for value in values:
            for seed in SEEDS[:5]:
                for task in DATASETS:
                    for optimizer in OPTIMIZERS:
                        parameters = BASE.copy()
                        field = axis
                        if axis == "momentum_or_beta1":
                            field = "beta1" if optimizer in ("adamw", "nadamw") else "momentum"
                        parameters[field] = value
                        add(task, 0, seed, optimizer, parameters, f"sensitivity:{axis}")
    assert len(records) == 4800, len(records)
    assert sum("main" in item["groups"] for item in records.values()) == 1600
    assert sum(any(group.startswith("sensitivity:") for group in item["groups"])
               for item in records.values()) == 3360
    return {"created_at": now(), "source_id": source_id, "source_files": hashes,
            "datasets": DATASETS, "seeds": SEEDS, "common": COMMON,
            "baseline": BASE, "sweeps": SWEEPS, "trials": list(records.values()),
            "protocol": {"main_folds": list(range(5)), "main_seeds": 10,
                         "sensitivity_fold": 0, "sensitivity_seeds": 5,
                         "main_runs": 1600, "sensitivity_runs_including_shared": 3360,
                         "shared_baseline_runs": 160, "unique_runs": 4800,
                         "selection": "Sensitivity uses validation only. Main configurations are frozen before test evaluation.",
                         "scope": "50-epoch fixed-budget comparison; no claim of full convergence",
                         "batch_axis": "Same epochs imply different optimizer-update budgets; report updates and wall time too.",
                         "nag_zero_momentum": "Nesterov disabled at momentum=0; this endpoint is plain SGD with decoupled decay.",
                         "graph_config": "Fixed within each dataset and all optimizers; existing MP graph settings retained.",
                         "failures": "Divergence and OOM remain reported results; no hyperparameter substitution."}}


def command_for(job, root, device):
    config = job["config"]
    command = [sys.executable, "-u", str(CODE / "train.py"),
               "--cache", str(root / "cache" / config["task"] / f"fold{config['fold']}.pt"),
               "--output-dir", str(root / "runs" / job["id"]), "--device", "npu:0", "--resume"]
    for key, value in config.items():
        if key not in {"task", "fold"}:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    if "main" in job["groups"]:
        command.append("--eval-test")
    environment = os.environ.copy()
    environment.update({"ASCEND_RT_VISIBLE_DEVICES": str(device), "BENCH_PHYSICAL_DEVICE_ID": str(device),
                        "PYTHONPATH": str(CODE) + os.pathsep + environment.get("PYTHONPATH", ""),
                        "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                        "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4"})
    return command, environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--source-cache", required=True, type=Path)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    root = args.campaign.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in ("runs", "cache", "logs"):
        (root / name).mkdir(exist_ok=True)
    lock = (root / "scheduler.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read_json(root / "plan.json")
    if plan is None:
        plan = make_plan(root)
        write_json(root / "plan.json", plan)
    elif plan["source_files"] != source_hashes():
        raise ValueError("Frozen campaign source differs from plan.json; use a new campaign directory")
    if args.plan_only:
        print(json.dumps({"unique_runs": len(plan["trials"]), "source_id": plan["source_id"]}))
        return
    write_json(root / "scheduler_process.json", {"pid": os.getpid(), "started_at": now(), "argv": sys.argv})
    devices = [int(item) for item in args.devices.split(",")]
    assert len(devices) == len(set(devices)) and devices
    stopping = False
    blocked_reason = None

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    pending, completed, failures = [], {}, {}
    for job in plan["trials"]:
        folder = root / "runs" / job["id"]
        metrics = read_json(folder / "metrics.json")
        terminal = read_json(folder / "terminal.json")
        if metrics and metrics.get("status") == "complete" and metrics.get("epochs_ran") == COMMON["epochs"]:
            completed[job["id"]] = metrics
        elif terminal:
            failures[job["id"]] = terminal
        else:
            pending.append(job)
    preparing, prepare_failed, active = {}, {}, {}
    consecutive_errors = 0
    started_at = now()
    last_status = 0.0
    print(f"{now()} Starting queue: {len(pending)} pending, {len(completed)} complete, devices={devices}", flush=True)
    while pending or active or preparing:
        if (root / "STOP_AFTER_CURRENT").exists():
            stopping = True
        for task, item in list(preparing.items()):
            code = item["process"].poll()
            if code is None:
                continue
            item["log"].close()
            del preparing[task]
            if code != 0 or not (root / "cache" / task / "ready.json").exists():
                prepare_failed[task] = {"returncode": code, "log": str(root / "logs" / f"prepare_{task}.log")}
                print(f"{now()} PREPARATION_FAILED {task}", flush=True)
            else:
                print(f"{now()} DATA_READY {task}", flush=True)
        if not stopping:
            for task in DATASETS:
                if len(preparing) >= 2:
                    break
                if task in preparing or task in prepare_failed or (root / "cache" / task / "ready.json").exists():
                    continue
                handle = (root / "logs" / f"prepare_{task}.log").open("a", buffering=1)
                command = [sys.executable, "-u", str(CODE / "prepare_campaign_data.py"),
                           "--campaign", str(root), "--source-cache", str(args.source_cache),
                           "--task", task, "--workers", "12"]
                process = subprocess.Popen(command, cwd=CODE, stdout=handle, stderr=subprocess.STDOUT)
                preparing[task] = {"process": process, "log": handle}
        for device, item in list(active.items()):
            returncode = item["process"].poll()
            if returncode is None:
                continue
            item["log"].close()
            job = item["job"]
            folder = root / "runs" / job["id"]
            metrics = read_json(folder / "metrics.json")
            failure = read_json(folder / "failure.json", {})
            attempts = read_json(folder / "attempts.json", [])
            attempts[-1].update({"finished_at": now(), "returncode": returncode, "failure": failure or None})
            write_json(folder / "attempts.json", attempts)
            if returncode == 0 and metrics and metrics.get("epochs_ran") == COMMON["epochs"]:
                completed[job["id"]] = metrics
                consecutive_errors = 0
                print(f"{now()} COMPLETE {job['id']} ({len(completed)}/{len(plan['trials'])})", flush=True)
            else:
                status = failure.get("status", "failed")
                if status in {"diverged", "out_of_memory"}:
                    consecutive_errors = 0
                else:
                    consecutive_errors += 1
                if status == "failed" and len(attempts) < 2:
                    pending.append(job)
                    print(f"{now()} RETRY {job['id']}", flush=True)
                else:
                    terminal = {"status": status, "returncode": returncode, "failure": failure,
                                "attempts": len(attempts), "finished_at": now()}
                    write_json(folder / "terminal.json", terminal)
                    failures[job["id"]] = terminal
                    print(f"{now()} {status.upper()} {job['id']}", flush=True)
                if consecutive_errors >= 6:
                    stopping = True
                    blocked_reason = "Six consecutive unexpected process errors; stopped dispatch for investigation."
            del active[device]
        if not stopping:
            for device in devices:
                if device in active:
                    continue
                index = next((i for i, job in enumerate(pending)
                              if (root / "cache" / job["config"]["task"] / "ready.json").exists()), None)
                if index is None:
                    break
                job = pending.pop(index)
                folder = root / "runs" / job["id"]
                folder.mkdir(parents=True, exist_ok=True)
                command, environment = command_for(job, root, device)
                write_json(folder / "job.json", dict(job, source_id=plan["source_id"], command=command,
                           cache_manifest=read_json(root / "cache" / job["config"]["task"] / "ready.json")))
                attempts = read_json(folder / "attempts.json", [])
                attempts.append({"started_at": now(), "device": device, "command": command})
                write_json(folder / "attempts.json", attempts)
                if (folder / "failure.json").exists():
                    (folder / "failure.json").rename(folder / f"failure_attempt_{len(attempts) - 1}.json")
                handle = (folder / "run.log").open("a", buffering=1)
                handle.write(f"\n{now()} Attempt {len(attempts)} on device {device}\n")
                process = subprocess.Popen(command, cwd=CODE, env=environment, stdout=handle, stderr=subprocess.STDOUT)
                active[device] = {"process": process, "log": handle, "job": job, "started": time.time()}
                print(f"{now()} START device={device} {job['id']}", flush=True)
        if time.monotonic() - last_status >= 10 or not active:
            status = {"updated_at": now(), "started_at": started_at, "state": "stopping" if stopping else "running",
                      "total": len(plan["trials"]), "complete": len(completed), "failed": len(failures),
                      "failure_counts": dict(Counter(item["status"] for item in failures.values())),
                      "pending": len(pending), "active": {str(device): {"id": item["job"]["id"],
                          "pid": item["process"].pid, "elapsed_seconds": time.time() - item["started"]}
                          for device, item in active.items()},
                      "preparing": list(preparing), "preparation_failed": prepare_failed,
                      "blocked_reason": blocked_reason}
            write_json(root / "status.json", status)
            last_status = time.monotonic()
        if not active and not preparing:
            if stopping or not pending:
                break
            if all(job["config"]["task"] in prepare_failed for job in pending):
                blocked_reason = "Remaining datasets could not be prepared; see preparation logs."
                break
        time.sleep(3)
    status.update({"updated_at": now(), "complete": len(completed), "failed": len(failures),
                   "pending": len(pending), "active": {}, "blocked_reason": blocked_reason,
                   "state": "blocked" if blocked_reason else "paused" if pending else "finished",
                   "preparation_failed": prepare_failed})
    write_json(root / "status.json", status)
    subprocess.run([sys.executable, str(CODE / "analyze_campaign.py"), "--campaign", str(root)], check=True)
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
