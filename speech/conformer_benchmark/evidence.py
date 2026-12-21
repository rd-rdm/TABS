"""Formal evidence gates beyond static configuration parsing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .config import OptimizerConfig, ProtocolConfig
from .gates import FormalGateReport, check_formal_readiness
from .reproducibility import read_verified_evidence, sha256_file
from .runtime.config import RuntimeConfig
from .runtime.environment import environment_checks


def formal_evidence_report(
    *,
    protocol: ProtocolConfig,
    optimizer_configs: Iterable[OptimizerConfig],
    runtime: RuntimeConfig,
    data_manifest_verified: bool,
    environment_manifest: str | Path | None,
    model_signature_manifest: str | Path | None,
    hardware_manifest: str | Path | None,
    workload_path: str | Path,
    runtime_path: str | Path,
    environment_plan_path: str | Path,
) -> FormalGateReport:
    def verified(path: str | Path | None, kind: str) -> bool:
        if path is None:
            return False
        try:
            read_verified_evidence(path, kind=kind)
        except ValueError:
            return False
        return True

    def environment_verified() -> bool:
        if environment_manifest is None:
            return False
        try:
            payload = read_verified_evidence(
                environment_manifest, kind="environment_manifest"
            )["payload"]
            bindings = payload["bindings"]
            for key, path in (
                ("workload_sha256", workload_path),
                ("runtime_sha256", runtime_path),
                ("environment_plan_sha256", environment_plan_path),
            ):
                if bindings[key] != sha256_file(path):
                    return False
            plan = json.loads(Path(environment_plan_path).read_text(encoding="utf-8"))
            identity = environment_checks(payload, plan)
            checks = payload["checks"]
            required_checks = (
                "rfft_finite", "conformer_forward_finite", "versions_match", *identity
            )
            return (
                all(passed is True for passed in identity.values())
                and all(checks[name] is True for name in required_checks)
                and payload["device"]["kind"] == runtime.device_kind
                and payload["device"]["precision"] == runtime.precision
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def model_verified() -> bool:
        if model_signature_manifest is None:
            return False
        try:
            payload = read_verified_evidence(
                model_signature_manifest, kind="model_signature"
            )["payload"]
            return (
                payload["workload_sha256"] == sha256_file(workload_path)
                and isinstance(payload["signature_sha256"], str)
                and len(payload["signature_sha256"]) == 64
                and payload["signature_sha256"] == payload["signature"]["sha256"]
            )
        except (OSError, ValueError, KeyError, TypeError):
            return False

    base = check_formal_readiness(
        protocol,
        optimizer_configs,
        data_manifest_verified=data_manifest_verified,
        environment_manifest_verified=environment_verified(),
        model_signature_verified=model_verified(),
        hardware_verified=verified(hardware_manifest, "hardware_manifest"),
    )
    blockers = list(base.blockers)
    if not runtime.is_frozen:
        blockers.append(f"runtime config status is {runtime.status!r}, not 'frozen'")
    return FormalGateReport(not blockers, tuple(blockers))
