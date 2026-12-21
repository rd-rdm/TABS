"""Fail-closed gates separating smoke tests from formal benchmark runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .config import OptimizerConfig, ProtocolConfig


class GateFailure(RuntimeError):
    """Raised when a formal run is requested before all evidence is frozen."""


@dataclass(frozen=True)
class FormalGateReport:
    ready: bool
    blockers: tuple[str, ...]

    def require_ready(self) -> None:
        if not self.ready:
            raise GateFailure("formal run blocked: " + "; ".join(self.blockers))


def check_formal_readiness(
    protocol: ProtocolConfig,
    optimizer_configs: Iterable[OptimizerConfig],
    *,
    data_manifest_verified: bool,
    environment_manifest_verified: bool,
    model_signature_verified: bool,
    hardware_verified: bool,
) -> FormalGateReport:
    blockers: list[str] = []
    if protocol.mode != "formal":
        blockers.append("protocol mode is not formal")
    if protocol.status != "frozen":
        blockers.append(f"protocol status is {protocol.status!r}, not 'frozen'")

    by_name = {item.name: item for item in optimizer_configs}
    missing = [name for name in protocol.optimizer_order if name not in by_name]
    if missing:
        blockers.append(f"missing optimizer configs: {missing}")
    if protocol.require_unique_frozen_optimizer_config:
        not_frozen = [
            name
            for name in protocol.optimizer_order
            if name in by_name and not by_name[name].is_frozen
        ]
        if not_frozen:
            blockers.append(f"optimizer configs are not frozen: {not_frozen}")

    evidence = (
        (protocol.require_data_manifest_match, data_manifest_verified, "data manifest"),
        (
            protocol.require_environment_manifest_match,
            environment_manifest_verified,
            "environment manifest",
        ),
        (
            protocol.require_model_signature_match,
            model_signature_verified,
            "model signature",
        ),
        (protocol.require_hardware_gate, hardware_verified, "hardware evidence"),
    )
    blockers.extend(label + " is not verified" for required, ok, label in evidence if required and not ok)
    return FormalGateReport(ready=not blockers, blockers=tuple(blockers))

