"""Deterministic version discovery for Ascend user-space components."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Mapping, Sequence


_VERSION_RE = re.compile(r"(?i)(\d+\.\d+(?:\.\d+)?(?:\.RC\d+)?)")
_VERSION_KEYS = {"version", "package_version", "cann_version"}


def _version_from_text(value: str) -> str | None:
    match = _VERSION_RE.search(value.strip())
    return None if match is None else match.group(1)


def _version_from_file(path: Path) -> str | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().lower() in _VERSION_KEYS:
            version = _version_from_text(value)
            if version is not None:
                return version
    return None


def detect_cann_version(
    *,
    env: Mapping[str, str] | None = None,
    candidate_files: Sequence[str | Path] | None = None,
) -> str:
    """Return the CANN toolkit version without mistaking the driver for CANN."""

    values = os.environ if env is None else env
    for name in ("CANN_VERSION", "ASCEND_TOOLKIT_VERSION", "ASCEND_VERSION"):
        if value := values.get(name):
            if version := _version_from_text(value):
                return version

    toolkit_roots = [
        Path(value)
        for name in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH")
        if (value := values.get(name))
    ]
    for root in toolkit_roots:
        for candidate in (root, root.resolve(strict=False)):
            for part in reversed(candidate.parts):
                if version := _version_from_text(part):
                    return version

    paths = list(candidate_files or ())
    if candidate_files is None:
        for root in toolkit_roots:
            paths.extend((root / "version.cfg", root / "version.info"))
        paths.extend(
            (
                Path("/etc/Ascend/ascend_cann_install.info"),
                Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg"),
                Path(
                    "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/"
                    "ascend_toolkit_install.info"
                ),
                Path(
                    "/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/"
                    "ascend_toolkit_install.info"
                ),
            )
        )
    for path in paths:
        if version := _version_from_file(Path(path)):
            return version
    return "unknown"
