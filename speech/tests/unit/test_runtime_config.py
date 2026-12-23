from pathlib import Path

import pytest
import yaml

from conformer_benchmark.config import ConfigError
from conformer_benchmark.runtime.config import load_runtime_config


ROOT = Path(__file__).resolve().parents[2]


def test_runtime_config_is_explicit_and_preflight_only() -> None:
    config = load_runtime_config(ROOT / "configs" / "runtime.yaml")
    assert config.device_kind == "npu"
    assert config.distributed_backend == "hccl"
    assert config.precision == "fp32"
    assert config.decoder_device == "cpu"
    assert not config.is_frozen


def test_runtime_config_rejects_unaudited_compile_mode(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "configs" / "runtime.yaml").read_text(encoding="utf-8"))
    raw["compile_mode"] = "compile"
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="eager"):
        load_runtime_config(path)
