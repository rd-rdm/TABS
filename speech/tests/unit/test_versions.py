from pathlib import Path

from conformer_benchmark.runtime.versions import detect_cann_version


def test_cann_version_prefers_explicit_environment_value() -> None:
    assert detect_cann_version(
        env={"CANN_VERSION": "CANN 8.0.RC2"}, candidate_files=[]
    ) == "8.0.RC2"


def test_cann_version_can_be_read_from_toolkit_path() -> None:
    assert detect_cann_version(
        env={"ASCEND_TOOLKIT_HOME": "/usr/local/Ascend/cann-9.0.1"},
        candidate_files=[],
    ) == "9.0.1"


def test_cann_version_can_be_read_from_install_metadata(tmp_path: Path) -> None:
    metadata = tmp_path / "ascend_cann_install.info"
    metadata.write_text("package_name=CANN\nversion=8.0.RC2\n", encoding="utf-8")
    assert detect_cann_version(env={}, candidate_files=[metadata]) == "8.0.RC2"


def test_driver_only_metadata_is_not_implicitly_used() -> None:
    assert detect_cann_version(env={}, candidate_files=[]) == "unknown"
