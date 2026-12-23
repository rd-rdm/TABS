"""Compare observed runtime identity against the selected environment plan."""

from __future__ import annotations

from typing import Any


def environment_checks(
    observation: dict[str, Any], plan: dict[str, Any]
) -> dict[str, bool]:
    """Require exact versions and every visible SoC, including image identity."""
    expected = plan["formal_runtime"]
    hardware = plan["hardware_target"]
    count = hardware["logical_devices_per_node"]
    expected_id = plan["container_image"]["id"]
    return {
        "python_match": observation.get("python") == plan["python"],
        "machine_match": observation.get("machine") == plan["architecture"],
        "torch_match": observation.get("torch") == expected["torch"],
        "torch_npu_match": observation.get("torch_npu") == expected["torch_npu"],
        "cann_match": observation.get("cann_version") == expected["cann"],
        "driver_match": observation.get("driver_version") == hardware["driver_version"],
        "device_count_match": observation.get("device", {}).get("device_count") == count,
        "device_names_match": observation.get("device_names") == [hardware["soc_name"]] * count,
        "image_id_match": bool(expected_id)
        and observation.get("container_image_id") == expected_id,
    }
