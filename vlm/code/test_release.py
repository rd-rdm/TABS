"""CPU-only checks for the release launcher and immutable runtime preparation."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import prepare_runtime
from verify_results import validate_steps


class RuntimeTests(unittest.TestCase):
    def test_validation_accepts_only_the_known_final_repeat(self):
        points = [{"step": step} for step in range(1000, 100001, 1000)]
        validate_steps(points)
        validate_steps(points + [{"step": 100000}])
        with self.assertRaises(ValueError):
            validate_steps(points[:20] + [points[19]] + points[20:])
        with self.assertRaises(ValueError):
            validate_steps(points[:-1])

    def test_relocation_retains_optimizer_code_and_baseline_guards(self):
        release = Path(__file__).resolve().parents[1]
        reference = json.loads((release / "results/protocol.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / "suite"
            (suite / "initial_checkpoint").mkdir(parents=True)
            (suite / "initial_checkpoint/latest_checkpointed_iteration.txt").write_text("20000\n")
            # No data/weight payloads are needed to test path relocation itself.
            protocol = dict(reference, checkpoint={})
            (suite / "protocol.json").write_text(json.dumps(protocol))
            (suite / "READY.json").write_text(json.dumps({"ok": True, "sha256": {}}))
            original_loads = json.loads

            def fixture_loads(text, *args, **kwargs):
                record = original_loads(text, *args, **kwargs)
                if isinstance(record, dict) and record.get("suite") == reference["suite"]:
                    record["checkpoint"] = {}
                return record

            args = argparse.Namespace(
                output=root / "runtime", suite=suite, root=root / "runs",
                assets=root / "assets", mindspeed_mm=root / "MindSpeed-MM",
                mindspeed=root / "MindSpeed", megatron=root / "Megatron-LM",
                cann_env=root / "cann/set_env.sh", python="python3",
            )
            with mock.patch.object(prepare_runtime.json, "loads", side_effect=fixture_loads):
                prepare_runtime.prepare(args)
            for name in ("muon_optimizer.py", "lamb_optimizer.py", "benchmark_optimizers.py"):
                self.assertEqual((args.output / name).read_bytes(),
                                 (release / "code/frozen" / name).read_bytes())
            launch = (args.output / "launch_vlm_fsdp3_stage.sh").read_text()
            self.assertIn('REPO="' + str(args.mindspeed_mm) + '"', launch)
            self.assertIn("set MASTER_ADDR to this node address", launch)
            self.assertNotIn("for mount_path in /mnt/liuyx_data /storage", launch)
            runtime = (args.output / "formal_comparison_runtime.py").read_text()
            self.assertIn("initial losses differ from the suite reference", runtime)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                prepare_runtime.prepare(args)


if __name__ == "__main__":
    unittest.main()
