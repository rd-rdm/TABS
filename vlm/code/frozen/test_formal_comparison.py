import unittest

import torch

from formal_comparison_runtime import AuditedTrain, FixedCycle, batch_digest


class FixedValidationTest(unittest.TestCase):
    def test_exact_replay_and_mutation_isolation(self):
        records = []
        source = ({"x": torch.tensor([index])} for index in range(5))
        cycle = FixedCycle(source, 3, records.append)
        self.assertEqual(next(cycle)["x"].item(), 0)
        second = next(cycle)
        second["x"].fill_(99)
        self.assertEqual(next(cycle)["x"].item(), 2)
        self.assertEqual([next(cycle)["x"].item() for _ in range(3)], [0, 1, 2])
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0]), 3)

    def test_short_source_fails_instead_of_silently_repeating(self):
        cycle = FixedCycle(iter([{"x": 0}]), 2)
        next(cycle)
        with self.assertRaises(StopIteration):
            next(cycle)

    def test_order_fingerprint(self):
        def run(order):
            records = []
            iterator = AuditedTrain(({"x": torch.tensor([i])} for i in order),
                                    lambda count, sha: records.append((count, sha)))
            list(iterator)
            return iterator.digest.hexdigest(), records
        self.assertEqual(run([1, 2, 3]), run([1, 2, 3]))
        self.assertNotEqual(run([1, 2, 3])[0], run([2, 1, 3])[0])
        self.assertNotEqual(batch_digest({"x": torch.zeros(2)}), batch_digest({"x": torch.ones(2)}))


if __name__ == "__main__":
    unittest.main()
