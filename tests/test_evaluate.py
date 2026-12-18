import unittest

import torch

from evaluate import aggregate, metrics


class EvaluationTests(unittest.TestCase):
    def test_per_clip_probabilities(self):
        views = []
        for i in range(12):
            for name, label in (("a/1.mp4", 0), ("b/1.mp4", 1)):
                p = 0.9 if i < 9 else 0.1
                views.append((name, i, label, torch.tensor([p, 1 - p])))
        rows = list(aggregate(views))
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0][3], 0.7, places=6)
        self.assertEqual(metrics(rows)["accuracy"], 50)
        self.assertAlmostEqual(metrics(rows)["F1-V"], 200 / 3)
        self.assertAlmostEqual(metrics(rows)["macro-F1"], 100 / 3)
        self.assertEqual(metrics(rows)["F1-NV"], 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(aggregate(views + views[:1]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(aggregate(views[1:]))


if __name__ == "__main__":
    unittest.main()
