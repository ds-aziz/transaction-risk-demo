import math
import unittest

from transaction_risk_demo.model import make_transactions, metrics, predict, run_demo, sigmoid, train


class ModelTests(unittest.TestCase):
    def test_determinism(self):
        self.assertEqual(make_transactions(100, 42), make_transactions(100, 42))
        self.assertNotEqual(make_transactions(100, 42), make_transactions(100, 43))

    def test_probability_bounds(self):
        self.assertEqual(sigmoid(1000), 1)
        self.assertEqual(sigmoid(-1000), 0)
        rows = make_transactions(100, 42)
        weights = train(rows)
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertTrue(all(0 <= predict(weights, row) <= 1 for row in rows))

    def test_perfect_metrics(self):
        result = metrics([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])
        self.assertEqual(result["average_precision"], 1)
        self.assertEqual(result["precision"], 1)
        self.assertEqual(result["recall"], 1)

    def test_tied_scores_and_undefined(self):
        self.assertAlmostEqual(metrics([1, 0], [0.5, 0.5])["average_precision"], 0.5)
        self.assertIsNone(metrics([0, 0], [0.2, 0.3])["average_precision"])
        self.assertIsNone(metrics([0, 1], [0.2, 0.3])["precision"])
        self.assertIsNone(metrics([0, 0], [0.9, 0.8])["recall"])

    def test_invalid_inputs(self):
        for args in (([], []), ([1], []), ([2], [0.5]), ([0], [math.nan])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                metrics(*args)

    def test_demo_reproducible(self):
        first = run_demo(100, 42)
        self.assertEqual(first, run_demo(100, 42))
        self.assertEqual(first["data"], "synthetic")
        self.assertEqual(first["train_samples"], 80)
        self.assertEqual(first["test_samples"], 20)
        m = first["metrics"]
        self.assertEqual(sum(m[k] for k in ["true_positive", "false_positive", "true_negative", "false_negative"]), 20)


if __name__ == "__main__":
    unittest.main()
