import json
import unittest

from finrsi import metrics as m


class MetricsTests(unittest.TestCase):
    def test_directions_and_ic(self):
        self.assertEqual(m.direction_accuracy(["flat", "down", "up"], [1e-12, -1, -2]), 2/3)
        self.assertAlmostEqual(m.pearson_ic([1, 2, 3], [5, 4, 3]), -1)
        self.assertAlmostEqual(m.pearson_ic([1, 2, 3], [1, 3, 2]), .5)
        self.assertIsNone(m.direction_accuracy([], []))
        with self.assertRaises(ValueError):
            m.direction_accuracy(["up"], [])

    def test_ties_and_degeneracies(self):
        self.assertEqual(m.average_ranks([6, 2, 2, -1, 6]), [4.5, 2.5, 2.5, 1, 4.5])
        self.assertAlmostEqual(m.spearman_rank_ic([1, 1, 2, 3], [4, 3, 3, 1]), -5/6)
        for fn in (m.pearson_ic, m.spearman_rank_ic):
            for x in ([], [1], [1, 2], [3, 3, 3]):
                self.assertIsNone(fn(x, range(len(x))))
                self.assertIsNone(fn(range(len(x)), x))
            with self.assertRaises(ValueError):
                fn([1, 2], [1])
            with self.assertRaises(ValueError):
                fn([1, float("nan"), 3], [2, 3, 4])

    def test_calibration_and_boundaries(self):
        p, y = [0, .25, .5, 1], [0, 1, 0, 1]
        self.assertEqual(m.brier_score(p, y), .8125 / 4)
        self.assertEqual(m.ece(p, y, bins=2), 1.25 / 4)
        self.assertEqual(m.ece(p, y, bins=1), .25 / 4)
        self.assertAlmostEqual(m.ece([.289, .29], [0, 1], bins=100), (.289 + .71) / 2)
        for fn in (m.ece, m.brier_score):
            self.assertIsNone(fn([], []))
            for a, b in [([1.1], [1]), ([1], [2]), ([.1], []), ([False], [0])]:
                with self.assertRaises(ValueError):
                    fn(a, b)
        with self.assertRaises(ValueError):
            m.ece(p, y, bins=0)

    def test_bootstrap_wrap_truncation_and_percentiles(self):
        draws = []
        def first(row):
            draws.append(row)
            return row[0]
        result = m.circular_block_bootstrap(range(5), 3, statistic=first, samples=3, seed=1)
        self.assertEqual(draws, [[1, 2, 3, 4, 0], [0, 1, 2, 2, 3], [0, 1, 2, 3, 4]])
        self.assertEqual(result, (0, .95))
        self.assertEqual(m.circular_block_bootstrap(range(5), 2),
                         m.circular_block_bootstrap(range(5), 2))
        self.assertIsNone(m.circular_block_bootstrap([1], 1, statistic=lambda _: None))
        for b in (0, 6):
            with self.assertRaises(ValueError):
                m.circular_block_bootstrap(range(5), b)

    def test_regimes_and_attribution(self):
        def row(bench, error, hit=True):
            status = "semantic_hold" if error == "hold" else "deterministic_reject" if error else "pass"
            return dict(benchmark_return=bench, gate_status=status, evidence_ok=not error,
                        direction_hit=hit, evidence_errors=[error] if error and error != "hold" else [],
                        rank_score=bench, realized_return=bench, prob_up=.5)
        rows = [row(.02, "x"), row(.03, "x", False), row(.06, None),
                row(-.02, "hold"), row(.01, "y"), dict(benchmark_return=0, parse_ok=False)]
        report = m.regime_metrics(rows)
        self.assertAlmostEqual(report["bull"]["rank_ic"], 1)
        self.assertEqual(report["bull"]["direction_accuracy"], 2/3)
        self.assertEqual(report["bull"]["evidence_compliance_rate"], 1/3)
        self.assertEqual(report["bull"]["lucky_hit_rate"], 1/3)
        self.assertEqual(report["bear"]["semantic_hold_rate"], 1)
        self.assertEqual(report["sideways"]["coverage"], .5)
        self.assertEqual(report["sideways"]["direction_accuracy"], .5)
        self.assertEqual(m.process_metrics(rows)["error_recurrence_rate"], 1/3)
        self.assertIsNone(m.regime_metrics([], .1)["bull"]["rank_ic"])
        json.dumps(report, allow_nan=False)
