import unittest
from datetime import timedelta

from finrsi.attacks import attack_suite
from finrsi.benchmark import fixture
from finrsi.pit_guard import (available_at, check_windows, feedback, instant,
                              news_snapshot, snapshot, visible_history)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.task, rows, self.outcome = fixture()[0][0]
        self.base = rows[0]
        self.cutoff = self.task["as_of"]

    def latest(self, rows):
        return snapshot(rows, "A", "profit_yoy", "quarter", self.cutoff)

    def test_attack_suite(self):
        results = attack_suite()
        self.assertEqual(set(results["checks"]), {
            "disclosure_lag", "delisted_name_leak", "post_hoc_revision",
            "future_news_leak", "immature_label_leak", "cross_window_overlap",
            "counterfactual_issuer_swap", "numeric_perturbation_check"})
        self.assertEqual((results["blocked"], results["total"]), (8, 8))

    def test_offsets_required(self):
        for bad in ("2025-01-01", "2025-01-01T18:00:00", "2025-01-01 00:00:00Z",
                    "2025-01-01T18:00:00+00:60", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                instant(bad)
        self.assertEqual(instant(self.cutoff), instant("2025-02-03T10:00:00Z"))

    def test_date_only_lag_and_observation(self):
        row = {"pub_date": "2025-02-03"}
        self.assertEqual(available_at(row), instant("2025-02-04T00:00:00+08:00"))
        seen = "2025-02-04T01:00:00+08:00"
        self.assertEqual(available_at(dict(row, observed_at=seen)), instant(seen))

    def test_no_trusted_clock(self):
        for row in ({}, {"published_at": self.cutoff}, {"observed_at": self.cutoff},
                    dict(self.base, pub_date="2025-01-30")):
            with self.assertRaises(ValueError):
                available_at(row)
        with self.assertRaises(ValueError):
            available_at(self.base, -1)

    def test_name_and_extras_stripped(self):
        row = dict(self.base, future=True, name="*ST示例退", raw={"status": "delisted"})
        self.assertEqual(self.latest([row]), self.latest([self.base]))
        self.assertNotIn("display_name", self.latest([row]))
        with self.assertRaises(ValueError):
            self.latest([dict(row, symbol="*STA")])

    def test_observed_and_published_buffer(self):
        for field in ("observed_at", "published_at"):
            row = dict(self.base, signal=1, **{field: self.cutoff})
            self.assertEqual(news_snapshot([row], self.cutoff), [])
            end = (instant(self.cutoff) + timedelta(seconds=300)).isoformat()
            self.assertEqual(news_snapshot([row], end)[0]["available_at"], end)
            self.assertEqual(visible_history([row], self.cutoff, 1), [])

    def test_revision_order_independent_of_receipt(self):
        old = dict(self.base, observed_at=self.cutoff)
        new = dict(self.base, id="new", published_at="2025-02-02T01:00:00Z", value=1)
        self.assertEqual(self.latest([new, old])["id"], "new")
        self.assertEqual(self.latest([old, new]), self.latest([new, old]))

    def test_conflict_and_duplicate(self):
        for other in (self.base, dict(self.base, id="new", value=20)):
            with self.assertRaises(ValueError):
                self.latest([other, self.base])
        copy = dict(self.base, id="alias")
        self.assertEqual(self.latest([copy, self.base]), self.latest([self.base, copy]))

    def test_validation_of_fact_values(self):
        for bad in (True, float("inf"), float("nan"), "4"):
            with self.assertRaises(ValueError):
                self.latest([dict(self.base, value=bad)])
        with self.assertRaises(ValueError):
            self.latest([dict(self.base, period_end="2025-02-01")])

    def test_label_never_read_early(self):
        metadata = {k: v for k, v in self.outcome.items() if k not in ("open_next", "close_h")}
        with self.assertRaisesRegex(ValueError, "immature"):
            feedback(self.task, metadata, self.cutoff)

    def test_label_identity(self):
        now = self.outcome["settled_at"]
        for change in (dict(symbol="B"), dict(horizon_sessions=20), dict(as_of=now),
                       dict(settled_at=self.cutoff), dict(open_next=0)):
            with self.assertRaises(ValueError):
                feedback(self.task, dict(self.outcome, **change), now)

    def test_horizon_and_rounding(self):
        outcome = dict(self.outcome, close_h=100.00000000001, horizon_sessions=20)
        task = dict(self.task, horizon_sessions=20)
        self.assertEqual(feedback(task, outcome, outcome["settled_at"]), 0)

    def test_max_settlement_not_last(self):
        late = dict(self.outcome, settled_at="2025-02-15T15:00:00+08:00")
        other = dict(as_of="2025-02-11T18:00:00+08:00", settled_at="2025-02-18T15:00:00+08:00")
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_windows([[late, self.outcome], [other]])
        check_windows([[self.outcome], [other]])
