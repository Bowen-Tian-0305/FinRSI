"""No external clock, labels or filesystem fixtures."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from finrsi import forward_ledger as ledger
from finrsi.cli import ledger_demo

NOW = "2026-04-13T18:01:00+08:00"
OPEN = "2026-04-14T09:30:00+08:00"
DUE = "2026-04-20T15:00:00+08:00"
FORECAST = dict(entry_id="e1", policy_node_id="v1", policy_sha256="a"*64,
                frozen_at="2026-04-10T10:00:00Z", as_of="2026-04-13T10:00:00Z",
                symbol_alias="A", horizon_sessions=5, direction="up", prob_up=.65,
                rank_score=.3, open_at=OPEN, due_at=DUE, now=NOW)


def canonical(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":")).encode()


class LedgerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "ledger.jsonl"

    def commit(self, **changes):
        return ledger.commit_prediction(self.path, **dict(FORECAST, **changes))

    def settle(self, **changes):
        args = dict(entry_id="e1", settled_at=DUE, now=DUE, realized_return=-.01)
        return ledger.settle_prediction(self.path, **dict(args, **changes))

    def test_append_and_independent_hash_replay(self):
        first = self.commit()
        second = self.commit(entry_id="e2", symbol_alias="B")
        before = self.path.read_bytes()
        outcome = self.settle()
        self.assertTrue(self.path.read_bytes().startswith(before))
        previous = "0" * 64
        for item in [first, second, outcome]:
            self.assertEqual(item["prev_hash"], previous)
            previous = item.pop("payload_sha256")
            self.assertEqual(previous, hashlib.sha256(canonical(item)).hexdigest())
        self.assertNotIn("realized_return", first)
        self.assertNotIn("direction", outcome)
        self.assertEqual(ledger.verify_ledger(self.path, now=DUE, expected_head=previous),
                         dict(verified=True, commitments=2, settlements=1, pending=1, head_hash=previous))
        with self.assertRaises(ValueError):
            ledger.verify_ledger(self.path, now=OPEN)

    def test_no_late_or_premature_commit(self):
        for delta in [dict(frozen_at=FORECAST["as_of"]), dict(frozen_at=NOW),
                      dict(committed_at="2026-04-13T17:59:59+08:00"),
                      dict(now=OPEN), dict(now=DUE, committed_at=NOW),
                      dict(now=NOW, committed_at=OPEN), dict(due_at=OPEN),
                      dict(as_of="2026-04-13T18:00:00"), dict(direction="long"),
                      dict(prob_up=True), dict(prob_up=1.01), dict(rank_score=float("inf")),
                      dict(policy_sha256="abcd"), dict(horizon_sessions=5.0)]:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                self.commit(**delta)
        self.assertEqual(self.path.read_bytes(), b"")

    def test_duplicate_identity_backdating_and_policy_rebinding(self):
        self.commit()
        original = self.path.read_bytes()
        for delta in [dict(entry_id="e1"), dict(symbol_alias="A", as_of="2026-04-13T18:00:00+08:00"),
                      dict(as_of="2026-04-13T17:59:59+08:00"),
                      dict(committed_at="2026-04-13T18:00:59+08:00"),
                      dict(policy_sha256="b"*64), dict(frozen_at="2026-04-10T09:00:00Z")]:
            with self.assertRaises(ValueError):
                self.commit(**dict(dict(entry_id="e2", symbol_alias="B"), **delta))
        self.assertEqual(original, self.path.read_bytes())

    def test_settlement_maturity_and_uniqueness(self):
        self.commit()
        original = self.path.read_bytes()
        for delta in [dict(entry_id="missing"), dict(now=OPEN), dict(settled_at=OPEN),
                      dict(settled_at=FORECAST["as_of"]), dict(realized_return=False),
                      dict(realized_return=-1.01), dict(realized_return=float("nan"))]:
            with self.assertRaises(ValueError):
                self.settle(**delta)
        self.assertEqual(original, self.path.read_bytes())
        self.settle()
        with self.assertRaises(ValueError):
            self.settle()

    def test_tamper_reorder_truncation_and_anchor(self):
        self.commit()
        anchor = self.settle()["payload_sha256"]
        original = self.path.read_bytes()
        first, last = original.splitlines(keepends=True)
        for bad in [original.replace(b'"up"', b'"down"'), original[:-1], last + first,
                    first + first, original.replace(b"-0.01", b"-0.02"), b"{}\n"]:
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                ledger.verify_ledger(self.path, now=DUE)
            with self.assertRaises(ValueError):
                self.settle()
            self.assertEqual(self.path.read_bytes(), bad)
        self.path.write_bytes(first)
        with self.assertRaisesRegex(ValueError, "head mismatch"):
            ledger.verify_ledger(self.path, now=DUE, expected_head=anchor)

    def test_replay_rejects_invalid_event_even_with_consistent_digest(self):
        self.commit()
        first = self.path.read_bytes()
        result = self.settle()
        for delta in [dict(settled_at=OPEN), dict(recorded_at=NOW), dict(entry_id="orphan")]:
            row = dict(result, **delta)
            del row["payload_sha256"]
            row["payload_sha256"] = hashlib.sha256(canonical(row)).hexdigest()
            self.path.write_bytes(first + canonical(row) + b"\n")
            with self.assertRaises(ValueError):
                ledger.verify_ledger(self.path, now=DUE)

    def test_demo(self):
        data = ledger_demo()
        self.assertTrue(data["tamper_detected"] and data["verified"] and data["original_preserved"])
        self.assertEqual(data["pending"], 0)
