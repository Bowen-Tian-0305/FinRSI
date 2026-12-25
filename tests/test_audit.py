import json
import unittest
from pathlib import Path

from finrsi.audit_gate import audit
from finrsi.benchmark import FIELDS, propose
from finrsi.rsi_contracts import Policy


class AuditTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples/lucky_hit.json"
        sample = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(sample["synthetic"])
        self.rows = sample["filings"]
        self.forecast = sample["forecast"]
        self.outcome = sample["outcome"]
        self.now = sample["now"]
        self.good = dict(FIELDS, citation=self.rows[0]["id"], value=self.rows[0]["value"])

    def review(self, **fields):
        return audit(self.rows, dict(self.forecast, **fields), self.outcome, self.now)

    def test_quadrants(self):
        for valid, hit, quadrant in [(True, True, "verified_hit"), (True, False, "verified_miss"),
                                     (False, True, "lucky_hit"), (False, False, "unverified_miss")]:
            row = self.review(direction="down" if hit else "up",
                              claim=self.good if valid else self.forecast["claim"])
            self.assertEqual(row["quadrant"], quadrant)
            self.assertEqual(row["gate_status"], "pass" if valid else "deterministic_reject")
            self.assertIs(row["allow_positive_memory"], hit and valid)

    def test_lucky_correction_only(self):
        row = self.review()
        self.assertEqual(row["evidence_errors"], ["wrong_symbol"])
        self.assertEqual(row["recommended_action"], "correct_evidence")
        self.assertEqual(propose([row], Policy(), "joint"), ("same_issuer", None))

    def test_hold_isolation(self):
        for flag in ("guarantee_owner", "event_stage", "causality"):
            row = self.review(claim=self.good, semantic_flags=[flag])
            self.assertEqual(row["gate_status"], "semantic_hold")
            self.assertFalse(row["allow_positive_memory"])
            self.assertEqual(row["recommended_action"], "manual_review")
            for mode in ("joint", "evidence"):
                self.assertEqual(propose([row], Policy(), mode), (None, None))

    def test_reject_precedes_hold(self):
        row = self.review(semantic_flags=["event_stage"])
        self.assertEqual(row["gate_status"], "deterministic_reject")
        self.assertFalse(row["allow_positive_memory"])
        self.assertEqual(propose([row], Policy(), "joint"), (None, None))

    def test_fact_checks(self):
        for change, expected in [(dict(citation="missing"), "unknown_citation"),
                                 (dict(citation=self.rows[1]["id"]), "not_yet_available"),
                                 (dict(metric="revenue"), "wrong_metric"),
                                 (dict(basis="annualized"), "wrong_basis"),
                                 (dict(period_end="2024-09-30"), "wrong_period"),
                                 (dict(value=5.001), "wrong_value")]:
            with self.subTest(change=change):
                row = self.review(claim=dict(self.good, **change))
                self.assertEqual(row["evidence_errors"], [expected])
                self.assertFalse(row["allow_positive_memory"])
        self.assertTrue(self.review(claim=dict(self.good, value=5+1e-9))["evidence_ok"])

    def test_current_vintage_per_period_and_basis(self):
        later = dict(self.rows[0], id="new", value=-2, published_at=self.forecast["as_of"])
        self.rows.extend([dict(later, basis="annualized", id="annual"),
                          dict(later, id="different", period_end="2025-01-31")])
        self.assertTrue(self.review(claim=self.good)["evidence_ok"])
        self.rows.append(later)
        self.assertEqual(self.review(claim=self.good)["evidence_errors"], ["superseded"])

    def test_invalid_inputs(self):
        for change in (dict(direction="unknown"), dict(semantic_flags="hold"),
                       dict(claim=dict(self.good, value=float("nan")))):
            with self.assertRaises(ValueError):
                self.review(**change)

    def test_notes_are_calibration_only(self):
        notes = ["Macro volatility"]
        result = self.review(claim=self.good, uncertainty_notes=notes, semantic_conflicts=[])
        self.assertEqual(result["uncertainty_notes"], notes)
        self.assertTrue(result["allow_positive_memory"])
        self.assertEqual(self.review(claim=self.good, uncertainty_notes=notes,
                                     semantic_flags=["old"])["gate_status"], "semantic_hold")

    def test_all_conflicts_unknowns_and_priority(self):
        from finrsi.audit_gate import CONFLICT_CODES
        self.assertEqual(CONFLICT_CODES, ("ambiguous_issuer", "conflicting_basis",
                                          "unverified_event_stage", "unlinked_claim"))
        for code in (*CONFLICT_CODES, "new_code"):
            conflict = dict(code=code, citation=self.good["citation"], reason="Unresolved")
            row = self.review(claim=self.good, semantic_conflicts=[conflict])
            self.assertEqual(row["gate_status"], "semantic_hold")
            self.assertFalse(row["allow_positive_memory"])
            self.assertEqual("unknown_conflict_code" in row["semantic_flags"], code == "new_code")
            self.assertEqual(row["recommended_action"], "manual_review")
            bad = self.review(claim=dict(self.good, value=76), semantic_conflicts=[conflict])
            self.assertEqual(bad["gate_status"], "deterministic_reject")
            self.assertEqual(bad["recommended_action"], "correct_evidence")

    def test_invalid_bindings(self):
        conflict = dict(code="unlinked_claim", citation="missing", reason="missing link")
        row = self.review(claim=self.good, semantic_conflicts=[conflict])
        self.assertIn("unbound_conflict_citation", row["semantic_flags"])
        self.assertFalse(row["evidence_ok"])
        for invalid in (None, {}, [dict(conflict, reason=" ")], [dict(conflict, citation="")],
                        [dict(conflict, extra=True)], [{"code": "ambiguous_issuer"}]):
            with self.assertRaises(ValueError):
                self.review(claim=self.good, semantic_conflicts=invalid)

    def test_external_conflicts_use_only_visible_target_groups(self):
        from finrsi.audit_gate import detect_context_conflicts
        task = dict(self.forecast, claim=self.good, context_conflicts=[],
                    uncertainty_notes=["unverified_event_stage"], semantic_flags=["hedge"])
        other = dict(self.rows[0], id="other", basis="annual", published_at=task["as_of"])
        clean = self.rows + [dict(other, id="peer", symbol="B"),
                             dict(other, id="diff", period_end="2024-09-30"),
                             dict(other, id="future", observed_at=self.rows[1]["observed_at"])]
        self.assertEqual(detect_context_conflicts(clean, task), [])
        self.assertTrue(audit(clean, task, self.outcome, self.now)["evidence_ok"])
        rows = clean + [other]
        self.assertEqual(detect_context_conflicts(rows, task, 1), [])
        self.assertEqual(detect_context_conflicts(rows, task)[0]["code"], "conflicting_basis")
        self.assertEqual(audit(rows, task, self.outcome, self.now)["gate_status"], "semantic_hold")

    def test_external_hold_and_deterministic_priority(self):
        conflict = dict(code="ambiguous_issuer", reason="Multiple issuers")
        row = self.review(claim=self.good, context_conflicts=[conflict])
        self.assertEqual(row["context_conflicts"], [conflict])
        self.assertFalse(row["allow_positive_memory"])
        self.assertEqual(self.review(context_conflicts=["ambiguous_issuer"])["gate_status"],
                         "deterministic_reject")
        with self.assertRaises(ValueError):
            self.review(claim=self.good, context_conflicts=[{}])
