import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from finrsi.benchmark import GROUPS, evaluate, fixture, metrics, run, settled
from finrsi.cli import encode
from finrsi.rsi_contracts import Policy, VersionStore, improves

ROOT = Path(__file__).resolve().parents[1]


def cli(*args, seed="13"):
    env = dict(os.environ, PYTHONPATH="src", PYTHONHASHSEED=seed)
    return subprocess.check_output([sys.executable, "-B", "-m", "finrsi.cli", *args],
                                   cwd=ROOT, env=env)


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = run(trace=True)["groups"]

    def test_paired_inputs(self):
        self.assertEqual(len(self.groups), 4)
        visible = []
        for group in self.groups.values():
            rows = list(group["holdout_rows"])
            for r in group["rounds"]:
                rows.extend(r["learning"] + r["original_rows"] + r["candidate_rows"])
            visible.append([(r["id"], r["as_of"], r["visible_ids"]) for r in rows])
            for row in rows:
                self.assertIn(row["claim"]["citation"], row["visible_ids"])
                self.assertNotIn("decoy", str(row["visible_ids"]))
        self.assertTrue(all(x == visible[0] for x in visible))

    def test_poisoning_and_ablation(self):
        static, naive, gated, blind = (self.groups[k] for k in GROUPS)
        self.assertEqual(static["accepted"], 0)
        bad = naive["rounds"][0]
        self.assertEqual(bad["learning"][0]["quadrant"], "lucky_hit")
        self.assertEqual(bad["active"]["memories"], ("B",))
        self.assertLess(naive["holdout"]["evidence"], static["holdout"]["evidence"])
        self.assertLess(naive["holdout"]["hits"], static["holdout"]["hits"])
        self.assertEqual(gated["frozen"]["memories"], ())
        self.assertEqual(gated["frozen"]["skills"], ("same_issuer", "margin_2pp"))
        self.assertEqual(blind["frozen"]["skills"], ("same_issuer", "latest_version"))
        self.assertEqual(blind["rounds"][1]["decision"], "skip")
        self.assertGreater(blind["holdout"]["evidence"], gated["holdout"]["evidence"])
        self.assertGreater(gated["holdout"]["hits"], blind["holdout"]["hits"])

    def test_recompute_rollback(self):
        group = self.groups["Audit-Gated RSI"]
        self.assertEqual([r["decision"] for r in group["rounds"]], ["accept", "accept", "rollback"])
        last = group["rounds"][-1]
        self.assertEqual(last["reason"], "hits_regressed")
        self.assertEqual(last["diff"]["skills_added"], ["latest_version"])
        self.assertEqual(last["active"], last["parent"])
        self.assertEqual(group["frozen"], last["parent"])
        validation, held = fixture()[-2:]
        for state, score in (("parent", "before"), ("candidate", "after")):
            policy = Policy(**last[state])
            self.assertEqual(metrics(evaluate(validation, policy, settled(validation))), last[score])
        self.assertNotEqual(last["before"], last["after"])
        self.assertEqual(evaluate(held, Policy(**last["parent"]), settled(held)), group["holdout_rows"])
        self.assertNotEqual(evaluate(held, Policy(**last["candidate"]), settled(held)), group["holdout_rows"])

    def test_no_tradeoff(self):
        base = dict(n=4, evidence=3, hits=2, lucky=0)
        for change in (dict(n=5), dict(evidence=2, hits=3), dict(hits=3, lucky=1), {}):
            self.assertFalse(improves(base, dict(base, **change)))

    def test_all_rejected(self):
        store = VersionStore()
        for i in range(3):
            record = store.review(str(i), None, lambda policy: dict(
                n=2, evidence=2-len(policy.skills), hits=1, lucky=0), "joint", "a", "b")
            self.assertEqual(record.decision, "rollback")
            self.assertEqual(store.active, Policy())

    def test_snapshots(self):
        with TemporaryDirectory(dir=ROOT / "tests") as temp:
            cli("demo", "--snapshots", temp)
            root = Path(temp) / "joint"
            rejected, = json.loads((root / "rejected.json").read_text())
            self.assertEqual(rejected["decision"], "rollback")
            folder = root / "round-03"
            self.assertEqual(json.loads((folder / "trajectory.json").read_text()), rejected)
            self.assertIn("latest_version", (folder / "candidate.md").read_text())
            self.assertNotIn("latest_version", (folder / "active.md").read_text())

    def test_hashseed_and_web_exact(self):
        raw = cli("demo", "--trace")
        self.assertEqual(raw, cli("demo", "--trace", seed="42"))
        self.assertEqual(raw, (encode(run(trace=True)) + "\n").encode())
        expected = b"window.FINRSI = " + raw.rstrip() + b";\n"
        with TemporaryDirectory(dir=ROOT / "tests") as temp:
            path = Path(temp) / "demo_data.js"
            cli("export-web", "--output", str(path))
            self.assertEqual(path.read_bytes(), expected)
        self.assertEqual((ROOT / "docs/demo_data.js").read_bytes(), expected)

    def test_strict_json(self):
        with self.assertRaises(ValueError):
            encode({"metric": float("nan")})
        self.assertEqual(json.loads(cli("attack-suite"))["blocked"], 6)

    def test_positive_memory_requires_proof_and_validation(self):
        store = VersionStore()
        records = self.groups["Audit-Gated RSI"]["rounds"][0]["learning"]
        for proof in [None, *records]:
            with self.assertRaisesRegex(ValueError, "verified hit"):
                store.review("reuse_source", "B", None, "joint", "a", "b", source_audit=proof)
        verified = self.groups["Audit-Gated RSI"]["rounds"][0]["candidate_rows"][0]
        score = lambda policy: dict(n=2, evidence=2, hits=1, lucky=0)
        decision = store.review("reuse_source", "A", score, "joint", "a", "b",
                                source_audit=verified)
        self.assertEqual(decision.decision, "rollback")
        self.assertEqual(store.active.memories, ())

    def test_feedback_channels(self):
        from finrsi.benchmark import learning_view
        rows = self.groups["Static"]["rounds"][0]["learning"]
        self.assertEqual(learning_view(rows, "static"), [])
        for r in learning_view(rows, "evidence"):
            self.assertEqual(set(r), {"semantic_flags", "evidence_errors"})
        for r in learning_view(rows, "market"):
            self.assertEqual(set(r), {"direction_hit", "predicted", "claim", "cited_symbol"})
