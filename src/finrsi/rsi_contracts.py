"""Small filesystem-exportable contracts. A rejected candidate never becomes the parent."""
import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Protocol, Tuple

from .pit_guard import instant, number


class MemoryStore(Protocol):
    def recall(self) -> Tuple[str, ...]: ...


class SkillRegistry(Protocol):
    def enabled(self, skill: str) -> bool: ...


@dataclass(frozen=True)
class Policy:
    version: int = 0
    skills: Tuple[str, ...] = ()
    memories: Tuple[str, ...] = ()

    def __post_init__(self):
        for values in (self.skills, self.memories):
            if not isinstance(values, tuple) or any(not isinstance(v, str) or not v.strip() for v in values):
                raise ValueError("expected immutable policy strings")

    def recall(self):
        return self.memories

    def enabled(self, skill):
        return skill in self.skills


@dataclass(frozen=True)
class VersionNode:
    node_id: str
    parent_id: str | None
    policy_sha256: str
    policy: Policy
    decision: str
    reason: str

    @classmethod
    def create(cls, index, parent_id, policy, decision, reason):
        payload = json.dumps(asdict(policy), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return cls(f"v{index}", parent_id, hashlib.sha256(payload.encode()).hexdigest(),
                   policy, decision, reason)


@dataclass(frozen=True)
class TrajectoryRecord:
    round: int
    learned_at: str
    checked_at: str
    parent: Policy
    candidate: Policy
    active: Policy
    diff: dict
    before: dict
    after: dict
    decision: str
    reason: str
    node_id: str
    parent_id: str
    policy_sha256: str


class Evaluator(Protocol):
    def __call__(self, policy: Policy) -> dict: ...


def brier_gain(before, after, minimum):
    # Compare decimal representations so 0.24 -> 0.23 clears the 0.01 boundary.
    old, new, threshold = (Decimal(str(number(v))) for v in (before, after, minimum))
    if threshold < 0:
        raise ValueError("negative calibration threshold")
    return old - new >= threshold


def improves(before, after, *, min_brier_gain=0.01):
    calibrated = (before.get("brier") is not None and after.get("brier") is not None
                  and brier_gain(before["brier"], after["brier"], min_brier_gain))
    return (before["n"] == after["n"] > 0
            and after["evidence"] >= before["evidence"]
            and after["hits"] >= before["hits"]
            and after["lucky"] <= before["lucky"]
            and (after["evidence"] > before["evidence"] or after["hits"] > before["hits"]
                 or (calibrated and after["lucky"] == before["lucky"])))


def verdict(before, after, mode, *, min_brier_gain=0.01):
    if before["n"] != after["n"] or not before["n"]:
        raise ValueError("unpaired validation")
    if mode == "market":
        return "improved" if after["hits"] > before["hits"] else "no_hit_gain"
    if mode == "evidence":
        return "improved" if after["evidence"] > before["evidence"] else "no_evidence_gain"
    if mode != "joint":
        raise ValueError("unknown evaluation mode")
    if improves(before, after, min_brier_gain=min_brier_gain):
        return "improved"
    for field in ("evidence", "hits"):
        if after[field] < before[field]:
            return field + "_regressed"
    if after["lucky"] > before["lucky"]:
        return "lucky_increased"
    if (before.get("brier") is not None and after.get("brier") is not None
            and after["lucky"] == before["lucky"] and after["brier"] > before["brier"] + 1e-12):
        return "brier_regressed"
    return "no_strict_gain"


AVOIDANCE = {
    "not_yet_available": "Wait for point-in-time availability.",
    "unknown_citation": "Require an existing citation id.",
    "wrong_symbol": "Match the issuer to the forecast target.",
    "wrong_metric": "Check the metric identifier.",
    "wrong_basis": "Match the reporting basis.",
    "wrong_period": "Check the reporting period.",
    "wrong_value": "Recompute the cited value within absolute tolerance.",
    "superseded": "Check for a later visible revision of the same fact.",
}


class VersionStore:
    """One archive per ablation. Branching moves only the active pointer."""

    def __init__(self):
        root = VersionNode.create(0, None, Policy(), "accept", "baseline")
        self._nodes = {root.node_id: root}
        self._head = root
        self._history = []
        self._errors = set()
        self._mode = None

    @property
    def active(self):
        return self._head.policy

    @property
    def active_node(self):
        return self._head

    @property
    def nodes(self):
        return tuple(self._nodes.values())

    @property
    def history(self):
        return deepcopy(self._history)

    @property
    def validated_memories(self):
        # Market-only source reuse is deliberately unverified in the Naive arm.
        return self.active.memories if self._mode == "joint" else ()

    @property
    def forbidden_patterns(self):
        return [dict(trigger_error=e, avoidance_rule=AVOIDANCE[e]) for e in sorted(self._errors)]

    @property
    def rejected_proposals(self):
        return [asdict(r) for r in self._history if r.decision == "rollback"]

    def record_audit(self, review):
        if review.get("gate_status") == "deterministic_reject":
            self._errors.update(e for e in review["evidence_errors"] if e in AVOIDANCE)

    def branch_from(self, node_id):
        node = self._nodes.get(node_id)
        if node is None or node.decision != "accept":
            raise ValueError("branch needs an accepted node")
        self._head = node
        return self

    def version_tree(self):
        return dict(active_node_id=self._head.node_id, nodes=[asdict(n) for n in self.nodes])

    def review(self, skill, memory, evaluate: Evaluator, mode, learned_at, checked_at,
               *, source_audit=None):
        parent = self.active
        index = len(self._history) + 1
        if self._mode is not None and self._mode != mode:
            raise ValueError("cannot mix ablations")
        if mode == "static" and skill:
            raise ValueError("static policy cannot learn")
        if memory and not skill:
            raise ValueError("unbound memory")
        if memory and mode != "market":
            proof = source_audit or {}
            if not (mode == "joint" and proof.get("gate_status") == "pass"
                    and proof.get("evidence_ok") is True and not proof.get("evidence_errors")
                    and not proof.get("semantic_flags") and not proof.get("semantic_conflicts")
                    and not proof.get("context_conflicts")
                    and proof.get("direction_hit") is True
                    and proof.get("allow_positive_memory") is True
                    and proof.get("cited_symbol") == memory):
                raise ValueError("positive memory requires a matching verified hit")
        if skill and parent.enabled(skill):
            raise ValueError("duplicate proposal")
        candidate = parent
        if skill:
            memories = parent.memories + ((memory,) if memory else ())
            candidate = Policy(index, parent.skills + (skill,), memories)
        before = deepcopy(evaluate(parent))
        after = evaluate(candidate) if skill else before
        reason = verdict(before, after, mode) if skill else "no_proposal"
        if reason == "improved":
            if memory and mode == "joint" and not (
                instant(proof.get("settled_at")) <= instant(learned_at) < instant(checked_at)
            ):
                raise ValueError("invalid validation clock")
            decision = "accept"
        else:
            decision = "rollback" if skill else "skip"
        node = VersionNode.create(index, self._head.node_id, candidate, decision, reason)
        active = candidate if decision == "accept" else parent
        diff = {"skills_added": [skill] if skill else [], "memory_added": [memory] if memory else []}
        record = TrajectoryRecord(index, learned_at, checked_at, parent, candidate, active,
                                  diff, before, after, decision, reason,
                                  node.node_id, node.parent_id, node.policy_sha256)
        self._history.append(deepcopy(record))
        self._mode = mode
        self._nodes[node.node_id] = node
        if decision == "accept":
            self._head = node
        if source_audit and mode in ("joint", "evidence"):
            self.record_audit(source_audit)
        return record

    def export(self, directory):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        for record in self.history:
            folder = root / ("round-%02d" % record.round)
            folder.mkdir(exist_ok=True)
            payload = json.dumps(asdict(record), indent=2, sort_keys=True, allow_nan=False)
            (folder / "trajectory.json").write_text(payload + "\n", encoding="utf-8")
            for label, policy in (("active", record.active), ("candidate", record.candidate)):
                lines = [f"# {label} v{policy.version}", "## Skills", *policy.skills,
                         "## Memory", *policy.recall()]
                (folder / (label + ".md")).write_text("\n\n".join(lines) + "\n", encoding="utf-8")
        (root / "version_tree.json").write_text(json.dumps(self.version_tree(), indent=2) + "\n",
                                                  encoding="utf-8")
        rejected = self.rejected_proposals
        (root / "rejected.json").write_text(json.dumps(rejected, indent=2, allow_nan=False)
                                             + "\n", encoding="utf-8")


def export_penguin_bundle(directory):
    """Export the benchmark's frozen joint arm, without individual holdout labels."""
    from . import __version__
    from .benchmark import run

    result = run()
    group = "Audit-Gated RSI"
    joint = result["groups"][group]
    policy = joint["frozen"]
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    triggers = {
        "same_issuer": "Before citing a filing, restrict visible facts to the target symbol.",
        "margin_2pp": "For quarterly profit growth, predict up only above 2 percentage points.",
        "latest_version": "Use the most recent visible revision of a filing.",
    }
    lines = [
        "---", "name: finrsi-audit-gated",
        "description: Apply validated FinRSI rules when replaying synthetic financial forecasts.",
        f'version: "{__version__}"', f'policy_version: {policy["version"]}', "synthetic: true", "---",
        "", "# FinRSI audit-gated policy", "", "## Trigger conditions", "",
        "Apply at the decision cutoff, using only point-in-time visible facts.",
        "Reject invalid evidence and hold unresolved semantics regardless of direction hits.",
        *[f"- `{key}` — {triggers[key]}" for key in policy["skills"]],
        "", "## Validation evidence", "",
    ]
    for r in joint["rounds"]:
        if r["decision"] == "accept":
            before, after = r["before"], r["after"]
            lines.append(f'- Round {r["round"]} ({r["checked_at"]}), n={before["n"]}, '
                         f'evidence {before["evidence"]} → {after["evidence"]}, '
                         f'hits {before["hits"]} → {after["hits"]}, '
                         f'lucky hits {before["lucky"]} → {after["lucky"]}.')
    lines += ["", "Reproduce with `python3 -m finrsi.cli demo --trace`.",
              "Keep rejected_proposals.json for review only. Rollback does not establish a forbidden pattern.", ""]
    rejected = joint["rejected_proposals"]
    evaluation = dict(synthetic=True, version=__version__, benchmark=result["benchmark"],
                      group=group, **joint)
    # A snapshot with an empty list is meaningful: no positive memory was admitted.
    snapshot = dict(synthetic=True, group=group, policy_version=policy["version"],
                    memories=joint["validated_memories"])

    def encode(item):
        return json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"

    files = {"SKILL.md": "\n".join(lines), "memory.jsonl": encode(snapshot),
             "validated_memory.jsonl": encode(snapshot),
             "forbidden_patterns.jsonl": "".join(map(encode, joint["forbidden_patterns"])),
             "version_tree.json": encode(joint["version_tree"]),
             "rejected_proposals.json": encode(rejected), "rejected_history.json": encode(rejected),
             "awesomersi_eval.json": encode(evaluation)}
    for name, content in files.items():
        (root / name).write_text(content, encoding="utf-8")
    return dict(synthetic=True, version=__version__, policy_version=policy["version"],
                accepted=joint["accepted"], rejected=len(rejected), files=sorted(files))
