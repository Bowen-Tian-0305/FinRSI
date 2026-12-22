"""Small filesystem-exportable contracts. A rejected candidate never becomes the parent."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Tuple


class MemoryStore(Protocol):
    def recall(self) -> Tuple[str, ...]: ...


class SkillRegistry(Protocol):
    def enabled(self, skill: str) -> bool: ...


@dataclass(frozen=True)
class Policy:
    version: int = 0
    skills: Tuple[str, ...] = ()
    memories: Tuple[str, ...] = ()

    def recall(self):
        return self.memories

    def enabled(self, skill):
        return skill in self.skills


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


class Evaluator(Protocol):
    def __call__(self, policy: Policy) -> dict: ...


def improves(before, after):
    return (before["n"] == after["n"] > 0
            and after["evidence"] >= before["evidence"]
            and after["hits"] >= before["hits"]
            and after["lucky"] <= before["lucky"]
            and (after["evidence"] > before["evidence"] or after["hits"] > before["hits"]))


def verdict(before, after, mode):
    if before["n"] != after["n"] or not before["n"]:
        raise ValueError("unpaired validation")
    if mode == "market":
        return "improved" if after["hits"] > before["hits"] else "no_hit_gain"
    if mode == "evidence":
        return "improved" if after["evidence"] > before["evidence"] else "no_evidence_gain"
    if mode != "joint":
        raise ValueError("unknown evaluation mode")
    if improves(before, after):
        return "improved"
    for field in ("evidence", "hits"):
        if after[field] < before[field]:
            return field + "_regressed"
    return "lucky_increased" if after["lucky"] > before["lucky"] else "no_strict_gain"


class VersionStore:
    def __init__(self):
        self.active = Policy()
        self.history = []

    def review(self, skill, memory, evaluate: Evaluator, mode, learned_at, checked_at,
               *, source_audit=None):
        parent = self.active
        index = len(self.history) + 1
        if memory and not skill:
            raise ValueError("unbound memory")
        if memory and mode != "market":
            proof = source_audit or {}
            if not (mode == "joint" and proof.get("gate_status") == "pass"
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
        before = evaluate(parent)
        after = evaluate(candidate) if skill else before
        reason = verdict(before, after, mode) if skill else "no_proposal"
        if reason == "improved":
            decision = "accept"
            self.active = candidate
        else:
            decision = "rollback" if skill else "skip"
            self.active = parent
        diff = {"skills_added": [skill] if skill else [], "memory_added": [memory] if memory else []}
        record = TrajectoryRecord(index, learned_at, checked_at, parent, candidate, self.active,
                                  diff, before, after, decision, reason)
        self.history.append(record)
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
        rejected = [asdict(r) for r in self.history if r.decision == "rollback"]
        (root / "rejected.json").write_text(json.dumps(rejected, indent=2, allow_nan=False)
                                             + "\n", encoding="utf-8")
