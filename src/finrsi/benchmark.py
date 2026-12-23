"""Designed branch coverage, not an estimate of economic performance."""
import json
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from .audit_gate import audit
from .pit_guard import CN, check_windows, instant, visible_history
from .rsi_contracts import VersionStore

GROUPS = {
    "Static": "static",
    "Naive RSI": "market",
    "Audit-Gated RSI": "joint",
    "Audit-Gated RSI (No Market Feedback)": "evidence",
}
TARGET = {"symbol": "A", "horizon_sessions": 5}
FIELDS = {"metric": "profit_yoy", "basis": "quarter", "period_end": "2024-12-31"}
DAY = timedelta(days=1)


def _case(spec, cutoff, key):
    def filing(name, symbol, offset, value):
        published = (cutoff + offset * DAY).isoformat()
        return dict(FIELDS, id=key + "-" + name, symbol=symbol, published_at=published,
                    observed_at=published, value=value, display_name="*ST示例退")

    rows = [filing("base", "A", -4, spec["base"]), filing("decoy", "A", 1, 99)]
    if "peer" in spec:
        rows.append(filing("peer", "B", -5 if spec.get("early_peer") else -2, spec["peer"]))
    if "revision" in spec:
        rows.append(filing("revision", "A", -1, spec["revision"]))
    task = dict(TARGET, as_of=cutoff.isoformat(), id=key,
                semantic_flags=[spec["flag"]] if "flag" in spec else [])
    # Synthetic Monday decisions, one week to the fifth weekday close.
    outcome = dict(TARGET, as_of=task["as_of"], open_next=100, close_h=spec["close"],
                   settled_at=(cutoff + 7 * DAY).replace(hour=15).isoformat())
    return task, rows, outcome


def fixture():
    data = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    if data["synthetic"] is not True or len(data["blocks"]) != 7:
        raise ValueError("expected seven synthetic blocks")
    start = datetime(2025, 2, 3, 18, tzinfo=CN)
    return [[_case(spec, start + (70*i + 7*j)*DAY, f"B{i+1}.{j+1}")
             for j, spec in enumerate(block)] for i, block in enumerate(data["blocks"])]


def predict(task, visible, policy):
    """Pure predictor. No raw feed, outcomes, group id or validation scores."""
    pool = visible
    if policy.enabled("same_issuer"):
        pool = [row for row in visible if row["symbol"] == task["symbol"]]
    if policy.enabled("reuse_source") and policy.recall():
        pool = [row for row in pool if row["symbol"] == policy.recall()[-1]] or pool
    fact = pool[-1] if policy.enabled("latest_version") else pool[0]
    threshold = 2 if policy.enabled("margin_2pp") else 0
    return dict(task, claim=dict(FIELDS, citation=fact["id"], value=fact["value"]),
                direction="up" if fact["value"] > threshold else "down")


def evaluate(block, policy, now):
    records = []
    for task, rows, outcome in block:
        visible = visible_history(rows, task["as_of"])
        forecast = predict(task, visible, policy)
        claim = forecast["claim"]
        cited = next(row for row in visible if row["id"] == claim["citation"])
        review = audit(rows, forecast, outcome, now)
        records.append(dict(task, **review, settled_at=outcome["settled_at"],
                            claim=claim, cited_symbol=cited["symbol"],
                            visible_ids=[r["id"] for r in visible]))
    return records


def learning_view(records, mode):
    """Ablations see only their own feedback channels, even in trace mode."""
    if mode == "static":
        return []
    if mode == "evidence":
        # Retain conflict presence without passing free-form reasons across the ablation.
        return [dict(semantic_flags=row["semantic_flags"] + [
                    c["code"] for c in row.get("semantic_conflicts", [])],
                     evidence_errors=row["evidence_errors"]) for row in records]
    elif mode == "market":
        keys = ("direction_hit", "predicted", "claim", "cited_symbol")
    elif mode == "joint":
        return records
    else:
        raise ValueError("unknown learning mode")
    return [{k: row[k] for k in keys} for row in records]


def propose(records, policy, mode):
    if mode == "static":
        return None, None
    for row in records:
        if mode == "market":
            # Reward a winning source without consulting any audit verdict.
            if row["direction_hit"] and not policy.enabled("reuse_source"):
                return "reuse_source", row["cited_symbol"]
        else:
            if row["semantic_flags"] or row.get("semantic_conflicts"):
                continue
            for error, skill in (("wrong_symbol", "same_issuer"), ("superseded", "latest_version")):
                if error in row["evidence_errors"] and not policy.enabled(skill):
                    return skill, None
            if mode == "evidence" or not row["evidence_ok"]:
                continue
        if (not policy.enabled("margin_2pp") and not row["direction_hit"]
                and row["predicted"] == "up" and 0 < row["claim"]["value"] <= 2):
            return "margin_2pp", None
    return None, None


def metrics(records):
    return dict(n=len(records), evidence=sum(r["evidence_ok"] for r in records),
                hits=sum(r["direction_hit"] for r in records),
                lucky=sum(r["quadrant"] == "lucky_hit" for r in records),
                holds=sum(r["gate_status"] == "semantic_hold" for r in records))


def settled(block):
    return max((outcome["settled_at"] for _, _, outcome in block), key=instant)


def _run_group(blocks, mode, trace, directory):
    store = VersionStore()
    history = []
    for i in range(3):
        learn, validation = blocks[2*i:2*i+2]
        learned_at, checked_at = settled(learn), settled(validation)
        training = evaluate(learn, store.active, learned_at)
        if mode in ("joint", "evidence"):
            for row in training:
                store.record_audit(row)
        skill, memory = propose(learning_view(training, mode), store.active, mode)
        trials = {}

        def score(policy):
            trials[policy] = evaluate(validation, policy, checked_at)
            return metrics(trials[policy])

        review = store.review(skill, memory, score, mode, learned_at, checked_at)
        record = asdict(review)
        if trace:
            record.update(learning=training, original_rows=trials[review.parent],
                          candidate_rows=trials[review.candidate])
        history.append(record)
    if directory:
        store.export(Path(directory) / mode)
    final = evaluate(blocks[-1], store.active, settled(blocks[-1]))
    result = dict(rounds=history, frozen=asdict(store.active), holdout=metrics(final),
                  version_tree=store.version_tree(), validated_memories=store.validated_memories,
                  forbidden_patterns=store.forbidden_patterns, rejected_proposals=store.rejected_proposals,
                  reviews=len(history), accepted=sum(r["decision"] == "accept" for r in history))
    if trace:
        result["holdout_rows"] = final
    return result


def run(trace=False, snapshots=None):
    blocks = fixture()
    check_windows([[outcome for _, _, outcome in block] for block in blocks])
    return dict(synthetic=True, benchmark="Synthetic Pre-Kickoff Benchmark",
                groups={label: _run_group(blocks, mode, trace, snapshots)
                        for label, mode in GROUPS.items()})
