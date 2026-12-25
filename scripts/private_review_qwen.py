"""Read and verify local pilot archives. No network transport, SQL or model calls."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import secrets
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import private_compare_qwen as c
from finrsi import audit_gate, llm_agent as llm, metrics

p = c.p
GROUPS = ("Learn_1", "Val_1_v0", "Val_1_v1")


def groups(run):
    details = run["details"]
    c.require(len(details) == 16, "incomplete forecasts")
    result = {GROUPS[0]: [d["attempts"][0] for d in details[:8]],
              GROUPS[1]: [d["attempts"][0] for d in details[8:]]}
    sizes = [len(d["attempts"]) for d in details]
    c.require(sizes[:8] == [1]*8 and sizes[8:] in ([1]*8, [2]*8), "incomplete arms")
    if sizes[-1] == 2:
        result[GROUPS[2]] = [d["attempts"][1] for d in details[8:]]
    return result


def verify_new(old, new, tasks, bars, frozen):
    """Replay recorded completions. Verify actual request bodies before accepting paired metrics."""
    s = new["settings"]
    c.require(s["prompt_version"] == "v2_enum" and s["cap_rmb"] == c.CAP, "wrong settings")
    for key in ("model", "snapshot", "anonymize", "token_limits", "limit", "rates_per_million", "timeout"):
        c.require(s[key] == old["settings"][key], "settings changed")
    seen = []
    calls = new["exchanges"]

    def recorded(url, payload, timeout):
        x = calls[len(seen)]
        t = x["trace"]
        c.require(payload == x["request"] and len(x["outputs"]) == 1
                  and c.digest(llm._json(payload["messages"]).encode()) == t["prompt_sha256"],
                  "request changed")
        seen.append(t["prompt_sha256"])
        return dict(choices=[dict(message=x["outputs"][0],
                                  finish_reason="length" if t["error_type"] == "invalid_response" else "stop")],
                    usage=dict(prompt_tokens=t["input_tokens"], completion_tokens=t["output_tokens"]))

    agent = c.PairedAgent(old, c.CAP, None, recorded)
    reconstructed = p.run_pilot(tasks, bars, agent, frozen_news=frozen, finish_parent=True)
    c.require(len(seen) == len(calls) and len(seen) in (17, 25), "incomplete replay")
    # Recorded latencies cannot be reproduced. Preserve all other fields.
    for a, b in zip(reconstructed["exchanges"], calls, strict=True):
        a["trace"]["latency_ms"] = b["trace"]["latency_ms"]
        c.require(a == b, "trace drift")
    for key in ("details", "proposal", "trajectory", "rejected"):
        c.require(llm._json(reconstructed[key]) == llm._json(new[key]), "result drift")
    for k in ("metrics", "decision", "reason", "cases", "estimated_cost_rmb"):
        c.require(reconstructed["summary_sanitized"][k] == new["summary_sanitized"][k], "metric drift")
    return len(seen)


def status(r):
    return r["gate_status"] if r["parse_ok"] else "parse_failure"


def describe(arm):
    rows = [a["settled"] for a in arm]
    forecasts = [a["prediction"]["forecast"] for a in arm if a["settled"]["parse_ok"]]
    proc = metrics.process_metrics(rows)
    return dict(**p.counts(rows), parsed=proc["parsed"], parse_failures=proc["parse_failures"],
                deterministic=proc["error_rows"], repeated=proc["repeated_rows"],
                hold=sum(status(r) == "semantic_hold" for r in rows),
                claims=sum(len(f["claims"]) for f in forecasts),
                claimed_peer=sum(t["symbol"] != f["symbol"] for f in forecasts for t in f["claims"]),
                has_flags=sum(bool(f.get("semantic_flags")) for f in forecasts),
                generic_attribution=sum("unresolved_attribution" in f.get("semantic_flags", []) for f in forecasts),
                has_notes=sum(bool(f.get("uncertainty_notes")) for f in forecasts),
                has_conflicts=sum(bool(f.get("semantic_conflicts")) for f in forecasts),
                brier=metrics.evaluate(rows)["brier_score"])


def paired(left, right):
    pairs = [(a["settled"], b["settled"]) for a, b in zip(left, right, strict=True)]
    transitions = Counter(status(a) + "->" + status(b) for a, b in pairs)
    common = [(a, b) for a, b in pairs if a["parse_ok"] and b["parse_ok"]]
    c.require(all(a["actual"] == b["actual"] and a["realized_return"] == b["realized_return"]
                  for a, b in common), "label disagreement")
    hits = Counter((a["direction_hit"], b["direction_hit"]) for a, b in common)
    labels = [int(a["actual"] == "up") for a, _ in common]
    scores = [metrics.brier_score([pair[i]["prob_up"] for pair in common], labels) for i in range(2)]
    deltas = [(a["prob_up"] - y)**2 - (b["prob_up"] - y)**2 for (a, b), y in zip(common, labels)]
    # Descriptive sensitivity only. Never recompute the official decision on exclusions.
    leave_one_out = [(sum(deltas)-d)/(len(deltas)-1) for d in deltas] if len(deltas) > 1 else []
    return dict(n=len(pairs), transitions=dict(transitions), common_parsed=len(common),
                both_correct=hits[True, True], both_wrong=hits[False, False],
                gained=hits[False, True], lost=hits[True, False], always_up_hits=sum(labels),
                common_brier=scores, brier_gain_loo_range=([min(leave_one_out), max(leave_one_out)]
                                                         if leave_one_out else None),
                largest_gain_fraction=(max(deltas)/sum(deltas) if sum(deltas) > 1e-12 else None))


def citation_sensitivity(run):
    """Counterfactual only. Tie equal claims within each date, keep hard errors fixed.

    Enumerate binary review outcomes per distinct held citation set. Counts are
    not probabilities. Never return or apply a replacement policy.
    """
    blocks, held, shared = [], {}, 0
    for i, d in enumerate(run["details"][8:]):
        if len(d["attempts"]) != 2:
            return None
        pair = []
        for a in d["attempts"]:
            r = a["settled"]
            if not r["parse_ok"]:
                return None
            claims = tuple(sorted(map(llm._json, a["prediction"]["forecast"]["claims"])))
            k = (i, claims)
            if status(r) == "semantic_hold":
                held.setdefault(k, len(held))
            pair.append((k, r))
        shared += pair[0][0] == pair[1][0]
        blocks.append(pair)
    c.require(len(blocks) == 8 and len(held) <= 16, "unexpected validation size")

    def count(arm, mask):
        n = hits = evidence = lucky = 0
        for pair in blocks:
            k, r = pair[arm]
            ok = r["evidence_ok"] or (status(r) == "semantic_hold" and bool(mask & (1 << held[k])))
            evidence += ok
            hits += r["direction_hit"]
            lucky += r["direction_hit"] and not ok
            n += 1
        return dict(n=n, evidence=evidence, lucky=lucky, hits=hits)

    total = 1 << len(held)
    accepts, necessary = 0, total - 1
    for mask in range(total):
        if p.rsi.improves(count(0, mask), count(1, mask)):
            accepts += 1
            necessary &= mask
    gains = {k for (ka, a), (k, b) in blocks if not a["direction_hit"] and b["direction_hit"]}
    return dict(shared_claim_pairs=shared, distinct_holds=len(held), assignments=total,
                accepting_assignments=accepts, required_passes=necessary.bit_count() if accepts else None,
                required_are_gains=bool(accepts and gains and
                                        {k for k, bit in held.items() if necessary & (1 << bit)} == gains),
                all_holds_cleared=[count(i, total-1) for i in (0, 1)])


def describe_run(run):
    arms = groups(run)
    summary = run["summary_sanitized"]
    learned = {err for a in arms[GROUPS[0]] for err in a["settled"].get("evidence_errors", [])}
    recurrence = {k: sum(bool(learned.intersection(a["settled"].get("evidence_errors", []))) for a in arm)
                  for k, arm in arms.items() if k != GROUPS[0]}
    return dict(arms={k: describe(v) for k, v in arms.items()}, decision=summary["decision"],
                reason=summary["reason"], learned_error_recurring_rows=recurrence,
                hypothetical_citation_only=citation_sensitivity(run),
                validation=paired(arms[GROUPS[1]], arms[GROUPS[2]]) if GROUPS[2] in arms else None)


def perturbation_check(old):
    """Isolate the gate with controlled variations of the same real citation. No market labels."""
    counts = Counter()
    for d in old["details"]:
        for a in d["attempts"]:
            f = a["prediction"]["forecast"]
            # Always start with a valid target citation, even for a peer-only forecast.
            ids = {t["citation"] for t in f["claims"]}
            eligible = [t for t in d["rows"] if t["symbol"] == f["symbol"]]
            fact = next((t for t in eligible if t["id"] in ids), eligible[0])
            claim = dict({k: fact[k] for k in llm.CLAIM - {"citation"}}, citation=fact["id"])
            base = dict(d["target"], claims=[claim], claim=claim)
            note = dict(uncertainty_notes=["general market volatility"])
            conflict = dict(code="conflicting_basis", citation=claim["citation"], reason="unresolved basis")
            cases = [
                ("clean", base, "pass"),
                ("uncertain", dict(base, **note), "pass"),
                ("conflict", dict(base, semantic_conflicts=[conflict]), "semantic_hold"),
                ("unknown_code", dict(base, semantic_conflicts=[dict(conflict, code="other")]), "semantic_hold"),
                ("value", dict(base, claim=dict(claim, value=claim["value"] + 1), **note), "wrong_value"),
                ("basis", dict(base, claim=dict(claim, basis="different"), **note), "wrong_basis"),
                ("missing", dict(base, claim=dict(claim, citation="missing"), **note), "unknown_citation")]
            peer = next(r for r in d["rows"] if r["symbol"] != f["symbol"])
            peer_claim = dict({k: peer[k] for k in llm.CLAIM - {"citation"}}, citation=peer["id"])
            cases.append(("peer", dict(base, claim=peer_claim, claims=[peer_claim],
                                       semantic_conflicts=[dict(conflict, citation=peer["id"])]), "wrong_symbol"))
            for name, payload, expected in cases:
                review = audit_gate.assess(d["rows"], payload)
                ok = (review["gate_status"] == expected if expected in ("pass", "semantic_hold")
                      else review["gate_status"] == "deterministic_reject" and expected in review["evidence_errors"])
                c.require(ok, "injected control failed")
                counts[name] += 1
    return dict(counts)


def review_pack(runs):
    """Shuffle and collapse identical factual questions. Keep the lookup separate."""
    by_content = {}
    for version, run in runs.items():
        for i, d in enumerate(run["details"]):
            for j, a in enumerate(d["attempts"]):
                if not a["prediction"]["parse_ok"]:
                    continue
                f = a["prediction"]["forecast"]
                claims = sorted(({k: t[k] for k in llm.CLAIM} for t in f["claims"]), key=llm._json)
                facts = sorted(({k: t[k] for k in ("id", "pub_date", "symbol", "metric", "basis",
                                                  "period_end", "value")} for t in d["rows"]), key=llm._json)
                body = dict(target=f["symbol"], as_of=f["as_of"], facts=facts, claims=claims)
                by_content.setdefault(llm._json(body), []).append([version, i, j])
    items = list(by_content.items())
    secrets.SystemRandom().shuffle(items)
    blind, key = [], {}
    for body, refs in items:
        code = secrets.token_hex(8)
        key[code] = refs
        blind.append(dict(item=code, **json.loads(body), verdict=None, rationale=None))
    return blind, key


def worksheet(blind):
    """Readable alternative to JSON, with no new flags or outcome hints."""
    lines = ["# FinRSI · 财报引用盲审", "", "仅供本地复核，请勿公开或转发。", "",
             "逐项核对每个主张是否引用了截点可见的目标公司证据。比较主体、报告期、指标、口径与数值。",
             "每题任选一项，并写明有问题的引用编号及原因。此卷只检验财报引用，不能判断市场因果关系。",
             "同一截点、同一证据及同一组主张合并为一题。", ""]
    for i, b in enumerate(blind, 1):
        lines += [f"## {i:02d} · {b['item']}", "", f"目标 {b['target']}　截点 {b['as_of']}", "",
                  "|类型|证据编号|主体|报告期|指标|口径|数值|披露日|", "|---|---|---|---|---|---|---:|---|"]
        for section, label, field in (("facts", "证据", "id"), ("claims", "主张", "citation")):
            for t in b[section]:
                row = [label, t[field], t["symbol"], t["period_end"], t["metric"], t["basis"],
                       str(t["value"]), t.get("pub_date", "—")]
                lines.append("|" + "|".join(row) + "|")
        lines += ["", "- [ ] 引用支持全部主张", "- [ ] 至少一处明确错误", "- [ ] 信息不足，需进一步核实",
                  "", "依据与备注　____________________", ""]
    return "\n".join(lines)


def analyze(old, tasks, bars, new=None):
    frozen, checks = c.preflight(old, tasks, bars)
    runs = {"v1_legacy": old}
    report = dict(api_calls=0, checks=checks, v1_legacy=describe_run(old),
                  controlled_gate_checks=perturbation_check(old))
    if new is not None:
        report["new_replay_calls"] = verify_new(old, new, tasks, bars, frozen)
        report["v2_enum"] = describe_run(new)
        runs["v2_enum"] = new
        first, second = groups(old), groups(new)
        report["paired"] = {k: paired(first[k], v) for k, v in second.items()}
        report["same_skill"] = bool(new["proposal"] and
                                    old["proposal"]["rule_text"] == new["proposal"]["rule_text"])
    blind, key = review_pack(runs)
    report["review"] = dict(unique_items=len(blind), covered=sum(map(len, key.values())),
                            adjudicated=0, scope="structured citations only")
    return report, blind, key


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_run")
    parser.add_argument("--new-run")
    parser.add_argument("--save-private", action="store_true")
    args = parser.parse_args(argv)
    try:
        old, reference = c.archive(args.legacy_run)
        new = None
        hashes = {"v1_legacy": reference}
        if args.new_run:
            new, hashes["v2_enum"] = c.archive(args.new_run)
            path = p.PRIVATE / args.new_run / "plan.json"
            c.require(not path.is_symlink() and json.loads(path.read_text())["archive_sha256"] == reference,
                      "paired reference changed")
        bars, reports = p.load_panel(c.panel_path(old["settings"]["snapshot"]))
        report, blind, key = analyze(old, p.build_tasks(bars, reports), bars, new)
        report["archives"] = hashes
        if args.save_private:
            os.umask(0o077)
            folder = p.private_dir(p.PRIVATE.name) / ("review-" + secrets.token_hex(8))
            folder.mkdir(mode=0o700)
            report["review_id"] = folder.name
            p.save(folder, dict(analysis=report, blind=blind, lookup=key))
            with (folder / "blind.md").open("x", encoding="utf-8") as out:
                out.write(worksheet(blind))
        print(json.dumps(report))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status="incomplete", error_type=type(exc).__name__)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
