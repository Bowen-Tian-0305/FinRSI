"""CLI and local-file preview share the same strict JSON serializer."""
import argparse
import json
from pathlib import Path

from .attacks import attack_suite
from .benchmark import run


def encode(report):
    return json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False)


def export_web(path):
    payload = encode(run(trace=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("window.FINRSI = " + payload + ";\n").encode("utf-8"))
    return {"synthetic": True, "path": str(path)}


def portfolio_demo():
    """One synthetic cohort. The label clock stays fixed even if liquidation is delayed."""
    from .audit_gate import audit
    from .metrics import evaluate
    from .portfolio import backtest

    dates = ["2025-02-" + d for d in ("10", "11", "12", "13", "14", "17", "18")]
    sessions = [dict(date=d, bars={symbol: dict(open=10, close=10) for symbol in "ABCD"})
                for d in dates]
    sessions[0]["signals"] = [dict(symbol=s) for s in "ABCD"]
    sessions[1]["bars"]["D"].update(open=11, close=11, limit_up=True)
    sessions[5]["bars"]["A"]["close"] = 10.6
    sessions[5]["bars"]["B"].update(close=9, limit_down=True)
    sessions[6]["bars"]["B"]["close"] = 9.5
    sessions[5]["bars"]["D"]["close"] = 11.2
    rows = []
    for symbol, score in zip("ABCD", (.8, .55, .6, .7)):
        target = dict(symbol=symbol, as_of=dates[0] + "T18:00:00+08:00", horizon_sessions=5)
        fact = dict(metric="profit_yoy", basis="quarter", period_end="2024-12-31", value=5)
        filing = dict(fact, id=symbol, symbol=symbol, pub_date="2025-02-07")
        forecast = dict(target, direction="up", claim=dict(fact, citation=symbol))
        outcome = dict(target, open_next=sessions[1]["bars"][symbol]["open"],
                       close_h=sessions[5]["bars"][symbol]["close"],
                       settled_at=dates[5] + "T15:00:00+08:00")
        review = audit([filing], forecast, outcome, outcome["settled_at"])
        rows.append(dict(review, prob_up=score, rank_score=score))
    return dict(synthetic=True, metrics=evaluate(rows),
                portfolio=backtest(sessions, initial_cash=20000, slots=4))


def ledger_demo():
    """Use a disposable synthetic ledger and a separate damaged copy."""
    from tempfile import TemporaryDirectory
    from .forward_ledger import commit_prediction, settle_prediction, verify_ledger

    group = run()["groups"]["Audit-Gated RSI"]
    tree = group["version_tree"]
    node = next(n for n in tree["nodes"] if n["node_id"] == tree["active_node_id"])
    due = "2026-04-20T15:00:00+08:00"
    with TemporaryDirectory() as temp:
        ledger = Path(temp) / "forward.jsonl"
        prediction = commit_prediction(
            ledger, entry_id="case-1", policy_node_id=node["node_id"],
            policy_sha256=node["policy_sha256"], frozen_at="2026-04-10T18:00:00+08:00",
            as_of="2026-04-13T18:00:00+08:00", symbol_alias="A", horizon_sessions=5,
            direction="up", prob_up=.6, rank_score=.2, open_at="2026-04-14T09:30:00+08:00",
            due_at=due, now="2026-04-13T18:01:00+08:00")
        original = ledger.read_bytes()
        settlement = settle_prediction(ledger, entry_id=prediction["entry_id"],
                                       realized_return=-.01, settled_at=due, now=due)
        stats = verify_ledger(ledger, now=due, expected_head=settlement["payload_sha256"])
        damaged = Path(temp) / "damaged.jsonl"
        damaged.write_bytes(ledger.read_bytes().replace(b'"up"', b'"down"'))
        try:
            verify_ledger(damaged, now=due)
        except ValueError as exc:
            if str(exc) != "broken hash chain":
                raise
        else:
            raise RuntimeError("tampering undetected")
        return dict(synthetic=True, prediction=prediction, settlement=settlement, **stats,
                    original_preserved=ledger.read_bytes().startswith(original), tamper_detected=True)


def skill_demo():
    """Two independent validation scenarios for one synthetic Learn proposal."""
    from .audit_gate import assess, settle_review
    from .metrics import evaluate
    from .rsi_contracts import VersionStore
    from .skills import apply_post_skills, apply_pre_skills, propose_executable_skill

    target = dict(symbol="A", as_of="2025-02-10T18:00:00+08:00", horizon_sessions=5)
    fact = dict(metric="profit_yoy", basis="quarter", period_end="2024-12-31", value=5)
    raw = [dict(fact, id="peer", symbol="B", pub_date="2025-02-01"),
           dict(fact, id="old", symbol="A", pub_date="2025-02-01"),
           dict(fact, id="new", symbol="A", pub_date="2025-02-05", value=6)]
    filters = ("op:filter_same_issuer", "op:filter_latest_vintage")
    views = [[r["id"] for r in apply_pre_skills(target, raw, filters[:i])] for i in range(3)]

    def example(day, positive, index=2, probability=.9):
        clock = dict(target, as_of=f"2025-02-{day}T18:00:00+08:00")
        row = raw[index]
        claim = dict(fact, value=row["value"], citation=row["id"], symbol=row["symbol"])
        forecast = dict(clock, direction="up", claim=claim, prob_up=probability, rank_score=.7)
        check = assess(raw, forecast)
        due = f"2025-02-{day+7}T15:00:00+08:00"
        outcome = dict(clock, open_next=10, close_h=11 if positive else 9, settled_at=due)
        return dict(settle_review(forecast, check, outcome, due), parse_ok=True,
                    prob_up=probability, rank_score=forecast["rank_score"])

    lucky = example(10, True, 0, .99)
    verified = [example(10, up) for up in (True, True, True, False, False)]
    spec = propose_executable_skill([lucky, *verified], filters)
    clean = propose_executable_skill(verified, filters)

    def validate(outcomes):
        rows = [example(18, up) for up in outcomes]

        def score(policy):
            calibrated = [apply_post_skills(dict(r, direction=r["predicted"]), policy.skills)
                          for r in rows]
            result = evaluate(calibrated)
            return dict(n=len(rows), evidence=sum(r["evidence_ok"] for r in rows),
                        hits=sum(r["direction_hit"] for r in rows), lucky=0,
                        brier=result["brier_score"], ece=result["ece"])

        review = VersionStore().review(spec.skill_id, None, score, "joint",
                                       "2025-02-17T15:00:00+08:00", "2025-02-25T15:00:00+08:00")
        return dict(decision=review.decision, reason=review.reason,
                    before=review.before, after=review.after)

    return dict(synthetic=True, raw_ids=views[0], same_issuer=views[1], latest_vintage=views[2],
                raw_audit=dict(peer=lucky["evidence_errors"], old=example(10, False, 1)["evidence_errors"]),
                calibration=dict(active_filters=filters, verified=len(verified), excluded=lucky["quadrant"],
                                 skill_id=spec.skill_id, verified_only_skill_id=clean.skill_id,
                                 alpha=dict(spec.params)["alpha"], sha256=spec.sha256),
                validation=validate([True, False, True, False]),
                mismatched_validation=validate([True] * 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--trace", action="store_true")
    demo.add_argument("--snapshots", type=Path, help="export per-group version history")
    commands.add_parser("attack-suite")
    commands.add_parser("ledger-demo")
    commands.add_parser("skill-demo")
    web = commands.add_parser("export-web")
    web.add_argument("--output", type=Path, default=Path("docs/demo_data.js"))
    bundle = commands.add_parser("export-rsi-bundle")
    bundle.add_argument("--out", type=Path, required=True)
    commands.add_parser("portfolio-demo")
    args = parser.parse_args()
    if args.command == "attack-suite":
        report = attack_suite()
        print(encode(report))
        return int(report["blocked"] != report["total"])
    if args.command == "export-rsi-bundle":
        from .rsi_contracts import export_penguin_bundle
        print(encode(export_penguin_bundle(args.out)))
    elif args.command == "skill-demo":
        print(encode(skill_demo()))
    elif args.command == "ledger-demo":
        print(encode(ledger_demo()))
    elif args.command == "portfolio-demo":
        print(encode(portfolio_demo()))
    elif args.command == "export-web":
        print(encode(export_web(args.output)))
    else:
        print(encode(run(args.trace, args.snapshots)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
