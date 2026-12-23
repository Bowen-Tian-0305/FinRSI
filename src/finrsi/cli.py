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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--trace", action="store_true")
    demo.add_argument("--snapshots", type=Path, help="export per-group version history")
    commands.add_parser("attack-suite")
    commands.add_parser("ledger-demo")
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
