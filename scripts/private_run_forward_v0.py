"""Frozen V0 forward ledger. Dry-run by default. Only commit --live uses a model."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import private_collect_snapshot as capture
from scripts import private_run_qwen_pilot as p
from scripts.private_run_multimodel import MODELS, SCHEMA, digest, fingerprint, require
from finrsi import forward_ledger as ledger, llm_agent as llm, pit_guard as pit

ROOT = capture.PRIVATE / "forward_v0"
NEWS = capture.PRIVATE / "live_snapshots"
UNIVERSE = {f"{s}.{'SH' if s.startswith('6') else 'SZ'}":
            f"{('BANK', 'SPIRITS', 'AUTO', 'POWER')[i // 5]}_{i % 5 + 1:02d}"
            for i, s in enumerate(capture.PILOT)}
ISSUERS = {alias: ticker for ticker, alias in UNIVERSE.items()}
NEWS_MODE = "same_day_visible_mentions_300s"


def read_json(path):
    require(not path.is_symlink(), "unsafe path")
    return json.loads(path.read_bytes(), object_pairs_hook=llm._unique)


def policy(model, frozen_at):
    pit.instant(frozen_at)
    require(model in MODELS, "unknown model")
    definition = dict(model=model, prompt_version=SCHEMA, skills=[], frozen_at=frozen_at,
                      protocol_sha256=fingerprint([llm.SYSTEM_DECOUPLED, p.FORECAST_TASK_DECOUPLED,
                                                   p.LIMITS, p.BASIS, NEWS_MODE, UNIVERSE, capture.PILOT]))
    return dict(definition, policy_sha256=fingerprint(definition))


def load_policy():
    value = read_json(ROOT / "policy_v0.json")
    require(value == policy(value["model"], value["frozen_at"]), "changed policy")
    return value


def freeze(args):
    if (ROOT / "policy_v0.json").exists():
        frozen = load_policy()
        require(not args.model or frozen["model"] == args.model, "already frozen")
        return dict(frozen, existing=True)
    frozen = policy(args.model or MODELS[0], p.now().isoformat())
    if args.live:
        p.save(p.private_dir(ROOT.name), {"policy_v0": frozen})
    return dict(frozen, existing=False)


def panel_before(root, cutoff):
    """Use the newest completed FactorLab vintage available by cutoff, never a later revision."""
    active = p.active_panel(root)
    candidates = []
    for path in active.parent.glob("snapshot_*"):
        match = re.fullmatch(r"snapshot_(\d{8}_\d{6})_[A-Za-z0-9]+", path.name)
        if not match or path.is_symlink():
            continue
        start = datetime.strptime(match[1], "%Y%m%d_%H%M%S").replace(tzinfo=pit.CN)
        if start > cutoff or not (path / "manifest.json").is_file():
            continue
        m = read_json(path / "manifest.json")
        require(m["snapshot"] == path.name, "snapshot mismatch")
        # FactorLab writes its local creation clock in Shanghai wall time.
        created = datetime.fromisoformat(m["created"])
        if created.tzinfo is None:
            created = created.replace(tzinfo=pit.CN)
        if start <= created <= cutoff:
            candidates.append((created, path, m["files"]))
    require(candidates, "missing point-in-time panel")
    return max(candidates, key=lambda x: (x[0], x[1].name))


def panel_rows(panel, key, columns):
    import pyarrow.parquet as pq
    _, folder, hashes = panel
    path = folder / key
    require(not path.is_symlink() and not path.parent.is_symlink(), "unsafe panel")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == hashes[key], "panel changed")
        stream.seek(0)
        return pq.ParquetFile(stream).read(columns=columns, use_threads=False).to_pylist()


def news_counts(cutoff):
    """Never pass payload, timestamps, IDs, summaries or names into the model or ledger."""
    folder = NEWS / cutoff.date().isoformat()
    require(not NEWS.is_symlink() and not folder.is_symlink(), "unsafe news")
    counts, seen, shards = Counter(), set(), []
    for path in sorted(folder.glob("*.manifest.json")):
        if path.name[:6] > cutoff.strftime("%H%M%S"):
            continue
        m = read_json(path)
        started = pit.instant(m["started_at_utc8"])
        finished = pit.instant(m["finished_at_utc8"])
        if started.date() != cutoff.date() or not started <= finished <= cutoff:
            continue
        shard = path.with_suffix("").with_suffix(".jsonl")
        require(m["schema_version"] == 1 and m["file"] == shard.name and not shard.is_symlink(),
                "invalid shard")
        raw = shard.read_bytes()
        require(digest(raw) == m["sha256"] and len(raw.splitlines()) == m["records"], "shard changed")
        shards.append(m["sha256"])
        for line in raw.splitlines():
            row = json.loads(line, object_pairs_hook=llm._unique)
            if row["source"] not in capture.FEEDS or row["fetch_status"] != "ok":
                continue
            payload = row["payload"]
            key = fingerprint(payload)
            require(row["schema_version"] == 1 and key == row["full_content_sha256"], "invalid record")
            received, saved = (pit.instant(row[k]) for k in ("received_at_utc8", "persisted_at_utc8"))
            if not started <= received <= saved <= finished or key in seen:
                continue
            stamp = str(row["published_at_raw"])
            if not re.fullmatch(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-]\d\d:\d\d)?", stamp):
                continue
            published = datetime.fromisoformat(stamp)
            if published.tzinfo is None:  # Local Chinese feed clocks, never infer a missing day.
                published = published.replace(tzinfo=pit.CN)
            if max(published, received) + timedelta(seconds=300) > cutoff:
                continue
            seen.add(key)
            text = " ".join(str(payload.get(k, "")) for k in ("标题", "摘要", "内容"))
            for symbol, name in capture.PILOT.items():
                if name in text or re.search(rf"(?<!\d){symbol}(?!\d)", text):
                    counts[symbol] += 1
    return counts, shards


def calendar(path, panel, day):
    """Trusted complete list of trading dates. Never extrapolate sessions from weekdays."""
    if not path:
        local = ROOT / "sessions.json"
        if local.is_file():
            path = local
        else:
            choices = list(panel[1].parents[1].glob(
                ".venv/lib/python*/site-packages/akshare/file_fold/calendar.json"))
            if len(choices) != 1:
                return None
            path = choices[0]
    raw = read_json(path)
    require(isinstance(raw, list), "invalid calendar")
    days = [date.fromisoformat(d) for d in raw]
    require(days == sorted(set(days)), "invalid calendar order")
    if day not in days or days.index(day) + 5 >= len(days):
        return None
    i = days.index(day)
    require(all(d.weekday() < 5 for d in days[i:i+6]), "invalid session")
    return days[i:i+6]


def visible_tasks(panel, cutoff, counts, limit):
    tasks = []
    for issuer, alias in list(UNIVERSE.items())[:limit]:
        records = panel_rows(panel, f"pro/fina_indicator-{issuer}.parquet",
                             ["ts_code", "ann_date", "end_date", *p.BASIS])
        rows = p.filing_rows(records, issuer, alias, cutoff.isoformat())
        for row in rows:
            row["observed_at"] = panel[0].isoformat()
        require(rows and len(pit.visible_history(rows, cutoff.isoformat())) == len(rows), "missing facts")
        target = dict(symbol=alias, as_of=cutoff.isoformat(), horizon_sessions=5)
        tasks.append((target, rows, dict(visible_mentions=counts[issuer[:6]] if counts is not None else None)))
    return tasks


def read_ledger(path):
    if not path.exists():
        return [], set()
    return ledger.verified_entries(path)


def commit(args, path):
    now = p.now()
    day = pit.day(args.date) if args.date else now.date()
    cutoff = pit.instant(f"{day}T18:00:00+08:00")
    frozen = load_policy() if (ROOT / "policy_v0.json").exists() else None
    panel = panel_before(args.factorlab_dir, min(cutoff, now))
    sessions = calendar(args.calendar_path, panel, day)
    counts, shards = news_counts(min(now, cutoff)) if day <= now.date() else ({}, [])
    tasks = visible_tasks(panel, cutoff, counts if shards else None, args.limit_symbols)
    blockers = []
    if not frozen:
        blockers.append("not_frozen")
    elif not pit.instant(frozen["frozen_at"]) < cutoff:
        blockers.append("late_freeze")
    if now < cutoff:
        blockers.append("before_cutoff")
    if not sessions:
        blockers.append("missing_session_or_horizon")
    else:
        opening, due = f"{sessions[1]}T09:30:00+08:00", f"{sessions[-1]}T15:00:00+08:00"
        if now >= pit.instant(opening):
            blockers.append("window_closed")
    existing, _ = read_ledger(path)
    for row in existing:
        require(frozen and row["policy_node_id"] == "V0" and row["policy_sha256"] == frozen["policy_sha256"]
                and row["frozen_at"] == frozen["frozen_at"], "unmatched ledger")
        if pit.instant(row["as_of"]) > cutoff:
            blockers.append("later_commitment_exists")
    done = {row["symbol_alias"] for row in existing if pit.instant(row["as_of"]) == cutoff}
    tasks = [t for t in tasks if t[0]["symbol"] not in done]
    plan = dict(as_of=cutoff.isoformat(), eligible_symbols=len(tasks), visible_shards=len(shards),
                visible_mentions=sum(t[2]["visible_mentions"] for t in tasks) if shards else None,
                facts=sum(len(t[1]) for t in tasks), panel_created=panel[0].isoformat(),
                blockers=sorted(set(blockers)), api_calls=0, committed=0)
    if not args.live or blockers or not tasks:
        return plan
    require(path.parent.is_dir(), "missing ledger folder")
    require(os.getenv("SILICONFLOW_API_KEY", "").strip(), "missing credential")
    folder = p.private_dir(ROOT.name, "details", uuid.uuid4().hex)
    p.save(folder, dict(inputs=dict(panel=panel[1].name, shards=shards, sessions=list(map(str, sessions)),
                                   policy=frozen, tasks=tasks)))
    with p.shared_budget(args.budget_cap, namespace=ROOT.name) as (cap, checkpoint):
        require(read_ledger(path)[0] == existing, "commitments changed")
        agent = p.PilotAgent(frozen["model"], cap, timeout=60, checkpoint=checkpoint, prompt_version=SCHEMA)
        for target, rows, news in tasks:
            require(p.now() < pit.instant(opening), "window closed")
            agent.context = dict(instruction=p.FORECAST_TASK_DECOUPLED, market={}, news_mode=NEWS_MODE, news=news)
            agent.exchanges.append(dict(stage="forecast", version=0))
            result = agent.forecast(target, rows)
            checkpoint(agent._spent)
            plan["api_calls"] += int("request" in agent.exchanges[-1])
            alias = target["symbol"]
            entry = fingerprint([frozen["policy_sha256"], target])
            p.save(folder, {entry: dict(result=result, exchange=agent.exchanges[-1])})
            if not result["parse_ok"]:
                plan["blockers"].append(result["trace"]["error_type"])
                break
            forecast = result["forecast"]
            ledger.commit_prediction(path, entry_id=entry, policy_node_id="V0",
                                     policy_sha256=frozen["policy_sha256"], frozen_at=frozen["frozen_at"],
                                     as_of=target["as_of"], symbol_alias=alias, horizon_sessions=5,
                                     direction=forecast["direction"], prob_up=forecast["prob_up"],
                                     rank_score=forecast["rank_score"], open_at=opening, due_at=due)
            plan["committed"] += 1
        plan["estimated_cost_rmb"] = agent.spent_rmb
    return plan


def settle(args, path):
    require(path.is_file(), "missing ledger")
    now = p.now()
    commitments, done = read_ledger(path)
    due = [r for r in commitments if r["entry_id"] not in done and pit.instant(r["due_at"]) <= now]
    report = dict(mature=len(due), available=0, settled=0, pending_data=0)
    if not due:
        return report
    panel = panel_before(args.factorlab_dir, now)
    due = [r for r in due if pit.instant(r["due_at"]) <= panel[0]]
    report["pending_data"] = report["mature"] - len(due)
    if not due:
        return report
    columns = sorted({ISSUERS[r["symbol_alias"]] for r in due})
    bars = {}
    for field in ("O", "P"):
        rows = panel_rows(panel, f"A_{field}.parquet", ["trade_date", *columns])
        bars[field] = {pit.day(str(r["trade_date"])[:10]): r for r in rows}
        require(len(bars[field]) == len(rows), "duplicate session")
    sessions = sorted(bars["O"])
    require(sessions == sorted(bars["P"]), "calendar mismatch")
    for row in due:
        start, opening, end = (pit.instant(row[k]) for k in ("as_of", "open_at", "due_at"))
        require(row["policy_node_id"] == "V0" and row["horizon_sessions"] == 5, "wrong ledger")
        if not sessions or end.date() > sessions[-1]:
            report["pending_data"] += 1
            continue
        i = sessions.index(start.date())
        require(i + 5 < len(sessions) and opening.isoformat() == f"{sessions[i+1]}T09:30:00+08:00"
                and end.isoformat() == f"{sessions[i+5]}T15:00:00+08:00", "session mismatch")
        symbol = ISSUERS[row["symbol_alias"]]
        target = dict(symbol=symbol, as_of=row["as_of"], horizon_sessions=5)
        outcome = dict(target, settled_at=row["due_at"], open_next=bars["O"][opening.date()][symbol],
                       close_h=bars["P"][end.date()][symbol])
        try:
            change = pit.feedback(target, outcome, now.isoformat())
        except ValueError:
            report["pending_data"] += 1
            continue
        report["available"] += 1
        if args.live:
            ledger.settle_prediction(path, entry_id=row["entry_id"], realized_return=change,
                                     settled_at=row["due_at"])
            report["settled"] += 1
    return report


def ledger_path(path):
    path = (path or ROOT / "ledger.jsonl").absolute()
    require(path.suffix == ".jsonl" and ".." not in path.parts and not path.is_symlink()
            and not any(part.is_symlink() for part in path.parents), "unsafe ledger")
    if path.is_relative_to(capture.PRIVATE):
        require(path.parent == ROOT, "protected private directory")
    return path


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)
    for name in ("freeze", "commit", "settle", "verify"):
        sub = subs.add_parser(name)
        mode = sub.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true")
        mode.add_argument("--live", action="store_true")
        if name == "freeze":
            sub.add_argument("--model", choices=MODELS)
        else:
            sub.add_argument("--ledger-path", type=Path)
        if name in ("commit", "settle"):
            sub.add_argument("--factorlab-dir", type=Path, default=os.getenv("FACTORLAB_DIR"))
        if name == "commit":
            sub.add_argument("--date", help="Shanghai trading day YYYY-MM-DD (default today)")
            sub.add_argument("--limit-symbols", type=int, choices=range(1, len(UNIVERSE)+1), default=len(UNIVERSE))
            sub.add_argument("--calendar-path", type=Path, default=os.getenv("FINRSI_CALENDAR"))
            sub.add_argument("--budget-cap", type=float, default=10.0)
        if name == "verify":
            sub.add_argument("--expected-head")
    args = cli.parse_args(argv)
    try:
        require(not ROOT.is_symlink() and not capture.PRIVATE.is_symlink(), "unsafe root")
        if args.command == "freeze":
            result = freeze(args)
        else:
            path = ledger_path(args.ledger_path)
            if args.command == "commit":
                require(0 < pit.number(args.budget_cap) <= p.HARD_CAP, "invalid budget")
                result = commit(args, path)
            elif args.command == "settle":
                result = settle(args, path)
            else:
                result = ledger.verify_ledger(path, expected_head=args.expected_head)
        print(json.dumps(dict(command=args.command, dry_run=not args.live, **result)))
        return int(args.live and bool(result.get("blockers")))
    except Exception as exc:
        print(json.dumps(dict(status="incomplete", error_type=type(exc).__name__)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
