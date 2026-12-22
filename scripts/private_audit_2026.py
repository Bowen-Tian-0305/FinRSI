"""Read-only 2026 pilot audit. Requires psql, PyArrow and an active panel.

Set FACTORLAB_DIR or pass --factorlab-dir for a nonstandard installation.
Use --dry-run for a plan without filesystem, database or network access.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

if __package__:
    from .private_collect_snapshot import FEEDS, PILOT, now, private_dir
else:
    from private_collect_snapshot import FEEDS, PILOT, now, private_dir

START = date(2026, 3, 1)
END = date(2026, 12, 31)
MONTHS = [f"2026-{m:02d}" for m in range(3, 13)]
PRICE = "O H L Raw V Amt P".split()
FINANCIAL = "ROE ROA ROIC Gross NetMargin Debt Current Efficiency OCF Revenue Growth Adjusted".split()
PGOPTIONS = "-c default_transaction_read_only=on -c statement_timeout=90000 -c timezone=Asia/Shanghai"


def query(through):
    # The pilot is a fixed literal table. Never interpolate CLI strings into SQL.
    mentions = ",\n".join(
        f"'{code}', count(*) FILTER (WHERE body ~ '(^|[^0-9]){code}([^0-9]|$)|{name}')"
        for code, name in PILOT.items()
    )
    codes = ",".join(f"'{code}'" for code in PILOT)
    return f"""
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;
SELECT current_setting('transaction_read_only');
SELECT json_build_object('kind','news','day',day,'source',source,
       'n',count(*),'mentions',json_build_object({mentions}))
FROM (SELECT capture_time::date AS day, coalesce(source,'unknown') AS source,
             concat_ws(' ',title,content) AS body
      FROM public.raw_news
      WHERE capture_time >= DATE '{START}' AND capture_time < DATE '{through}' + 1) AS news
GROUP BY day, source;
SELECT json_build_object('kind','announcement','day',pub_date::date,
       'code',CASE WHEN stock_code IN ({codes}) THEN stock_code ELSE '*' END,
       'n',count(*))
FROM public.raw_announcements
WHERE pub_date >= DATE '{START}' AND pub_date < DATE '{through}' + 1
  AND lower(source) = 'cninfo'
GROUP BY pub_date::date, CASE WHEN stock_code IN ({codes}) THEN stock_code ELSE '*' END;
ROLLBACK;
"""


def database(through):
    env = dict(os.environ, PGOPTIONS=PGOPTIONS, PGCONNECT_TIMEOUT="5", PGCLIENTENCODING="UTF8")
    for key in ("PGSERVICE", "PGHOSTADDR", "PGSERVICEFILE"):
        env.pop(key, None)
    result = subprocess.run(
        [
            "psql",
            "-X",
            "-w",
            "-qAt",
            "-v",
            "ON_ERROR_STOP=1",
            "-h",
            "127.0.0.1",
            "-p",
            "5432",
            "-d",
            "quant_engine",
        ],
        input=query(through),
        capture_output=True,
        encoding="utf-8",
        env=env,
        check=True,
        timeout=200,
    )
    lines = result.stdout.splitlines()
    if not lines or lines[0] != "on":
        raise RuntimeError("Unverified read-only session")
    return [json.loads(line) for line in lines[1:]]


def active_panel(root):
    if not root:
        matches = list((Path.home() / "Documents" / "ChatGPT").glob("*/FactorLab/data/active.txt"))
        if len(matches) != 1:
            raise ValueError("Set FACTORLAB_DIR")
        root = matches[0].parents[1]
    data = Path(root) / "data"
    marker = data / "active.txt"
    name = marker.read_text().strip() if marker.exists() else "panels"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not (data / name).is_dir():
        raise ValueError("Missing or invalid active panel")
    return data / name


def panel_days(panel, field, through):
    import pyarrow.parquet as pq

    file = panel / f"A_{field}.parquet"
    if not file.is_file():
        return None
    table = pq.ParquetFile(file)
    columns = [name for name in table.schema.names if name.split(".")[0] in PILOT]
    rows = table.read(columns=["trade_date", *columns], use_threads=False).to_pydict()
    days = [date.fromisoformat(str(d)[:10]) for d in rows.pop("trade_date")]
    if len(set(days)) != len(days):
        raise ValueError("Duplicate panel dates")
    eligible = [(i, d.isoformat()) for i, d in enumerate(days) if START <= d <= through]
    values = {
        name.split(".")[0]: {day for i, day in eligible if col[i] is not None and math.isfinite(col[i])}
        for name, col in rows.items()
    }
    return {day for _, day in eligible}, values


def factorlab(panel, through, matrix):
    fields, missing = {}, []
    calendar = set()
    for field in PRICE + FINANCIAL:
        data = panel_days(panel, field, through)
        if data is None:
            missing.append(field)
            fields[field] = {}
            continue
        days, fields[field] = data
        calendar.update(days)
    if not calendar:
        raise ValueError("No panel dates in the requested window")
    for month in MONTHS:
        days = {d for d in calendar if d.startswith(month)}
        for code in PILOT:
            valid = {f: days & values.get(code, set()) for f, values in fields.items()}
            matrix[code][month]["factorlab"] = dict(
                panel_days=len(days),
                valid_days={f: len(v) for f, v in valid.items()},
                price_complete_days=len(days.intersection(*(valid[f] for f in PRICE))),
                financial_complete_days=len(days.intersection(*(valid[f] for f in FINANCIAL))),
            )
    return dict(
        panel=panel.name,
        first_day=min(calendar),
        last_day=max(calendar),
        missing_files=missing,
        price_fields=PRICE,
        financial_fields=FINANCIAL,
        basis="Finite panel values, including carried values. Not disclosure counts.",
    )


def gaps(days, through):
    result = []
    day = START
    while day <= through:
        if not days.get(day.isoformat()):
            first = day
            while day <= through and not days.get(day.isoformat()):
                day += timedelta(days=1)
            result.append(
                dict(
                    start=first.isoformat(),
                    end=(day - timedelta(days=1)).isoformat(),
                    days=(day - first).days,
                )
            )
        else:
            day += timedelta(days=1)
    return result


def summarize(rows, panel, through):
    sources = sorted(set(FEEDS) | {r["source"] for r in rows if r["kind"] == "news"})
    matrix = {
        code: {m: dict(news_mentions=dict.fromkeys(sources, 0), announcements=0) for m in MONTHS}
        for code in PILOT
    }
    news = {source: Counter() for source in sources}
    market = Counter()
    present = defaultdict(set)
    for row in rows:
        day, n = row["day"], row["n"]
        if not START <= date.fromisoformat(day) <= through:
            raise ValueError("Unexpected date")
        month = day[:7]
        if row["kind"] == "news":
            source = row["source"]
            news[source][day] += n
            for code, count in row["mentions"].items():
                matrix[code][month]["news_mentions"][source] += count
        else:
            market[day] += n  # includes non-pilot issuers
            code = row["code"]
            if code in PILOT:
                matrix[code][month]["announcements"] += n
                present[day].add(code)

    coverage = {}
    for source, counts in news.items():
        coverage[source] = dict(
            first=min(counts, default=None),
            last=max(counts, default=None),
            monthly={m: sum(n for d, n in counts.items() if d.startswith(m)) for m in MONTHS},
            zero_observation_intervals=gaps(counts, through),
        )
    thresholds = {}
    for limit in (600, 1200):
        hit = sorted(day for day, n in market.items() if n >= limit)
        thresholds[str(limit)] = dict(
            days_at_limit=sum(n == limit for n in market.values()),
            days_at_or_above=len(hit),
            exact_dates=[d for d in hit if market[d] == limit],
            dates=hit,
            share_of_observed_days=len(hit) / len(market) if market else None,
            monthly={m: sum(day.startswith(m) for day in hit) for m in MONTHS},
            absent_on_flagged_days={code: [d for d in hit if code not in present[d]] for code in PILOT},
        )
    return dict(
        through_utc8=through.isoformat(),
        months=MONTHS,
        pilot=PILOT,
        matrix=matrix,
        factorlab=factorlab(panel, through, matrix),
        news=dict(
            sources=coverage,
            basis="Capture date, legacy prefix deduplication. Code/name "
            "mentions in title or body are proxies. Zero observations need not mean outages.",
        ),
        cninfo=dict(
            daily_market_counts=dict(sorted(market.items())),
            thresholds=thresholds,
            zero_observation_intervals=gaps(market, through),
            missed_fraction=None,
            basis="Publication day. Legacy 20 x 30 and requested 1200 thresholds are "
            "risk indicators. True omissions require independent source totals.",
        ),
    )


def save(report):
    directory = private_dir()
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        temp.replace(directory / "audit_2026_report.json")
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--factorlab-dir", type=Path, default=os.getenv("FACTORLAB_DIR"))
    args = parser.parse_args(argv)
    through = min(now().date(), END)
    if args.dry_run:
        print(json.dumps(dict(dry_run=True, symbols=len(PILOT), months=MONTHS, read_only=True)))
        return 0
    try:
        rows = database(through)
        report = summarize(rows, active_panel(args.factorlab_dir), through)
        save(dict(report, generated_at_utc8=now().isoformat()))
    except Exception as exc:
        print(
            json.dumps(
                dict(
                    status="audit_incomplete",
                    error_type=type(exc).__name__,
                    hint="Check local read-only psql, active panel and PyArrow.",
                )
            )
        )
        return 1
    print(json.dumps(dict(status="saved", symbols=len(PILOT), months=len(MONTHS))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
