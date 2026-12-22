"""Single-pass private capture. Without --once, only print the offline plan.

Requires AkShare for the five news feeds. Each immutable JSONL shard has a
matching manifest, including failed/empty fetches. full_content_sha256 covers
the entire canonical UTF-8 payload supplied by the feed (no PDF downloads).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener
import uuid

PRIVATE = Path(__file__).resolve().parents[1] / "local_private"
UTC8 = timezone(timedelta(hours=8))
# Provisional pilot, five issuers each in banking, spirits, autos and power.
PILOT = {
    "600036": "招商银行",
    "601166": "兴业银行",
    "000001": "平安银行",
    "601398": "工商银行",
    "601288": "农业银行",
    "600519": "贵州茅台",
    "000858": "五粮液",
    "000568": "泸州老窖",
    "600809": "山西汾酒",
    "002304": "洋河股份",
    "002594": "比亚迪",
    "600104": "上汽集团",
    "000625": "长安汽车",
    "601633": "长城汽车",
    "601238": "广汽集团",
    "600900": "长江电力",
    "600011": "华能国际",
    "600886": "国投电力",
    "600025": "华能水电",
    "600795": "国电电力",
}
FEEDS = {"财联社": "cls", "东方财富": "em", "新浪": "sina", "富途": "futu", "同花顺": "ths"}
BASE = "https://www.cninfo.com.cn/new/"


def now():
    return datetime.now(UTC8)


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def private_dir(*parts):
    path = PRIVATE
    for part in ("", *parts):
        path = path / part
        if path.is_symlink():
            raise ValueError("Unsafe output directory")
        path.mkdir(mode=0o700, exist_ok=True)
    return path


def get_json(endpoint, params=None):
    body = urlencode(params).encode() if params else None
    request = Request(
        BASE + endpoint,
        data=body,
        headers={"User-Agent": "Mozilla/5.0", "Referer": BASE + "information/announcement/query"},
    )
    direct = build_opener(ProxyHandler({}))
    with direct.open(request, timeout=30) as response:
        return json.load(response)


def announcements(code, org, day):
    """Yield verified pages for one issuer only. Reject stale or mixed pages."""
    if code not in PILOT or not isinstance(org, str) or not org.isalnum():
        raise ValueError("Missing issuer")
    page, total, seen = 1, None, set()
    while True:
        data = get_json(
            "hisAnnouncement/query",
            {
                "pageNum": page,
                "pageSize": 30,
                "column": "szse",
                "tabName": "fulltext",
                "stock": f"{code},{org}",
                "seDate": f"{day}~{day}",
                "isHLtitle": "false",
                "plate": "",
                "searchkey": "",
                "secid": "",
                "category": "",
                "trade": "",
                "sortName": "",
                "sortType": "",
            },
        )
        received = now().isoformat()
        if data.get("code") in (429, "429"):
            raise HTTPError(BASE, 429, "Rate limit", {}, None)
        count = int(data["totalAnnouncement"])
        rows = data["announcements"]
        if count == 0 and rows in (None, []) and page == 1:
            return
        if total is None:
            total = count
        if count != total or not isinstance(rows, list) or not rows:
            raise ValueError("Inconsistent result count")
        for row in rows:
            uid = row["announcementId"]
            if not uid or not str(uid).strip() or row["secCode"] != code or uid in seen:
                raise ValueError("Unexpected issuer or repeated page")
            seen.add(uid)
        if len(seen) > total:
            raise ValueError("Excess rows")
        yield received, rows
        if len(seen) == total:
            return
        page += 1


@contextmanager
def direct_news():
    """Single-threaded collector only. Scope AkShare proxy bypass to this fetch."""
    names = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
    previous = {k: v for k, v in os.environ.items() if k.lower() in names}
    try:
        for key in previous:
            del os.environ[key]
        # Also suppress macOS system proxy discovery by requests/urllib.
        os.environ["no_proxy"] = os.environ["NO_PROXY"] = "*"
        yield
    finally:
        os.environ.pop("no_proxy", None)
        os.environ.pop("NO_PROXY", None)
        os.environ.update(previous)


def news(suffix):
    # Some AkShare adapters omit socket timeouts. Bound each call on macOS.
    def timeout(*_):
        raise TimeoutError

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(30)
    try:
        with direct_news():
            import akshare as ak

            frame = getattr(ak, "stock_info_global_" + suffix)()
        received = now().isoformat()
        rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    yield (
        received,
        [{key: None if value is None else str(value) for key, value in row.items()} for row in rows],
    )


def record(source, row, received):
    if source == "cninfo":
        published = row["announcementTime"]
        uid = row["announcementId"]
        content = row["announcementTitle"]
    else:
        published = row.get("发布时间") or row.get("时间")
        if source == "财联社":
            if not row.get("发布日期") or not published:
                raise ValueError("Missing date or time")
            published = f"{row['发布日期']} {published}"
        uid = row.get("链接") or row.get("id")
        content = row.get("内容") or row.get("摘要") or row.get("标题")
    if not published or not str(published).strip() or not content or not str(content).strip():
        raise ValueError("Incomplete payload")
    digest = hashlib.sha256(canonical(row)).hexdigest()
    return dict(
        source=source,
        raw_id=str(uid or "").strip() or digest,
        published_at_raw=published,
        received_at_utc8=received,
        persisted_at_utc8=now().isoformat(),
        full_content_sha256=digest,
        schema_version=1,
        fetch_status="ok",
        payload=row,
    )


def fetch_error(exc):
    status = getattr(exc, "code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        return "rate_limited"
    if isinstance(getattr(exc, "reason", exc), TimeoutError):
        return "timeout"
    if isinstance(exc, (KeyError, ValueError, TypeError, AttributeError)):
        return "invalid_response"
    return "error"


def capture(stream, digest, source, code, batches):
    result = dict(source=source, symbol=code, records=0, rejected=0, fetch_status="empty")
    while True:
        try:
            received, rows = next(batches)
        except StopIteration:
            break
        except Exception as exc:
            result.update(fetch_status=fetch_error(exc), error_type=type(exc).__name__)
            return result
        for row in rows:
            try:
                line = canonical(record(source, row, received)) + b"\n"
            except (KeyError, ValueError, TypeError, AttributeError):
                result["rejected"] += 1
                continue
            stream.write(line)
            stream.flush()
            digest.update(line)
            result["records"] += 1
    if result["rejected"]:
        result["fetch_status"] = "invalid_response"
    elif result["records"]:
        result["fetch_status"] = "ok"
    return result


def collect(symbols):
    started = now()
    day = started.date().isoformat()
    folder = private_dir("live_snapshots", day)
    stem = started.strftime("%H%M%S") + "-" + uuid.uuid4().hex
    shard = folder / (stem + ".jsonl")
    digest = hashlib.sha256()
    results = []
    lookup_error = "invalid_response"
    try:
        orgs = {row["code"]: row["orgId"] for row in get_json("data/szse_stock.json")["stockList"]}
    except Exception as exc:
        orgs = {}
        lookup_error = fetch_error(exc)

    with shard.open("xb") as stream:
        for code in symbols:
            if orgs:
                batches = announcements(code, orgs.get(code), day)
                results.append(capture(stream, digest, "cninfo", code, batches))
            else:
                results.append(
                    dict(source="cninfo", symbol=code, records=0, rejected=0, fetch_status=lookup_error)
                )
        for source, suffix in FEEDS.items():
            results.append(capture(stream, digest, source, None, news(suffix)))
        stream.flush()
        os.fsync(stream.fileno())

    manifest = dict(
        schema_version=1,
        started_at_utc8=started.isoformat(),
        finished_at_utc8=now().isoformat(),
        file=shard.name,
        sha256=digest.hexdigest(),
        records=sum(r["records"] for r in results),
        fetches=results,
    )
    with (folder / (stem + ".manifest.json")).open("xb") as out:
        out.write(canonical(manifest) + b"\n")
        out.flush()
        os.fsync(out.fileno())
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Overrides --once")
    parser.add_argument(
        "--limit-symbols", type=int, choices=range(1, len(PILOT) + 1), default=len(PILOT)
    )
    args = parser.parse_args(argv)
    symbols = list(PILOT)[: args.limit_symbols]
    if args.dry_run or not args.once:
        print(
            json.dumps(dict(dry_run=True, symbols=symbols, news_feeds=list(FEEDS)), ensure_ascii=False)
        )
        return 0
    manifest = collect(symbols)
    failures = sum(r["fetch_status"] not in ("ok", "empty") for r in manifest["fetches"])
    print(json.dumps(dict(records=manifest["records"], failures=failures, sha256=manifest["sha256"])))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
