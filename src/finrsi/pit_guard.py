"""Fail-closed visibility, vintage selection and feedback clocks."""
import math
import re
from datetime import date, datetime, time, timedelta, timezone

CN = timezone(timedelta(hours=8))
STAMP = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)"


def instant(value):
    if not isinstance(value, str) or not re.fullmatch(STAMP, value, re.ASCII):
        raise ValueError("expected timestamp with explicit offset")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(CN)


def day(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("invalid calendar date")
    return date.fromisoformat(value)


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected finite number")
    return value


def code(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("use stable identifiers, never display names")
    return value


def _release(row):
    if "pub_date" in row:
        if "published_at" in row:
            raise ValueError("ambiguous publication clock")
        return datetime.combine(day(row["pub_date"]) + timedelta(days=1), time.min, CN)
    return instant(row.get("published_at"))


def available_at(row, buffer_seconds=0):
    if type(buffer_seconds) is not int or buffer_seconds < 0:
        raise ValueError("invalid buffer")
    release = _release(row)
    # Only a date-level archive may lack reception time.
    seen = (release if "pub_date" in row and "observed_at" not in row
            else instant(row.get("observed_at")))
    return max(release, seen) + timedelta(seconds=buffer_seconds)


def news_snapshot(rows, as_of, buffer_seconds=300):
    """Numeric reviewed signals only. Never pass titles or raw metadata."""
    cutoff = instant(as_of)
    result = []
    for row in rows:
        instant(row.get("observed_at"))
        ready = available_at(row, buffer_seconds)
        if ready <= cutoff:
            result.append(dict(id=code(row.get("id")), symbol=code(row.get("symbol")),
                               signal=number(row.get("signal")), available_at=ready.isoformat()))
    return result


def visible_history(rows, as_of, buffer_seconds=0):
    """Include all visible vintages for citation review, ordered by publication."""
    cutoff = instant(as_of)
    visible, values, ids = [], {}, set()
    for row in rows:
        ready = available_at(row, buffer_seconds)
        if ready > cutoff:
            continue
        clean = {k: code(row.get(k)) for k in ("id", "symbol", "metric", "basis")}
        if clean["id"] in ids:
            raise ValueError("duplicate citation id")
        ids.add(clean["id"])
        period = day(row.get("period_end"))
        release = _release(row)
        if period > (day(row["pub_date"]) if "pub_date" in row else release.date()):
            raise ValueError("period ends after release")
        key = (clean["symbol"], clean["metric"], clean["basis"], period, release)
        value = number(row.get("value"))
        if values.setdefault(key, value) != value:
            raise ValueError("conflicting values at same publication time")
        clean.update(period_end=period.isoformat(), value=value, available_at=ready.isoformat(),
                     release_bound=release.isoformat())
        visible.append(clean)
    return sorted(visible, key=lambda r: (instant(r["release_bound"]), r["id"]))


def snapshot(rows, symbol, metric, basis, as_of, period_end=None, buffer_seconds=0):
    pool = [r for r in visible_history(rows, as_of, buffer_seconds)
            if (r["symbol"], r["metric"], r["basis"]) == (symbol, metric, basis)
            and (period_end is None or r["period_end"] == period_end)]
    return max(pool, key=lambda r: (r["period_end"], instant(r["release_bound"])), default=None)


def check_windows(blocks):
    """Input contains timing metadata only, never outcomes."""
    previous = None
    for block in blocks:
        times = [(instant(r["as_of"]), instant(r["settled_at"])) for r in block]
        if not times or any(end <= start for start, end in times):
            raise ValueError("invalid settlement window")
        if previous is not None and previous >= min(t[0] for t in times):
            raise ValueError("cross_window_overlap")
        previous = max(t[1] for t in times)


def feedback(forecast, outcome, now):
    cutoff = instant(forecast["as_of"])
    for row in (forecast, outcome):
        code(row.get("symbol"))
        if type(row.get("horizon_sessions")) is not int or row["horizon_sessions"] not in (5, 20):
            raise ValueError("invalid horizon")
    if (instant(outcome["as_of"]) != cutoff or forecast["symbol"] != outcome["symbol"]
            or forecast["horizon_sessions"] != outcome["horizon_sessions"]):
        raise ValueError("unmatched outcome")
    if not cutoff < instant(outcome["settled_at"]) <= instant(now):
        raise ValueError("immature or invalid feedback")
    opening, closing = number(outcome["open_next"]), number(outcome["close_h"])
    if opening <= 0 or closing < 0:
        raise ValueError("invalid price")
    return round(number(closing / opening - 1), 10)
