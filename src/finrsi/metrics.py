"""Deterministic scores for chronological, settled observations. Rates are fractions."""
from decimal import Decimal
from math import fsum
from random import Random
from statistics import StatisticsError, correlation, fmean

from .pit_guard import number


def _rate(count, n):
    return count / n if n else None


def direction_accuracy(predictions, returns):
    hits = []
    for prediction, change in zip(predictions, returns, strict=True):
        if prediction not in ("up", "down", "flat"):
            raise ValueError("invalid direction")
        value = round(number(change), 10)
        hits.append(prediction == ("up" if value > 0 else "down" if value < 0 else "flat"))
    return _rate(sum(hits), len(hits))


def _series(scores, returns):
    x, y = list(map(number, scores)), list(map(number, returns))
    if len(x) != len(y):
        raise ValueError("unpaired scores")
    return x, y


def pearson_ic(scores, returns):
    x, y = _series(scores, returns)
    if len(x) < 3:
        return None
    try:
        # Scale before products to avoid overflow for extreme finite scores.
        a, b = max(map(abs, x)), max(map(abs, y))
        if not a or not b:
            return None
        return number(correlation([v / a for v in x], [v / b for v in y]))
    except StatisticsError:
        return None


def average_ranks(values):
    values = list(map(number, values))
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(order)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for index in order[i:j]:
            ranks[index] = (i + 1 + j) / 2
        i = j
    return ranks


def spearman_rank_ic(scores, returns):
    return pearson_ic(average_ranks(scores), average_ranks(returns))


def _calibration(probabilities, labels):
    for p, y in zip(probabilities, labels, strict=True):
        if not 0 <= number(p) <= 1 or number(y) not in (0, 1):
            raise ValueError("expected probability and binary up label")
        yield p, y


def brier_score(probabilities, labels):
    errors = [(p - y) ** 2 for p, y in _calibration(probabilities, labels)]
    return _rate(fsum(errors), len(errors))


def ece(probabilities, labels, bins=10):
    """Equal-width bins, left inclusive. The last bin also contains 1."""
    if type(bins) is not int or bins <= 0:
        raise ValueError("invalid bins")
    residuals = {}
    n = 0
    for p, y in _calibration(probabilities, labels):
        residuals.setdefault(min(int(Decimal(str(p)) * bins), bins - 1), []).append(p - y)
        n += 1
    return _rate(fsum(abs(fsum(group)) for group in residuals.values()), n)


def circular_block_bootstrap(values, block_size, *, statistic=fmean, samples=2000, seed=42):
    """95% percentile CI. Resample whole records together, truncate the last block."""
    values = list(values)
    n = len(values)
    if (type(block_size) is not int or not 1 <= block_size <= n
            or type(samples) is not int or samples < 2 or type(seed) is not int):
        raise ValueError("invalid bootstrap settings")
    rng = Random(seed)
    estimates = []
    for _ in range(samples):
        draw = []
        while len(draw) < n:
            start = rng.randrange(n)
            draw.extend(values[(start + i) % n] for i in range(min(block_size, n - len(draw))))
        estimate = statistic(draw)
        if estimate is None:  # Do not silently discard undefined resamples.
            return None
        estimates.append(number(estimate))
    estimates.sort()

    def percentile(q):
        pos = q * (samples - 1)
        i = int(pos)
        return estimates[i] * (1 - (pos - i)) + estimates[i + 1] * (pos - i)

    return percentile(.025), percentile(.975)


def process_metrics(records):
    """One row per task. Recurrence counts error rows repeating any prior code."""
    n = valid = passed = lucky = holds = failures = repeats = 0
    seen = set()
    for row in records:
        n += 1
        if row.get("parse_ok") is False:
            continue
        valid += 1
        passed += row["evidence_ok"]
        lucky += row["direction_hit"] and not row["evidence_ok"]
        holds += row["gate_status"] == "semantic_hold"
        errors = set(row["evidence_errors"])
        if errors:
            failures += 1
            repeats += bool(seen & errors)
            seen.update(errors)
    return dict(n=n, parsed=valid, coverage=_rate(valid, n), parse_failures=n - valid,
                parse_failure_rate=_rate(n - valid, n), evidence_compliance_rate=_rate(passed, n),
                lucky_hit_rate=_rate(lucky, n),
                semantic_hold_rate=_rate(holds, n), error_rows=failures, repeated_rows=repeats,
                error_recurrence_rate=_rate(repeats, failures))


def market_regime(benchmark_return, threshold=.02):
    if number(threshold) <= 0:
        raise ValueError("threshold must be positive")
    if number(benchmark_return) >= threshold:
        return "bull"
    return "bear" if benchmark_return <= -threshold else "sideways"


def evaluate(records):
    """Score settled audit rows. Parse failures earn no hits and lack numeric predictions."""
    rows = list(records)
    valid = [r for r in rows if r.get("parse_ok") is not False]
    scores = [r["rank_score"] for r in valid]
    changes = [round(number(r["realized_return"]), 10) for r in valid]
    probabilities = [r["prob_up"] for r in valid]
    labels = [int(r > 0) for r in changes]
    return dict(**process_metrics(rows),
                direction_accuracy=_rate(sum(r["direction_hit"] for r in valid), len(rows)),
                ic=pearson_ic(scores, changes), rank_ic=spearman_rank_ic(scores, changes),
                brier_score=brier_score(probabilities, labels), ece=ece(probabilities, labels))


def regime_metrics(records, threshold=.02):
    groups = {name: [] for name in ("bull", "bear", "sideways")}
    for row in records:
        groups[market_regime(row["benchmark_return"], threshold)].append(row)
    return {name: evaluate(rows) for name, rows in groups.items()}
