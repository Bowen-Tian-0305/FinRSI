"""Evidence is reviewed at the forecast clock. Only settlement adds a quadrant."""
from math import isclose

from .pit_guard import code, feedback, instant, number, visible_history


def assess(rows, forecast, buffer_seconds=0, tolerance=1e-8):
    if number(tolerance) < 0:
        raise ValueError("negative tolerance")
    cutoff = forecast["as_of"]
    symbol = code(forecast["symbol"])
    claim = forecast["claim"]
    citation = code(claim["citation"])
    value = number(claim.get("value"))
    flags = forecast.get("semantic_flags", [])
    if not isinstance(flags, list) or not all(isinstance(x, str) and x.strip() for x in flags):
        raise ValueError("invalid semantic flags")
    history = visible_history(rows, cutoff, buffer_seconds)
    fact = next((r for r in history if r["id"] == citation), None)
    errors = []
    if fact is None:
        errors.append("not_yet_available" if any(r["id"] == citation for r in rows)
                      else "unknown_citation")
    else:
        if fact["symbol"] != symbol:
            errors.append("wrong_symbol")
        for key in ("metric", "basis", "period_end"):
            if fact[key] != claim.get(key):
                errors.append("wrong_period" if key == "period_end" else "wrong_" + key)
        if not isclose(value, fact["value"], rel_tol=0, abs_tol=tolerance):
            errors.append("wrong_value")
        identity = ("symbol", "metric", "basis", "period_end")
        if any(all(other[k] == fact[k] for k in identity)
               and instant(other["release_bound"]) > instant(fact["release_bound"])
               for other in history):
            errors.append("superseded")
    status = "deterministic_reject" if errors else "semantic_hold" if flags else "pass"
    return dict(gate_status=status, evidence_errors=errors, semantic_flags=list(flags),
                evidence_ok=status == "pass")


def audit(rows, forecast, outcome, now, buffer_seconds=0, tolerance=1e-8):
    review = assess(rows, forecast, buffer_seconds, tolerance)
    return settle_review(forecast, review, outcome, now)


def settle_review(forecast, review, outcome, now):
    """Apply the same settlement policy to single and aggregated claim reviews."""
    predicted = forecast["direction"]
    if predicted not in ("up", "down", "flat"):
        raise ValueError("invalid direction")
    change = feedback(forecast, outcome, now)
    actual = "up" if change > 0 else "down" if change < 0 else "flat"
    hit = predicted == actual
    if review["evidence_ok"]:
        quadrant = "verified_hit" if hit else "verified_miss"
        action = "validate_positive_candidate" if hit else "review_calibration"
    else:
        quadrant = "lucky_hit" if hit else "unverified_miss"
        action = "manual_review" if review["semantic_flags"] else "correct_evidence"
    return dict(**review, quadrant=quadrant, direction_hit=hit,
                allow_positive_memory=review["evidence_ok"] and hit,
                recommended_action=action, predicted=predicted, actual=actual,
                realized_return=change)
