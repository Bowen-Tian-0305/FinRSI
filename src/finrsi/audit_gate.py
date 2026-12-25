"""Evidence is reviewed at the forecast clock. Only settlement adds a quadrant."""
from math import isclose

from .pit_guard import code, feedback, instant, number, visible_history


CONFLICT_CODES = ("ambiguous_issuer", "conflicting_basis", "unverified_event_stage", "unlinked_claim")


def semantic_fields(data):
    """Validate structure separately from taxonomy. Unknown codes still reach review."""
    flags = data.get("semantic_flags", [])
    notes = data.get("uncertainty_notes", [])
    conflicts = data.get("semantic_conflicts", [])
    for values in (flags, notes):
        if not isinstance(values, list) or not all(isinstance(x, str) and x.strip() for x in values):
            raise ValueError("invalid semantic text")
    if not isinstance(conflicts, list):
        raise ValueError("invalid semantic conflicts")
    for item in conflicts:
        if (not isinstance(item, dict) or set(item) != {"code", "citation", "reason"}
                or not all(isinstance(x, str) and x.strip() for x in item.values())):
            raise ValueError("invalid conflict binding")
        code(item["citation"])
    return dict(semantic_flags=list(flags), uncertainty_notes=list(notes),
                semantic_conflicts=[dict(c) for c in conflicts])


def external_conflicts(items):
    """Accept upstream codes or structured observations, never model prose."""
    if not isinstance(items, list):
        raise ValueError("invalid context conflicts")
    result = []
    for item in items:
        if isinstance(item, str):
            item = {"code": item}
        if not isinstance(item, dict) or not item.keys() <= {"code", "citation", "reason"}:
            raise ValueError("invalid context conflict")
        code(item.get("code"))
        if "citation" in item:
            code(item["citation"])
        if "reason" in item and not (isinstance(item["reason"], str) and item["reason"].strip()):
            raise ValueError("invalid context reason")
        result.append(dict(item))
    return result


def _context_conflicts(history, forecast):
    symbol = code(forecast["symbol"])
    conflicts = external_conflicts(forecast.get("context_conflicts", []))
    bases = {}
    for fact in history:
        if fact["symbol"] == symbol:
            key = fact["metric"], fact["period_end"]
            bases.setdefault(key, set()).add(fact["basis"])
    for (metric, period), values in sorted(bases.items()):
        if len(values) > 1:
            conflicts.append(dict(code="conflicting_basis", metric=metric, period_end=period,
                                  bases=sorted(values)))
    return conflicts


def detect_context_conflicts(rows, forecast, buffer_seconds=0):
    """Inspect only target facts visible at the cutoff and trusted task annotations."""
    return _context_conflicts(visible_history(rows, forecast["as_of"], buffer_seconds), forecast)


def assess(rows, forecast, buffer_seconds=0, tolerance=1e-8):
    if number(tolerance) < 0:
        raise ValueError("negative tolerance")
    cutoff = forecast["as_of"]
    symbol = code(forecast["symbol"])
    claim = forecast["claim"]
    citation = code(claim["citation"])
    value = number(claim.get("value"))
    decoupled = "context_conflicts" in forecast or forecast.get("schema_mode") == "v3_decoupled"
    semantics = semantic_fields({"uncertainty_notes": forecast.get("uncertainty_notes", [])}
                                if decoupled else forecast)
    flags = semantics["semantic_flags"]
    conflicts = semantics["semantic_conflicts"]
    citations = {c["citation"] for c in forecast.get("claims", [claim])}
    if any(c["code"] not in CONFLICT_CODES for c in conflicts):
        flags.append("unknown_conflict_code")
    if any(c["citation"] not in citations for c in conflicts):
        flags.append("unbound_conflict_citation")
    rows = list(rows)
    history = visible_history(rows, cutoff, buffer_seconds)
    if decoupled:
        conflicts = semantics["context_conflicts"] = _context_conflicts(history, forecast)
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
    status = "deterministic_reject" if errors else "semantic_hold" if flags or conflicts else "pass"
    return dict(gate_status=status, evidence_errors=errors, **semantics,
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
        action = "manual_review" if review["gate_status"] == "semantic_hold" else "correct_evidence"
    return dict(**review, quadrant=quadrant, direction_hit=hit,
                allow_positive_memory=review["evidence_ok"] and hit,
                recommended_action=action, predicted=predicted, actual=actual,
                realized_return=change)
