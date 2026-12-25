"""Closed, deterministic prompt filters and probability transforms for Policy.skills."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
from typing import Iterable, Literal

from . import metrics, pit_guard as pit
from .rsi_contracts import brier_gain


@dataclass(frozen=True)
class SkillSpec:
    skill_id: str
    kind: Literal["pre_context", "post_forecast"]
    operator: str
    params: tuple[tuple[str, float | int | str], ...]
    trigger: str
    description: str

    @property
    def sha256(self) -> str:
        data = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
        return sha256(data.encode()).hexdigest()


# operator -> stage, trigger, description, parameter name, exclusive upper bound
_LIBRARY = {
    "filter_same_issuer": ("pre_context", "wrong_symbol", "Keep target facts only.", None, None),
    "filter_latest_vintage": ("pre_context", "superseded", "Keep latest visible releases.", None, None),
    "align_direction_prob": ("post_forecast", "prob_direction_mismatch",
                             "Neutralize contradictory probabilities.", None, None),
    "shrink_confidence": ("post_forecast", "overconfident_calibration",
                          "Shrink probabilities toward 0.5.", "alpha", 1),
    "cap_confidence": ("post_forecast", "extreme_confidence_calibration",
                       "Bound deviation from 0.5.", "max_dev", .5),
}


def parse_skill(skill_id: str) -> SkillSpec:
    if not isinstance(skill_id, str):
        raise ValueError("expected skill id")
    prefix, sep, body = skill_id.partition(":")
    op, separator, arg = body.partition(":")
    if prefix != "op" or not sep or op not in _LIBRARY:
        raise ValueError("unknown skill")
    stage, trigger, description, key, bound = _LIBRARY[op]
    canonical = "op:" + op
    params = ()
    if key:
        name, _, raw = arg.partition("=")
        if name != key or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", raw):
            raise ValueError("invalid skill parameter")
        value = pit.number(float(raw))
        if not 0 < value < bound:
            raise ValueError("skill parameter out of range")
        canonical += f":{key}={value}"
        params = ((key, value),)
    elif separator:
        raise ValueError("unexpected skill parameter")
    return SkillSpec(canonical, stage, op, params, trigger, description)


def is_executable_skill(skill_id: str) -> bool:
    try:
        parse_skill(skill_id)
        return True
    except ValueError:
        return False


def _specs(ids, strict):
    for item in ids:
        if not strict and isinstance(item, str) and not item.startswith("op:"):
            continue
        yield parse_skill(item)


def _latest(target, rows):
    missing = [row for row in rows if "release_bound" not in row]
    history = pit.visible_history(missing, target["as_of"]) if missing else []
    bounds = {r["id"]: r["release_bound"] for r in history}
    stamped, latest = [], {}
    for row in rows:
        if "release_bound" not in row and row["id"] not in bounds:
            continue
        stamp = pit.instant(row["release_bound"] if "release_bound" in row else bounds[row["id"]])
        key = tuple(row[k] for k in ("symbol", "metric", "basis", "period_end"))
        latest[key] = max(latest.get(key, stamp), stamp)
        stamped.append((row, key, stamp))
    return [row for row, key, stamp in stamped if stamp == latest[key]]


def apply_pre_skills(target: dict, visible_rows: Iterable[dict], skill_ids: Iterable[str],
                     *, strict: bool = True) -> list[dict]:
    """Build the prompt view only. Keep the original rows for audit."""
    rows = [dict(row) for row in visible_rows]
    for spec in _specs(skill_ids, strict):
        if spec.operator == "filter_same_issuer":
            rows = [row for row in rows if row["symbol"] == target["symbol"]]
        elif spec.operator == "filter_latest_vintage":
            rows = _latest(target, rows)
    return rows


def _aligned(direction, p):
    if direction == "flat" or (direction == "up" and p < .5) or (direction == "down" and p > .5):
        return .5
    return p


def apply_post_skills(forecast: dict, skill_ids: Iterable[str], *, strict: bool = True) -> dict:
    result = dict(forecast)
    for spec in _specs(skill_ids, strict):
        if spec.kind != "post_forecast":
            continue
        p = pit.number(result["prob_up"])
        if spec.operator == "align_direction_prob":
            p = _aligned(result["direction"], p)
        elif spec.operator == "shrink_confidence":
            alpha = dict(spec.params)["alpha"]
            p = min(1., max(0., round(.5 + alpha * (p - .5), 10)))
        elif spec.operator == "cap_confidence":
            dev = dict(spec.params)["max_dev"]
            p = round(min(.5 + dev, max(.5 - dev, p)), 10)
        result["prob_up"] = p
    return result


def _verified(record):
    if (record.get("parse_ok", True) is not True or record.get("evidence_ok") is not True
            or record.get("gate_status") != "pass" or record.get("evidence_errors")
            or record.get("quadrant") not in (None, "verified_hit", "verified_miss")):
        return False
    try:
        pit.number(record.get("realized_return"))
        return 0 <= pit.number(record.get("prob_up")) <= 1
    except (ValueError, OverflowError):
        return False


def propose_executable_skill(learn_records: Iterable[dict], active_skills: Iterable[str] = (),
                             *, min_brier_gain: float = .01) -> SkillSpec | None:
    """Supply one settled Learn block with original (pre-calibration) probabilities."""
    active = tuple(active_skills)
    used = {spec.operator for spec in _specs(active, True)}
    records = list(learn_records)
    errors = {e for r in records for e in r.get("evidence_errors", ())}
    for op in ("filter_same_issuer", "filter_latest_vintage"):
        spec = parse_skill("op:" + op)
        if spec.trigger in errors and op not in used:
            return spec

    forecasts, labels = [], []
    for row in records:
        if not _verified(row):
            continue
        current = apply_post_skills(dict(direction=row.get("predicted"), prob_up=row["prob_up"]), active)
        p = current["prob_up"]
        if "align_direction_prob" not in used and _aligned(current["direction"], p) != p:
            return parse_skill("op:align_direction_prob")
        forecasts.append(current)
        labels.append(int(round(row["realized_return"], 10) > 0))
    if len(labels) < 4:
        return None

    baseline = metrics.brier_score([f["prob_up"] for f in forecasts], labels)
    for op, grid in (("shrink_confidence", (.25, .4, .5, .6, .75, .85)),
                     ("cap_confidence", (.15, .2, .25, .3))):
        if op in used:
            continue
        # Descending grid and stable min prefer the gentler transform on ties.
        candidates = []
        for value in reversed(grid):
            spec = parse_skill(f"op:{op}:{_LIBRARY[op][3]}={value}")
            probs = [apply_post_skills(f, (spec.skill_id,))["prob_up"] for f in forecasts]
            candidates.append((metrics.brier_score(probs, labels), spec))
        score, best = min(candidates, key=lambda pair: pair[0])
        if brier_gain(baseline, score, min_brier_gain):
            return best
    return None
