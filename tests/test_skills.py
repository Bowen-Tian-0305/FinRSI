"""Synthetic contract tests for the closed operator library."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from hashlib import sha256
import json
import os
import subprocess
import sys

import pytest

from finrsi import audit_gate, llm_agent as llm, pit_guard as pit, rsi_contracts as rsi
from finrsi.skills import (apply_post_skills, apply_pre_skills, is_executable_skill,
                           parse_skill, propose_executable_skill as propose)

SAME, LATEST = "op:filter_same_issuer", "op:filter_latest_vintage"
ALIGN = "op:align_direction_prob"
SHRINK, CAP = "op:shrink_confidence:alpha=", "op:cap_confidence:max_dev="
TARGET = dict(symbol="A", as_of="2026-04-20T18:00:00+08:00", horizon_sessions=5)
FACT = dict(symbol="A", metric="m", basis="quarter", value=1, period_end="2026-03-31")


@pytest.mark.parametrize("key", [SAME, LATEST, ALIGN, SHRINK+"0.5", CAP+"0.25", SHRINK+"1e-07"])
def test_frozen_canonical_roundtrip(key):
    spec = parse_skill(key)
    assert is_executable_skill(key) and spec.skill_id == key and parse_skill(spec.skill_id) == spec
    assert rsi.Policy(skills=(key,)).enabled(spec.skill_id)
    assert spec.sha256 == sha256(llm._json(asdict(spec)).encode()).hexdigest()
    assert parse_skill(SHRINK+"0.500").skill_id == SHRINK+"0.5"
    with pytest.raises(FrozenInstanceError):
        spec.skill_id = "other"


@pytest.mark.parametrize("key", [None, True, "", "abc", "op:eval", SAME+":", ALIGN+":a=1",
                                 SHRINK, SHRINK+"True", SHRINK+"false", SHRINK+"NaN",
                                 SHRINK+"inf", SHRINK+"1e999", SHRINK+"1", SHRINK+"0",
                                 SHRINK+"0.5:alpha=0.1", CAP+"0.5", CAP+"-0.2", CAP+"0.1 ",
                                 "op:cap_confidence:alpha=0.1", CAP+"0.1;print(1)"])
def test_malformed_ids(key):
    assert not is_executable_skill(key)
    for fn in (parse_skill, lambda k: apply_pre_skills({}, [], [k]),
               lambda k: apply_post_skills({}, [k])):
        with pytest.raises(ValueError):
            fn(key)


def test_legacy_labels_opt_in_only():
    assert apply_pre_skills({}, [], ["legacy"], strict=False) == []
    assert apply_post_skills({}, ["legacy"], strict=False) == {}
    with pytest.raises(ValueError):
        apply_pre_skills({}, [], ["op:bad"], strict=False)
    with pytest.raises(ValueError):
        apply_post_skills({}, [CAP+"inf"], strict=False)


def test_prompt_filtering_preserves_ties_and_raw_audit():
    rows = [dict(FACT, id="old", pub_date="2026-04-01"),
            dict(FACT, id="peer", symbol="B", pub_date="2026-04-01"),
            dict(FACT, id="new", pub_date="2026-04-03", value=3),
            dict(FACT, id="tie", pub_date="2026-04-03", value=3),
            dict(FACT, id="other", pub_date="2026-04-01", basis="ytd")]
    original = deepcopy(rows)
    for source in (rows, pit.visible_history(rows, TARGET["as_of"])):
        filtered = apply_pre_skills(TARGET, source, [LATEST, SAME])
        assert {r["id"] for r in filtered} == {"new", "tie", "other"}
        assert all(a is not b for a in source for b in filtered)
        assert len(apply_pre_skills(TARGET, source, [LATEST])) == 4
        assert apply_pre_skills(dict(symbol="Z"), source, [SAME]) == []
    assert rows == original
    for citation, error in (("old", "superseded"), ("peer", "wrong_symbol")):
        assert audit_gate.assess(rows, dict(TARGET, claim=dict(FACT, citation=citation)))["evidence_errors"] == [error]


@pytest.mark.parametrize("direction,p,expected", [
    ("up", .2, .5), ("down", .8, .5), ("flat", .6, .5), ("up", .9, .9), ("down", .4, .4)])
def test_schema_and_only_probability_changes(direction, p, expected):
    data = dict(direction=direction, prob_up=p, rank_score=.51, claims=[dict(FACT, citation="a")],
                counter_evidence="risk", falsification_condition="revision", uncertainty_notes=["note"])
    original = dict(TARGET, **deepcopy(data))
    forecast = dict(TARGET, **data)
    result = apply_post_skills(forecast, [SAME, ALIGN])
    assert forecast == original and result is not forecast and result == dict(original, prob_up=expected)
    parsed = llm.parse_prediction(json.dumps({k: result[k] for k in data}), "v3_decoupled")
    assert parsed == dict(data, prob_up=expected)
    assert apply_post_skills({"prob_up": .99}, [CAP+"0.2", SHRINK+"0.5"])["prob_up"] == .6
    assert apply_post_skills({"prob_up": 0}, [SHRINK+"0.5", CAP+"0.2"])["prob_up"] == .3


def verified(change=-.01, **kwargs):
    return dict(dict(predicted="up", prob_up=.9, evidence_ok=True, gate_status="pass",
                     realized_return=change, parse_ok=True), **kwargs)


def test_hygiene_precedes_alignment_then_grid_no_stacking():
    rows = [verified(prob_up=.1)] + [verified() for _ in range(5)]
    rows.extend([dict(quadrant="unverified_miss", evidence_errors=["superseded"]),
                 dict(quadrant="lucky_hit", evidence_errors=["wrong_symbol"])])
    active = []
    for skill, trigger in ((SAME, "wrong_symbol"), (LATEST, "superseded"),
                           (ALIGN, "prob_direction_mismatch"), (SHRINK+"0.25", "overconfident_calibration")):
        spec = propose(rows, active)
        assert spec.skill_id == skill and spec.trigger == trigger
        active.append(skill)
    assert propose(rows, active) is None
    active[-1] = SHRINK+"0.85"
    spec = propose(rows, active)
    assert spec.skill_id == CAP+"0.15" and spec.trigger == "extreme_confidence_calibration"
    assert propose(rows, [*active, spec.skill_id]) is None


@pytest.mark.parametrize("bad", [dict(gate_status="deterministic_reject"), dict(quadrant="lucky_hit"),
                                  dict(gate_status="semantic_hold"), dict(evidence_ok=False),
                                  dict(parse_ok=False), dict(parse_ok=1), dict(evidence_ok=1),
                                  dict(prob_up=True), dict(prob_up=float("nan")), dict(realized_return=None)])
def test_unverified_never_changes_proposal(bad):
    rows = [verified(.01)] * 3 + [verified()] * 2
    noise = [verified(.01, **bad) for _ in range(10)]
    assert propose(rows + noise) == propose(rows)
    assert propose(rows[:3] + noise) is None
    assert propose([dict(r, predicted="down") for r in noise]) is None


def test_threshold_positive_label_and_active_alignment():
    rows = [verified(1e-12, parse_ok=True) for _ in range(4)]
    del rows[0]["parse_ok"]
    assert propose(rows).skill_id == SHRINK+"0.25"
    assert propose(rows, min_brier_gain=.5) is None
    assert propose([verified(predicted="down")] * 4, [ALIGN]) is None
    assert propose([verified(.1)] * 4) is None


def test_joint_verdict_and_legacy_modes():
    before = dict(n=8, evidence=7, hits=5, lucky=1)
    base = dict(before, brier=.24)
    for missing in (before, dict(before, brier=None)):
        assert rsi.verdict(missing, base, "joint") == "no_strict_gain"
        assert rsi.verdict(base, missing, "joint") == "no_strict_gain"
    for changes, expected in [
        (dict(brier=.23), "improved"), (dict(brier=.22), "improved"), (dict(brier=.231), "no_strict_gain"),
        (dict(brier=.25), "brier_regressed"), (dict(brier=.24+1e-13), "no_strict_gain"),
        (dict(brier=.5, hits=6), "improved"), (dict(brier=.5, evidence=8), "improved"),
        (dict(brier=.02, evidence=6, hits=4), "evidence_regressed"),
        (dict(brier=.02, hits=4), "hits_regressed"), (dict(brier=.02, lucky=2), "lucky_increased")]:
        after = dict(base, **changes)
        assert rsi.verdict(base, after, "joint") == expected
        assert rsi.improves(base, after) == (expected == "improved")
    assert not rsi.improves(base, dict(base, brier=.22), min_brier_gain=.03)
    assert rsi.verdict(base, dict(base, brier=.22), "market") == "no_hit_gain"
    assert rsi.verdict(base, dict(base, brier=.22), "evidence") == "no_evidence_gain"
    for invalid in (True, float("inf"), float("nan"), ".22"):
        with pytest.raises(ValueError):
            rsi.verdict(base, dict(base, brier=invalid), "joint")


def test_skill_demo_cli():
    output = subprocess.check_output([sys.executable, "-m", "finrsi.cli", "skill-demo"],
                                     env=dict(os.environ, PYTHONPATH="src"))
    result = json.loads(output)
    assert result["raw_audit"] == dict(peer=["wrong_symbol"], old=["superseded"])
    fit = result["calibration"]
    assert fit["excluded"] == "lucky_hit" and fit["skill_id"] == fit["verified_only_skill_id"]
    valid = result["validation"]
    assert valid["decision"] == "accept"
    assert all(valid["after"][k] < valid["before"][k] for k in ("brier", "ece"))
    bad = result["mismatched_validation"]
    assert (bad["decision"], bad["reason"]) == ("rollback", "brier_regressed")
