"""No network, external processes or private data."""
from copy import deepcopy
import json

import pytest

from scripts import private_review_qwen as review
from tests.test_paired_qwen import c, dataset, enum_reply, legacy, offline


def make_run(legacy, dataset, reply=enum_reply):
    frozen, _ = c.preflight(legacy, *dataset)
    agent = c.PairedAgent(legacy, c.CAP, None, reply)
    run = c.p.run_pilot(*dataset, agent, frozen_news=frozen, finish_parent=True)
    run["settings"] = dict(legacy["settings"], cap_rmb=c.CAP, prompt_version="v2_enum")
    return run


def test_full_synthetic_comparison_and_masking(legacy, dataset):
    legacy["settings"]["snapshot"] = "snapshot_demo"
    run = make_run(legacy, dataset)
    frozen, _ = c.preflight(legacy, *dataset)
    assert review.verify_new(legacy, run, *dataset, frozen) == 25
    report, blind, key = review.analyze(legacy, *dataset, run)
    assert report["same_skill"] and report["review"]["adjudicated"] == 0
    assert report["paired"]["Learn_1"]["common_parsed"] == 8
    assert len(blind) == 24 and sum(map(len, key.values())) == 48
    text = json.dumps(blind) + review.worksheet(blind)
    for leak in ["trace", "news", "actual", "outcome", "direction", "version", "policy",
                 "prob_up", "return", "v1_legacy", "v2_enum", "skill", "semantic", "evidence_ok"]:
        assert leak not in text
    assert all(b["verdict"] is None and b["item"] in key for b in blind)
    assert review.describe_run(run)["validation"]["common_parsed"] == 8
    assert review.describe_run(run)["validation"]["transitions"] == {"deterministic_reject->pass": 8}


def test_perturbations_do_not_touch_original(legacy):
    before = deepcopy(legacy)
    checks = review.perturbation_check(legacy)
    assert sum(checks.values()) == 192 and legacy == before


def test_common_sample_brier_and_coverage(legacy, dataset):
    legacy["settings"]["snapshot"] = "snapshot_demo"

    def invalid_once(url, payload, timeout):
        if json.loads(payload["messages"][1]["content"]).get("as_of") == dataset[0][1].target["as_of"]:
            from tests.test_qwen_pilot import reply
            return reply({})
        return enum_reply(url, payload, timeout)

    run = make_run(legacy, dataset, invalid_once)
    frozen, _ = c.preflight(legacy, *dataset)
    assert review.verify_new(legacy, run, *dataset, frozen) == 25
    left, right = [review.groups(r)["Learn_1"] for r in [legacy, run]]
    comp = review.paired(left, right)
    assert comp["n"] == 8 and comp["common_parsed"] == 7
    assert comp["common_brier"] == pytest.approx([.09, .09])
    assert review.describe(right)["parse_failures"] == 1
    run["details"][2]["news"] = []
    with pytest.raises(ValueError, match="result drift"):
        review.verify_new(legacy, run, *dataset, frozen)


def test_structural_sensitivity_never_changes_gate(legacy):
    original = deepcopy(legacy)
    # All candidate claims are independently held. Parent has hard errors only.
    for d in legacy["details"][8:]:
        d["attempts"][1]["settled"].update(gate_status="semantic_hold", evidence_ok=False)
    hypothetical = deepcopy(legacy)
    result = review.citation_sensitivity(legacy)
    assert result["assignments"] == 256 and result["accepting_assignments"] == 255
    assert result["required_passes"] == 0 and not result["required_are_gains"]
    assert legacy == hypothetical and original != legacy
