"""Offline pairing checks with synthetic context and outcomes."""
from copy import deepcopy
import json

import pytest

from scripts import private_compare_qwen as c
from tests.test_qwen_pilot import dataset, offline, response, reply, user


@pytest.fixture
def legacy(dataset, monkeypatch):
    tasks, bars = dataset
    def forbid(*args, **kwargs):
        pytest.fail("read from rolling news")
    monkeypatch.setattr(c.p, "get_news", forbid)
    frozen = (c.MODE, [[dict(available_at=t.target["as_of"], summary="example")] for t in tasks])
    agent = c.p.PilotAgent(transport=lambda _, payload, timeout: response(payload))
    old = c.p.run_pilot(tasks, bars, agent, frozen_news=frozen)
    old["settings"] = dict(model=c.llm.MODEL, limit=16, anonymize=True, token_limits=list(c.p.LIMITS),
                           rates_per_million=list(c.p.RATE), timeout=c.p.DEFAULT_TIMEOUT)
    return old


def enum_reply(url, payload, timeout):
    r = response(payload)
    if "Learn_1" in user(payload):
        return r
    body = json.loads(r["choices"][0]["message"]["content"])
    body.pop("semantic_flags")
    return reply(dict(body, uncertainty_notes=["risk"], semantic_conflicts=[]))


def test_legacy_reconstruction_and_paired_run(legacy, dataset):
    frozen, checks = c.preflight(legacy, *dataset)
    assert checks["legacy_requests"] == 25 and checks["action_differences"] == 0
    agent = c.PairedAgent(legacy, c.CAP, None, enum_reply)
    run = c.p.run_pilot(*dataset, agent, frozen_news=frozen, finish_parent=True)
    assert len(agent.sent) == 25 and all(t["parse_ok"] for t in agent.traces)
    assert run["summary_sanitized"]["decision"] == "accept"


def test_parent_completes_if_skill_is_malformed(legacy, dataset):
    frozen, _ = c.preflight(legacy, *dataset)

    def bad_critic(url, payload, timeout):
        if "Learn_1" in user(payload):
            return reply({})
        return enum_reply(url, payload, timeout)

    agent = c.PairedAgent(legacy, c.CAP, None, bad_critic)
    run = c.p.run_pilot(*dataset, agent, frozen_news=frozen, finish_parent=True)
    assert len(agent.sent) == 17 and run["trajectory"] is None
    assert run["summary_sanitized"]["decision"] == "rollback"
    assert run["summary_sanitized"]["reason"] == "invalid_skill"
    assert run["summary_sanitized"]["metrics"]["Val_1_v0"]["n"] == 8


@pytest.mark.parametrize("tamper", ["future", "old", "extra", "label", "identity", "prompt", "hash", "skill"])
def test_drift_refused(legacy, dataset, tamper):
    d = legacy["details"][0]
    item = d["news"][0]
    if tamper in ("future", "old"):
        item["available_at"] = ("2026-12-01" if tamper == "future" else "2026-01-01") + "T18:00:00+08:00"
    if tamper == "extra":
        item["hint"] = "leak"
    if tamper == "label":
        d["outcome"]["close_h"] += 1
    if tamper == "identity":
        item["summary"] = next(iter(c.p.PEERS))
    if tamper == "prompt":
        legacy["exchanges"][0]["request"]["temperature"] = 1
    if tamper == "hash":
        legacy["exchanges"][5]["trace"]["prompt_sha256"] = "bad"
    if tamper == "skill":
        legacy["proposal"]["rule_text"] += "!"
    with pytest.raises(ValueError):
        c.preflight(legacy, *dataset)


def test_no_unapproved_outgoing_data(legacy):
    base = legacy["exchanges"][0]["request"]
    candidate = deepcopy(base)
    candidate["messages"][0]["content"] = c.llm.SYSTEM_ENUM
    for key in ["outcome", "active_skill", "side_channel"]:
        candidate["messages"][1]["content"] = c.llm._json(dict(
            user(base), instruction=c.p.FORECAST_TASK_ENUM, **{key: True}))
        with pytest.raises(ValueError, match="context"):
            c.check_payload(candidate, base)


def test_shifted_reference_rejected(legacy, dataset):
    legacy["exchanges"][9]["version"] = 1
    with pytest.raises(ValueError, match="stage"):
        c.preflight(legacy, *dataset)


def test_oversized_redaction_keeps_parent(legacy, dataset):
    frozen, _ = c.preflight(legacy, *dataset)

    def oversized(url, payload, timeout):
        if "Learn_1" in user(payload):
            from tests.test_qwen_pilot import SKILL
            return reply(dict(SKILL, rule_text="查"*114 + next(iter(c.p.PEERS))[:6]))
        return enum_reply(url, payload, timeout)

    agent = c.PairedAgent(legacy, c.CAP, None, oversized)
    run = c.p.run_pilot(*dataset, agent, frozen_news=frozen, finish_parent=True)
    assert len(agent.sent) == 17 and run["proposal"] is None
    assert run["summary_sanitized"]["reason"] == "invalid_skill"
    assert run["summary_sanitized"]["metrics"]["Val_1_v0"]["n"] == 8


def test_guard_precedes_reservation(legacy, dataset):
    frozen, _ = c.preflight(legacy, *dataset)
    ledger = []
    agent = c.PairedAgent(legacy, c.CAP, ledger.append, enum_reply)
    run = c.p.run_pilot(*dataset, agent, frozen_news=(c.MODE, [[]] * 16))
    assert not ledger and not agent.sent and agent.spent_rmb == 0
    assert run["summary_sanitized"]["reason"] == "context_mismatch"
    assert agent.traces[0]["estimated_cost_rmb"] == 0
