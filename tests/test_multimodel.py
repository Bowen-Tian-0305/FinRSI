"""Synthetic paired forecasts. No credentials, external service or archived inputs."""
import json
from decimal import Decimal

import pytest

from scripts import private_run_multimodel as multi
from tests.test_paired_qwen import legacy
from tests.test_qwen_pilot import dataset, offline, reply, response, user


def send(url, payload, timeout):
    assert timeout == 60
    result = response(payload)
    if "Learn_1" in user(payload):
        return result
    assert payload["messages"][0]["content"] == multi.llm.SYSTEM_DECOUPLED
    body = json.loads(result["choices"][0]["message"]["content"])
    del body["semantic_flags"]
    return reply(dict(body, uncertainty_notes=["conflicting_basis"]))


def test_v3_strict_schema_and_external_only(dataset):
    tasks, _ = dataset
    task = tasks[0]
    agent = multi.p.PilotAgent(transport=send, timeout=60, prompt_version=multi.SCHEMA)
    data = agent.predict(task, "test", [], "check")["forecast"]
    assert not {"semantic_flags", "semantic_conflicts"} & data.keys()
    raw = {k: data[k] for k in multi.llm.FIELDS | {"uncertainty_notes"}}
    for key in ("context_conflicts", "semantic_flags", "semantic_conflicts", "extra"):
        with pytest.raises(ValueError):
            multi.llm.parse_prediction(json.dumps(dict(raw, **{key: []})), multi.SCHEMA)
    assert multi.llm.parse_prediction(json.dumps(raw)) == raw
    task.target["context_conflicts"] = ["ambiguous_issuer"]
    result = agent.predict(task, "test", [], "check")
    assert result["review"]["gate_status"] == "semantic_hold"
    assert "context_conflicts" not in user(agent.exchanges[-1]["request"])


def test_three_models_identical_parents_and_sanitized_summary(legacy, dataset, tmp_path):
    frozen, checks = multi.paired.preflight(legacy, *dataset)
    requests, journal = [], []

    def record(url, payload, timeout):
        if "facts" in user(payload) and "active_skill" not in user(payload):
            requests.append(payload["messages"])
        return send(url, payload, timeout)

    plan = multi.plan_for(legacy, dict(checks, news=76), multi.MODELS, 60, 10)
    result = multi.run_models(legacy, *dataset, frozen, plan, tmp_path, 10, journal.append, record)
    assert result["complete"] and requests[:16] == requests[16:32] == requests[32:]
    assert journal[-1] == Decimal(".9") and journal[26] == Decimal(".668640")
    assert [s["model"] for s in result["results"]] == list(multi.MODELS)
    for s in result["results"]:
        assert s["calls"] == 25 and s["decision"] == "accept"
        assert s["metrics"]["Learn_1"]["deterministic_errors"] == 8
        assert s["metrics"]["Val_1_v0"]["lucky_hit"] == 8
        assert s["metrics"]["Val_1_v1"]["evidence_ok"] == 8
        assert s["totals"]["input_tokens"] == 5000
    summary = (tmp_path / "summary_multimodel_sanitized.json").read_text()
    assert json.loads(summary) == result
    for term in ("private", "example", "BANK_01", "claim", "rule_text", "as_of", "reasoning_content"):
        assert term not in summary


@pytest.mark.parametrize("fault", ["timeout", "budget", "drift"])
def test_fail_closed(fault, legacy, dataset, tmp_path):
    frozen, _ = multi.paired.preflight(legacy, *dataset)
    if fault == "drift":
        frozen[1][0] = []
    journal = []

    def transport(*args):
        if fault == "timeout":
            raise TimeoutError
        return send(*args)

    result = multi.run_models(legacy, *dataset, frozen, dict(models=multi.MODELS[:1], timeout=60),
                              tmp_path, .37, journal.append, transport)
    row = result["results"][0]
    assert not result["complete"] and row["decision"] == "rollback"
    assert row["reason"] == dict(timeout="transport_error", budget="budget_exceeded",
                                 drift="context_mismatch")[fault]
    assert journal[-1] == Decimal(dict(timeout=".36864", budget=".012", drift="0")[fault])


@pytest.mark.parametrize("args", [["--live"], ["--budget-cap", "11"], ["--timeout", "nan"],
                                  ["--models", *multi.MODELS[:1], *multi.MODELS[:1]],
                                  ["--expect-sha256", "x"]])
def test_invalid_invocation_rejected_before_archive(args, monkeypatch):
    monkeypatch.setattr(multi.paired, "archive", lambda _: pytest.fail("archive touched"))
    assert multi.main(args) == 1


def test_changed_archive_rejected_even_offline(monkeypatch):
    monkeypatch.setattr(multi.paired, "archive", lambda _: ({}, "changed"))
    assert multi.main([]) == 1


def test_real_journal_isolated_and_cumulative_on_restart(legacy, dataset, tmp_path, monkeypatch):
    from scripts import private_collect_snapshot as capture
    monkeypatch.setattr(capture, "PRIVATE", tmp_path)
    frozen, _ = multi.paired.preflight(legacy, *dataset)
    plan = dict(models=multi.MODELS, timeout=60)
    for i in range(2):
        destination = tmp_path / str(i)
        destination.mkdir()
        with multi.p.shared_budget(10, namespace=multi.NAMESPACE) as (cap, checkpoint):
            if i == 0:
                assert cap == 10
                checkpoint(Decimal("9.32"))
                continue
            assert cap == .68
            summary = multi.run_models(legacy, *dataset, frozen, plan, destination, cap, checkpoint, send)
    assert not summary["complete"] and summary["results"][1]["reason"] == "budget_exceeded"
    assert [s["calls"] for s in summary["results"]] == [25, 1]
    log = (tmp_path / multi.NAMESPACE / "budget.log").read_text().splitlines()
    assert max(map(int, log)) <= 10_000_000 and int(log[-1]) == 9_632_000
    assert not (tmp_path / multi.p.PRIVATE.name).exists()


def test_completed_gate_rollback_is_distinct_from_interruption(legacy, dataset, tmp_path):
    frozen, _ = multi.paired.preflight(legacy, *dataset)

    def unchanged(url, payload, timeout):
        if "active_skill" in user(payload):
            import copy
            payload = copy.deepcopy(payload)
            body = user(payload)
            del body["active_skill"]
            payload["messages"][1]["content"] = json.dumps(body)
        return send(url, payload, timeout)

    result = multi.run_models(legacy, *dataset, frozen, dict(models=multi.MODELS[:1], timeout=60),
                              tmp_path, 10, lambda _: None, unchanged)
    assert result["complete"] and result["results"][0]["decision"] == "rollback"
    assert result["results"][0]["calls"] == 25
