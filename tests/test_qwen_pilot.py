"""Synthetic calendar, issuer records, psql and model transport. No private fixtures."""
import hashlib
import io
import json
import os
import sys
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from scripts import private_run_qwen_pilot as pilot
from finrsi import llm_agent as llm, pit_guard as pit, rsi_contracts as rsi

BANK, AUTO = pilot.PEERS
SKILL = dict(skill_id="issuer_check", rule_text="引用前逐项核对目标主体，剔除同业行。",
             trigger_error="wrong_symbol", rationale="private rationale")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("external access attempted")

    monkeypatch.setattr("socket.socket.connect", forbid)
    monkeypatch.setattr("subprocess.run", forbid)
    monkeypatch.setattr(llm, "_send", forbid)
    monkeypatch.setattr(pilot, "now", lambda: pit.instant("2026-12-23T12:00:00+08:00"))


def fixture():
    start = date(2026, 3, 23)
    days = [start + timedelta(days=i) for i in range(222) if (start + timedelta(days=i)).weekday() < 5]
    bars = {field: {d: dict.fromkeys(pilot.PEERS, value + i) for i, d in enumerate(days)}
            for field, value in [("O", 100), ("P", 101), ("V", 200)]}
    reports = {issuer: [dict(ts_code=issuer, end_date="20251231", ann_date="20260321",
                             netprofit_yoy=i + .25, or_yoy=i + 2)]
               for i, issuer in enumerate(pilot.ALIASES)}
    return bars, reports


@pytest.fixture
def dataset():
    bars, reports = fixture()
    return pilot.build_tasks(bars, reports), bars


def reply(data, **usage):
    content = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return dict(usage=usage or dict(prompt_tokens=200, completion_tokens=100),
                choices=[dict(message=dict(content=content), finish_reason="stop")])


def user(payload):
    return json.loads(payload["messages"][1]["content"])


def response(payload, *, improve=True, flags=None):
    body = user(payload)
    if "Learn_1" in body:
        return reply(SKILL)
    cite_target = ("active_skill" in body) == improve
    facts = [fact for fact in body["facts"] if (fact["symbol"] == body["symbol"]) == cite_target]
    fact = facts[0]
    claim = {k: fact[k] for k in llm.CLAIM - {"citation"}}
    return reply(dict(direction="up", prob_up=.7, rank_score=.2,
                      claims=[dict(claim, citation=fact["id"])], semantic_flags=flags or [],
                      counter_evidence="private detail", falsification_condition="private condition"))


def simulate(dataset, send=None, cap=10, **options):
    tasks, bars = dataset
    transport = Mock(side_effect=send or (lambda _, payload, timeout: response(payload)))
    agent = pilot.PilotAgent(cap=cap, transport=transport)
    result = pilot.run_pilot(tasks, bars, agent, no_db=True, **options)
    return result, transport


def test_grid_is_balanced_and_all_windows_are_disjoint(dataset):
    tasks, bars = dataset
    assert len(tasks) == len({t.target["as_of"] for t in tasks}) == 16
    for block in (tasks[:8], tasks[8:]):
        assert [t.issuer for t in block] == [BANK, AUTO] * 4
    days = sorted(bars["O"])
    for task in tasks:
        as_of = pit.instant(task.target["as_of"])
        assert as_of.hour == 18 and 4 <= as_of.month <= 10
        i = days.index(as_of.date())
        assert task.entry == days[i + 1] and task.exit == days[i + 5]
        assert sum(r["symbol"] != task.target["symbol"] for r in task.rows) == 1
        assert len(pit.visible_history(task.rows, task.target["as_of"])) == len(task.rows)
    for a, b in zip(tasks, tasks[1:]):
        assert a.exit < pit.instant(b.target["as_of"]).date()
    for index in (1, 7):
        bad = list(tasks)
        bad[index] = replace(tasks[index], exit=tasks[index + 1].entry)
        with pytest.raises(ValueError, match="cross_window_overlap"):
            pilot.check_tasks(bad)


def test_too_short_and_missing_disclosures_fail_closed():
    bars, reports = fixture()
    brief = {k: dict(list(v.items())[:90]) for k, v in bars.items()}
    with pytest.raises(pilot.InsufficientData) as exc:
        pilot.build_tasks(brief, reports)
    assert exc.value.args[0]["sessions"] < 96
    reports[BANK] = []
    with pytest.raises(pilot.InsufficientData):
        pilot.build_tasks(bars, reports)


def test_release_clock_revisions_and_missing_fields():
    old = fixture()[1][BANK][0]
    new = dict(old, ann_date="20260429", end_date="20260331", netprofit_yoy=7, roe_waa=1)
    rows = [old, new, dict(new, roe_waa=None, or_yoy=float("nan")),
            dict(new, ann_date="20260503", netprofit_yoy=8), dict(new, ann_date=None)]

    def visible(day):
        return pilot.filing_rows(rows, BANK, "BANK_01", day + "T18:00:00+08:00")

    assert visible("2026-04-29")[0]["period_end"] == "2025-12-31"
    fact, = visible("2026-04-30")
    assert fact["value"] == 7 and fact["metric"] == "netprofit_yoy"
    assert pit.available_at(fact).isoformat() == "2026-04-30T00:00:00+08:00"
    assert visible("2026-05-03")[0]["value"] == 7
    assert visible("2026-05-04")[0]["value"] == 8
    with pytest.raises(ValueError):
        pilot.filing_rows([new], AUTO, "AUTO_01", "2026-05-05T18:00:00+08:00")


def test_active_panel_reads_projected_fields_without_date_intersection():
    pq = MagicMock()
    data = [{"trade_date": "2026-04-01", BANK: 1, AUTO: 2}]
    table = pq.ParquetFile.return_value
    table.read.return_value.to_pylist.return_value = data
    with patch.dict(sys.modules, {"pyarrow": SimpleNamespace(parquet=pq), "pyarrow.parquet": pq}):
        bars, _ = pilot.load_panel(Path("panel"))
        assert list(bars) == ["O", "P", "V"]
        assert all(c.kwargs["columns"] == ["trade_date", BANK, AUTO] for c in table.read.call_args_list[:3])
        assert all("pro/fina_indicator-" in str(c.args[0]) for c in pq.ParquetFile.call_args_list[3:])
        table.read.return_value.to_pylist.side_effect = [data, []]
        with pytest.raises(ValueError, match="inconsistent"):
            pilot.load_panel(Path("panel"))


def test_news_utc8_cutoff_limit_read_only_and_redaction(dataset):
    tasks, _ = dataset
    cutoff = pit.instant(tasks[0].target["as_of"])
    title = "招商银行股份有限公司 招行 SH600036 比亚迪 002594.SZ 600036.SH ００２５９４ BYD 兴业银行 上汽集团"
    rows = [dict(idx=0, captured=(cutoff - timedelta(seconds=s)).isoformat(), excerpt=title)
            for s in [299, 700000, 301, 300, 304, 302, 303, 305]]
    env = dict(PGSERVICE="external", PGHOSTADDR="remote", PGOPTIONS="-c default_transaction_read_only=off")
    with patch.dict(os.environ, env), patch("subprocess.run") as run:
        run.return_value.stdout = "on\n" + "\n".join(map(json.dumps, rows))
        mode, groups = pilot.get_news(tasks)
        args, kwargs = run.call_args
        assert {"-X", "-w", "127.0.0.1", "quant_engine", "ON_ERROR_STOP=1"} <= set(args[0])
        assert "default_transaction_read_only=on" in kwargs["env"]["PGOPTIONS"]
        assert not {"PGSERVICE", "PGHOSTADDR", "SILICONFLOW_API_KEY"} & set(kwargs["env"])
        sql = kwargs["input"]
        assert "READ ONLY;" in sql and sql.strip().endswith("ROLLBACK;")
        assert "public.raw_news" in sql and "LIMIT 5" in sql and "7 days" in sql
        assert "capture_time + interval '300 seconds' <= cutoff" in sql
        assert mode == "capture_time_300s" and len(groups[0]) == 5 and not groups[1]
        assert [pit.instant(r["available_at"]) for r in groups[0]] == [
            cutoff - timedelta(seconds=i) for i in range(5)]
        assert set(groups[0][0]["summary"].split()) == set(pilot.ALIASES.values())
        run.return_value.stdout = "off\n"
        with pytest.raises(RuntimeError):
            pilot.get_news(tasks)
        run.side_effect = OSError
        assert pilot.get_news(tasks)[0] == "offline_only"
        run.reset_mock()
        assert pilot.get_news(tasks, no_db=True)[0] == "offline_only"
        run.assert_not_called()


@pytest.mark.parametrize("improve", [True, False])
def test_real_gate_critic_pairing_and_verdict(dataset, improve):
    def send(url, payload, timeout):
        if "Learn_1" in user(payload):
            return reply(SKILL)
        return response(payload, improve=improve if "active_skill" in user(payload) else True)

    with patch.object(rsi, "improves", wraps=rsi.improves) as gate:
        result, transport = simulate(dataset, send)
        gate.assert_called_once()
    calls = [c.args[1] for c in transport.call_args_list]
    assert len(calls) == 25 and {p["model"] for p in calls} == {llm.MODEL}
    for payload, exchange in zip(calls, result["exchanges"], strict=True):
        trace = exchange["trace"]
        assert trace["parse_ok"] and trace["latency_ms"] >= 0
        assert trace["input_tokens"] == 200 and trace["output_tokens"] == 100
        assert trace["prompt_sha256"] == hashlib.sha256(llm._json(payload["messages"]).encode()).hexdigest()
    assert all("active_skill" not in user(p) for p in calls[:8])
    critic = user(calls[8])
    assert len(critic["Learn_1"]) == 8 and critic["evidence_correction_only"]
    assert "allow_positive_memory=false" in calls[8]["messages"][0]["content"]
    for case in critic["Learn_1"]:
        assert case == dict(gate_status="deterministic_reject", evidence_errors=["wrong_symbol"],
                            lucky_hit=True, verified_miss=False, allow_positive_memory=False)
    for i in range(9, 25, 2):
        before, after = user(calls[i]), user(calls[i+1])
        assert after.pop("active_skill") == SKILL["rule_text"] and after == before
        assert calls[i]["messages"][0]["content"] == llm.SYSTEM
        assert {"market", "news", "facts", "symbol"} <= set(before)
        assert all({"id", "symbol", "metric", "basis", "period_end", "value"} <= set(r)
                   for r in before["facts"])
    payloads = json.dumps(calls)
    for term in ("close_h", "open_next", "realized_return", "settled_at", BANK, AUTO, "private detail"):
        assert term not in payloads
    summary = result["summary_sanitized"]
    assert summary["decision"] == ("accept" if improve else "rollback")
    assert summary["usage"]["forecast"]["attempts"] == 24
    assert summary["estimated_cost_rmb"] == pytest.approx(.3)
    assert summary["metrics"]["Val_1_v1"]["evidence_compliance_rate"] == int(improve)
    assert result["trajectory"]["active"]["version"] == int(improve)
    assert result["trajectory"]["diff"] == {"skills_added": [SKILL["rule_text"]], "memory_added": []}
    assert len(result["rejected"]) == int(not improve)
    assert not result["trajectory"]["active"]["memories"]
    for term in ("BANK", "AUTO", "private", "2026-", "rule_text", "news_mode_extra", "value", "symbol"):
        assert term not in json.dumps(summary)
    first = result["details"][0]
    outcome = first["outcome"]
    assert first["attempts"][0]["settled"]["realized_return"] == round(
        outcome["close_h"] / outcome["open_next"] - 1, 10)


def test_hold_and_verified_miss_are_not_positive(dataset):
    def send(url, payload, timeout):
        item = response(payload, improve=False, flags=["uncertain"] if user(payload)["symbol"] == "BANK_01" else [])
        if user(payload)["symbol"] == "AUTO_01":
            content = json.loads(item["choices"][0]["message"]["content"])
            return reply(dict(content, direction="down"))
        return item

    result, _ = simulate(dataset, send, limit=2)
    cases = pilot.critic_input([d["attempts"][0]["settled"] for d in result["details"]])
    assert cases["allowed_triggers"] == ["semantic_hold"]
    assert cases["Learn_1"][0]["lucky_hit"] and cases["Learn_1"][1]["verified_miss"]
    assert not any(c["allow_positive_memory"] for c in cases["Learn_1"])


@pytest.mark.parametrize("bad", [dict(SKILL, rule_text="字" * 121), dict(SKILL, extra="x"),
                                 dict(SKILL, trigger_error="verified_miss"), dict(SKILL, rule_text=" "),
                                 '{"skill_id":"dup",' + json.dumps(SKILL)[1:], "not JSON"])
def test_bad_critic_never_generates_manual_fallback(dataset, bad):
    def send(url, payload, timeout):
        return reply(bad) if "Learn_1" in user(payload) else response(payload)

    result, transport = simulate(dataset, send)
    assert transport.call_count == 9 and result["proposal"] is None
    assert result["summary_sanitized"]["reason"] == "invalid_skill"
    assert result["rejected"] and not result["trajectory"]
    assert result["exchanges"][-1]["trace"]["parse_ok"] is False


@pytest.mark.parametrize("cap,expected", [(0, 0), (.36, 0), (.46, 8), (.47, 9), (.48, 10)])
def test_budget_checks_before_each_dispatch_including_critic(dataset, cap, expected):
    result, transport = simulate(dataset, cap=cap)
    summary = result["summary_sanitized"]
    assert transport.call_count == expected
    assert summary["decision"] == "rollback" and summary["reason"] == "budget_exceeded"
    assert summary["estimated_cost_rmb"] <= cap and result["trajectory"] is None
    assert result["exchanges"][-1]["trace"]["input_tokens"] == 0
    assert "request" not in result["exchanges"][-1]


@pytest.mark.parametrize("cap", [10.001, -1, float("nan"), float("inf")])
def test_hard_cap(cap):
    with pytest.raises(ValueError):
        pilot.PilotAgent(cap=cap)


def test_journal_reserves_before_transport_and_bounds_followup_run(dataset):
    log = io.StringIO("9500000\n")
    log.fileno = lambda: 42
    log.close = Mock(return_value=None)
    with (patch.object(pilot, "private_dir", return_value=pilot.PRIVATE),
          patch("os.open", return_value=42), patch("os.fdopen", return_value=log),
          patch("fcntl.flock") as lock, patch("os.fsync") as sync):
        def send(url, payload, timeout):
            assert log.getvalue().splitlines()[-1] == "9868640"
            sync.assert_called_once()
            return response(payload)

        tasks, bars = dataset
        with pilot.shared_budget(10) as (cap, checkpoint):
            assert cap == .5
            agent = pilot.PilotAgent(cap=cap, transport=send, checkpoint=checkpoint)
            pilot.run_pilot(tasks, bars, agent, no_db=True, limit=1)
            assert agent.spent_rmb == .012
            checkpoint(Decimal(str(agent.spent_rmb)))
        with pilot.shared_budget(10) as (cap, checkpoint):
            assert cap == .488
        assert lock.call_count == 2
        log.write("12")
        with pytest.raises(ValueError):
            with pilot.shared_budget(10):
                pytest.fail("truncated log accepted")


@pytest.mark.parametrize("fault", ["usage", "over", "truncated", "missing_choice", "transport"])
def test_critic_cannot_bypass_transport_and_usage_guards(dataset, fault):
    def send(url, payload, timeout):
        if "Learn_1" not in user(payload):
            return response(payload)
        item = reply(SKILL)
        if fault == "usage":
            del item["usage"]
        elif fault == "over":
            item["usage"]["completion_tokens"] = pilot.LIMITS[1] + 1
        elif fault == "truncated":
            item["choices"][0]["finish_reason"] = "length"
        elif fault == "missing_choice":
            item["choices"].clear()
        else:
            raise TimeoutError("do not persist")
        return item

    result, transport = simulate(dataset, send)
    assert transport.call_count == 9 and result["proposal"] is None
    assert not result["exchanges"][-1]["trace"]["parse_ok"]
    assert result["summary_sanitized"]["decision"] == "rollback"
    assert "do not persist" not in json.dumps(result)
    if fault in ("transport", "usage"):
        assert result["summary_sanitized"]["estimated_cost_rmb"] == pytest.approx(.096 + .36864)


def test_parse_failures_stay_in_denominator_and_oversized_prompt_never_sent(dataset):
    result, send = simulate(dataset, lambda *_: reply("broken"), limit=2)
    assert send.call_count == 2 and result["summary_sanitized"]["decision"] == "probe"
    assert result["summary_sanitized"]["metrics"]["Learn_1"]["parse_failures"] == 2
    assert all(d["outcome"] is None for d in result["details"])
    agent = pilot.PilotAgent(transport=send)
    result = agent.predict(dataset[0][0], "offline_only", ["大" * 6000])
    assert result["trace"]["error_type"] == "prompt_too_large" and send.call_count == 2


def test_same_prediction_inputs_when_future_prices_change(dataset):
    tasks, bars = dataset
    before, _ = simulate(dataset, limit=1)
    bars["P"][tasks[0].exit][BANK] = 1
    changed = pilot.build_tasks(bars, fixture()[1])
    after, _ = simulate((changed, bars), limit=1)
    assert before["exchanges"][0]["request"] == after["exchanges"][0]["request"]
    assert before["details"][0]["attempts"][0]["settled"]["actual"] == "up"
    assert after["details"][0]["attempts"][0]["settled"]["actual"] == "down"


def test_dry_run_validates_all_without_database_credentials_or_writes(capsys):
    with (patch.object(pilot, "active_panel"), patch.object(pilot, "load_panel", return_value=fixture()),
          patch.object(pilot, "shared_budget") as budget, patch.object(pilot, "get_news") as news,
          patch.object(pilot, "save") as write):
        assert pilot.main(["--dry-run", "--limit-tasks", "2"]) == 0
        output = json.loads(capsys.readouterr().out)
        assert output["api_calls"] == 0 and output["selected_tasks"] == 2
        assert output["labels_validated"] == len(output["windows"]) == 16
        assert output["windows"][0]["symbol"] == "BANK_01"
        assert pilot.main(["--dry-run", "--no-anonymize"]) == 0
        assert json.loads(capsys.readouterr().out)["windows"][0]["symbol"] == BANK
        assert pilot.main(["--dry-run", "--budget-cap", "11"]) == 1
        budget.assert_not_called()
        news.assert_not_called()
        write.assert_not_called()


def test_private_output_does_not_accept_escape_or_symlink():
    assert pilot.output_path(pilot.PRIVATE / "sample") == ("sample",)
    for path in [pilot.ROOT, pilot.PRIVATE / ".." / "public", pilot.ROOT / "tests"]:
        with pytest.raises(ValueError):
            pilot.output_path(path)
    with patch.object(Path, "is_symlink", return_value=True), pytest.raises(ValueError):
        pilot.output_path(pilot.PRIVATE)


def test_full_private_export_and_clean_summary_without_real_writes(dataset):
    marker = os.urandom(16).hex()
    tasks, bars = dataset
    agent = pilot.PilotAgent(transport=lambda _, p, timeout: response(p))
    news = [[dict(summary="private headline", available_at=t.target["as_of"])] for t in tasks]
    with patch.object(pilot, "get_news", return_value=("capture_time_300s", news)):
        result = pilot.run_pilot(tasks, bars, agent)
    assert user(result["exchanges"][0]["request"])["news"] == news[0]
    result["exchanges"][0]["outputs"][0]["content"] += marker
    output = {}

    def capture(path, mode, encoding):
        assert mode == "x"
        stream = io.StringIO()
        stream.close = Mock(return_value=None)
        output[path.name] = stream
        return stream

    with patch.dict(os.environ, SILICONFLOW_API_KEY=marker), patch.object(Path, "open", capture):
        pilot.save(Path("mock"), result)
    assert {"trajectory.json", "proposal.json", "summary_sanitized.json", "exchanges.json",
            "rejected.json", "details.json"} == output.keys()
    assert all(marker not in f.getvalue() for f in output.values())
    assert "private headline" in output["exchanges.json"].getvalue()
    assert "private" not in output["summary_sanitized.json"].getvalue()


def test_host_cli_mock_probe_respects_model_budget_and_private_folder(capsys):
    model = "Qwen/Qwen3-8B"
    transport = Mock(side_effect=lambda _, payload, timeout: response(payload))
    with (patch.object(pilot, "active_panel", return_value=Path("fixture")),
          patch.object(pilot, "load_panel", return_value=fixture()),
          patch.object(pilot, "shared_budget") as budget, patch.object(pilot, "private_dir") as private,
          patch.object(pilot, "save") as save, patch.object(llm, "_send", transport)):
        checkpoint = Mock()
        budget.return_value.__enter__.return_value = (.75, checkpoint)
        assert pilot.main(["--budget-cap", ".75", "--limit-tasks", "2", "--no-db",
                           "--anonymize", "--model", model, "--out-dir", str(pilot.PRIVATE / "probe")]) == 0
        budget.assert_called_once_with(.75)
        output = json.loads(capsys.readouterr().out)
        private.assert_called_once_with(pilot.PRIVATE.name, "probe", output["run_id"])
        assert output["decision"] == "probe" and output["news_mode"] == "offline_only"
        assert transport.call_count == 2 and checkpoint.call_count == 3
        assert all(c.args[1]["model"] == model for c in transport.call_args_list)
        assert save.call_args.args[1]["settings"]["cap_rmb"] == .75
        assert "private detail" not in json.dumps(output)


def test_pilot_timeout_forwarding_and_validation():
    with (patch.object(pilot, "active_panel", return_value=Path("fixture")) as panel,
          patch.object(pilot, "load_panel", return_value=fixture()),
          patch.object(pilot, "shared_budget") as budget, patch.object(pilot, "private_dir"),
          patch.object(pilot, "save") as save, patch.object(llm, "_send") as send):
        for value in (0, -1, float("nan"), float("inf")):
            assert pilot.main(["--timeout", str(value)]) == 1
            with pytest.raises(ValueError):
                pilot.PilotAgent(timeout=value)
        panel.assert_not_called()
        budget.assert_not_called()

        budget.return_value.__enter__.return_value = (10, Mock())
        send.side_effect = lambda _, payload, timeout: response(payload)
        for args, expected in [([], 90), (["--timeout", "120.5"], 120.5)]:
            assert pilot.main(["--no-db", "--limit-tasks", "1", *args]) == 0
            assert send.call_args.args[2] == expected
            assert save.call_args.args[1]["settings"]["timeout"] == expected


def test_critic_without_errors_and_clean_target_citation(dataset):
    def send(url, payload, timeout):
        if "Learn_1" in user(payload):
            return reply(dict(SKILL, trigger_error="prevent_error"))
        return response(payload, improve="active_skill" in user(payload))

    result, transport = simulate(dataset, send)
    body = user(transport.call_args_list[8].args[1])
    assert not body["evidence_correction_only"]
    assert all(c["allow_positive_memory"] for c in body["Learn_1"])
    assert result["summary_sanitized"]["reason"] == "no_strict_gain"
    assert result["trajectory"]["active"]["version"] == 0
    assert not result["trajectory"]["active"]["memories"]


def test_missing_price_never_shifts_session_or_synthesizes_label(dataset):
    tasks, bars = dataset
    bars["O"][tasks[-1].entry][AUTO] = None
    with pytest.raises(pilot.InsufficientData, match="invalid_label_at"):
        pilot.dry_report(tasks, bars, 16)
    bars["P"][pit.instant(tasks[0].target["as_of"]).date()][BANK] = float("nan")
    with pytest.raises(pilot.InsufficientData, match="missing_market_at"):
        pilot.build_tasks(bars, fixture()[1])


def enum_response(payload):
    raw = response(payload)
    if "Learn_1" in user(payload):
        return raw
    body = json.loads(raw["choices"][0]["message"]["content"])
    del body["semantic_flags"]
    return reply(dict(body, uncertainty_notes=["Market volatility"], semantic_conflicts=[]))


def test_paired_prompts_same_context_and_critic(dataset):
    tasks, bars = dataset
    legacy, _ = simulate(dataset)
    agent = pilot.PilotAgent(prompt_version="v2_enum", transport=lambda _, p, t: enum_response(p))
    new = pilot.run_pilot(tasks, bars, agent, no_db=True)
    assert legacy["summary_sanitized"]["prompt_version"] == "v1_legacy"
    assert new["summary_sanitized"]["prompt_version"] == "v2_enum"
    assert legacy["exchanges"][0]["trace"]["prompt_sha256"] == (
        "0078a9728f2428947458fa615172123310e9e53ca835d21930dc6cdb44c66184")
    assert new["trajectory"] == legacy["trajectory"]
    assert len(new["exchanges"]) == 25
    for old, fresh in zip(legacy["exchanges"], new["exchanges"], strict=True):
        assert fresh["trace"]["parse_ok"]
        if fresh["stage"] == "critic":
            assert old["request"] == fresh["request"]
            continue
        before, after = user(old["request"]), user(fresh["request"])
        assert "semantic_flags" in before.pop("instruction")
        assert "semantic_conflicts" in after.pop("instruction")
        assert before == after
        system = fresh["request"]["messages"][0]["content"]
        assert "semantic_flags" not in system
        assert all(c in system for c in llm.audit_gate.CONFLICT_CODES)
        assert old["trace"]["prompt_sha256"] != fresh["trace"]["prompt_sha256"]
    assert "Market volatility" not in json.dumps(new["summary_sanitized"])


def test_prompt_version_cli_mock(capsys):
    with (patch.object(pilot, "active_panel", return_value=Path("fixture")),
          patch.object(pilot, "load_panel", return_value=fixture()),
          patch.object(pilot, "shared_budget") as budget, patch.object(pilot, "private_dir"),
          patch.object(pilot, "save") as save, patch.object(llm, "_send") as send):
        send.side_effect = lambda _, p, t: enum_response(p)
        budget.return_value.__enter__.return_value = (10, Mock())
        args = ["--prompt-version", "v2_enum", "--no-db", "--limit-tasks", "1"]
        assert pilot.main([*args, "--dry-run"]) == 0
        assert json.loads(capsys.readouterr().out)["prompt_version"] == "v2_enum"
        send.assert_not_called()
        assert pilot.main(args) == 0
        assert save.call_args.args[1]["settings"]["prompt_version"] == "v2_enum"
        assert send.call_args.args[1]["messages"][0]["content"] == llm.SYSTEM_ENUM
        with pytest.raises(SystemExit):
            pilot.main(["--prompt-version", "other"])
