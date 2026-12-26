"""T09 uses synthetic panels, temporary archives and a deterministic in-memory transport."""
from datetime import date, timedelta
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from finrsi import audit_gate, llm_agent as llm
from scripts import private_run_exec_rsi as ex, private_collect_snapshot as capture
from tests.test_qwen_pilot import reply, user


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("external operation")

    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("subprocess.run", forbidden)
    monkeypatch.setattr(llm, "_send", forbidden)
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.setattr(ex.p, "now", lambda: ex.pit.instant("2026-12-25T12:00:00+08:00"))
    monkeypatch.setattr(capture, "PRIVATE", tmp_path)
    monkeypatch.setattr(ex, "PRIVATE", tmp_path / ex.NAMESPACE)


@pytest.fixture
def panel():
    start = date(2026, 3, 1)
    dates = [start + timedelta(days=i) for i in range(275)]
    days = [d for d in dates if d.weekday() < 5]
    bars = {field: {d: dict.fromkeys(ex.PEERS, 100) for d in days} for field in "OPV"}
    reports = {issuer: [dict(ts_code=issuer, end_date="20251231", ann_date="20260321",
                             netprofit_yoy=i+1, or_yoy=i+2)] for i, issuer in enumerate(ex.ALIASES)}
    tasks = ex.build_tasks(bars, reports)
    for i, t in enumerate(tasks):
        # Learn_2 has four lucky hits and four verified rows with balanced outcomes.
        positive = i % 4 < 2 or 16 <= i < 20
        bars["P"][t.exit][t.issuer] = 102 if positive else 98
    return bars, reports


def prepared(panel):
    tasks = ex.build_tasks(*panel)
    news = [[dict(available_at=t.target["as_of"], summary="private excerpt")] for t in tasks]
    frozen = "capture_time_300s", news
    return tasks, frozen, ex.plan_for(tasks, frozen, ex.MODELS[0], "snapshot")


def test_calendar_context_and_guards(panel, monkeypatch):
    bars, reports = panel
    checks = []
    check = ex.pit.check_windows

    def spy(groups):
        checks.append(len(groups))
        check(groups)

    monkeypatch.setattr(ex.pit, "check_windows", spy)
    tasks = ex.build_tasks(bars, reports)
    assert len(tasks) == 56 and checks == [14, 7]
    calendar = sorted(bars["P"])
    for index, t in enumerate(tasks):
        day = ex.pit.instant(t.target["as_of"]).date()
        i = calendar.index(day)
        assert ex.START <= day < t.entry == calendar[i+1] < t.exit == calendar[i+5] <= ex.END
        if index >= 4:
            assert tasks[index-4].exit < day
        assert t.rows[-1]["symbol"] == ex.ALIASES[ex.PEERS[t.issuer]]
        assert all(r["symbol"] == t.target["symbol"] for r in t.rows[:-1])
        assert len(t.market["close_returns"]) == 5
        assert t.market["volume_to_mean"] == 1
    first = tasks[0]
    bars["P"][first.exit][first.issuer] = 123
    assert ex.build_tasks(bars, reports)[0] == first
    with pytest.raises(ValueError):
        ex.check_tasks(tasks[:4]+tasks[:-4])
    with pytest.raises(ValueError):
        ex.build_tasks({k: dict(list(v.items())[:85]) for k,v in bars.items()}, reports)


@pytest.mark.parametrize("alias,terms", [
    ("BANK_01", "招商银行 招行 CMB 03968.HK 3968.HK 600036.SH"),
    ("BANK_02", "兴业银行 兴业银 CIB 601166 SH601166"),
    ("SPIRITS_01", "贵州茅台 茅台 KweichowMoutai 600519"),
    ("SPIRITS_02", "五粮液 五糧液 000858.SZ 宜宾五粮液"),
    ("AUTO_01", "比亚迪 BYD 01211.HK HK1211 002594"),
    ("AUTO_02", "上汽集团 上汽 SAIC 600104"),
    ("POWER_01", "长江电力 长电 600900.SH CYPC"),
    ("POWER_02", "华能国际 華能國際電力 HNP 00902.HK 0902.HK 600011")])
def test_redaction(alias, terms):
    for term in terms.split():
        assert ex.redact(term) == alias


def test_news_cutoff_readonly_and_compact(panel, monkeypatch):
    tasks = ex.build_tasks(*panel)
    assert ex.get_news(tasks, no_db=True) == ("offline_only", [[]]*56)
    cutoff = ex.pit.instant(tasks[0].target["as_of"])

    def mock_psql(args, **kwargs):
        sql = kwargs["input"]
        assert "READ ONLY" in sql and "LIMIT 3" in sql and "ROLLBACK;" in sql
        assert "quant_engine" in args and "127.0.0.1" in args
        items = [dict(idx=0, captured=(cutoff-timedelta(seconds=i)).isoformat(),
                      excerpt="BYD 600519 00902.HK") for i in [299, 300, 310, 320, 330, 604801]]
        return SimpleNamespace(stdout="on\n" + "\n".join(map(json.dumps, items)))

    monkeypatch.setattr("subprocess.run", mock_psql)
    mode, groups = ex.get_news(tasks)
    assert mode == "capture_time_300s" and len(groups[0]) == 3
    assert groups[0][0] == dict(available_at=cutoff.isoformat(), summary="AUTO_01 SPIRITS_01 POWER_02")
    ex.verify_news(tasks, mode, groups)
    groups[0][0]["available_at"] = (cutoff+timedelta(seconds=1)).isoformat()
    with pytest.raises(ValueError):
        ex.verify_news(tasks, mode, groups)


class Model:
    def __init__(self, tasks):
        self.ids = {(t.target["as_of"], t.target["symbol"]): i for i, t in enumerate(tasks)}
        self.requests = []
        self.prompts = set()
        self.critics = []

    def __call__(self, url, payload, timeout):
        assert timeout == 60 and payload["model"] == ex.MODELS[0]
        key = ex.fingerprint(payload["messages"])
        assert key not in self.prompts
        self.prompts.add(key)
        data = user(payload)
        if "facts" not in data:
            self.critics.append(data)
            block = next(k for k in data if k.startswith("Learn"))
            naive = data["allowed_triggers"] == ["market"]
            rule = ("核查目标后预测下跌" if naive else "逐项核对主体和证据") + block[-1]
            return reply(dict(skill_id="check", rationale="private rationale",
                              rule_text=rule, trigger_error=data["allowed_triggers"][0]))
        assert payload["messages"][0]["content"] == llm.SYSTEM_DECOUPLED
        i = self.ids[data["as_of"], data["symbol"]]
        self.requests.append((i, data))
        rules = data.get("active_skill", [])
        naive = bool(rules and "预测" in rules[0])
        peers = [r for r in data["facts"] if r["symbol"] != data["symbol"]]
        own = [r for r in data["facts"] if r["symbol"] == data["symbol"]]
        cite_peer = peers and ((not rules and i in (0, 8)) or naive)
        fact = peers[0] if cite_peer else own[0]
        claim = {k: fact[k] for k in llm.CLAIM - {"citation"}}
        if 16 <= i < 20:
            claim["value"] += 1
        down = naive and i % 4 >= 2
        return reply(dict(direction="down" if down else "up", prob_up=.1 if down else .9,
                          rank_score=i%4, claims=[dict(claim, citation=fact["id"])],
                          counter_evidence="private challenge", falsification_condition="private text",
                          uncertainty_notes=["private notes"]))


def run(panel, folder, names=ex.ARMS, *, cap=16, send=None, reused=None):
    tasks, frozen, plan = prepared(panel)
    model = send or Model(tasks)
    journal = []
    result = ex.run_experiment(tasks, panel[0], frozen, plan, names, folder, cap, journal.append,
                               model, reused=reused)
    assert journal[-1] == Decimal(str(result["estimated_cost_rmb"]))
    return result, model


def test_end_to_end_paired_raw_audit_calibration_and_cache(panel, tmp_path, monkeypatch):
    calls = []
    assess = audit_gate.assess

    def spy(rows, forecast, *args):
        assert len(rows) == 3 and rows[-1]["symbol"] != forecast["symbol"]
        calls.append(forecast["prob_up"])
        return assess(rows, forecast, *args)

    monkeypatch.setattr(audit_gate, "assess", spy)
    summary, model = run(panel, tmp_path)
    assert summary["complete"] and set(summary["arms"]) == set(ex.ARMS)
    assert summary["total_api_calls"] == len(model.prompts) and len(model.critics) == 6
    assert summary["cached_reuses"] >= 3*16
    assert len(calls) == len(model.requests) + summary["cached_reuses"]
    assert .6 in calls
    for i in range(56):
        assert sum(j == i and len(body["facts"]) == 3 and "active_skill" not in body
                   for j, body in model.requests) == 1
    for arm in summary["arms"].values():
        assert list(arm["blocks"]) == list(ex.BLOCKS) and set(arm["heldout_by_industry"]) == set(ex.UNIVERSE)
        assert all(r["n"] == 8 and r["brier_score"] == r["brier"] for r in arm["blocks"].values())
        assert all(r["n"] == 2 for r in arm["heldout_by_industry"].values())
    naive, gated = model.critics[:2]
    assert not naive["evidence_correction_only"] and naive["Learn_1"][0]["direction_hit"]
    assert all("realized_return" in case for case in naive["Learn_1"])
    assert gated["evidence_correction_only"] and gated["Learn_1"][0]["lucky_hit"]
    assert not any(r["allow_positive_memory"] for r in gated["Learn_1"])
    assert summary["arms"]["naive_prompt"]["active_version"] == 1
    assert summary["arms"]["naive_prompt"]["rounds"][0]["after"]["lucky"] == 8
    assert summary["arms"]["gated_prompt"]["rounds"][1]["decision"] == "rollback"
    assert json.loads((tmp_path/"gated_prompt.json").read_text())["rejected_proposals"]
    arm = summary["arms"]["gated_exec"]
    assert arm["active_skills"] == ["op:filter_same_issuer", "op:shrink_confidence:alpha=0.25"]
    assert arm["accepted"] == 2 and arm["reviews"] == 3 and arm["active_version"] == 2
    assert arm["rounds"][-1]["reason"] == "no_proposal"
    assert arm["blocks"]["Learn_2"]["lucky"] == 4
    assert arm["rounds"][1]["before"]["brier"] > arm["rounds"][1]["after"]["brier"]
    assert sum(len(body["facts"]) == 2 for _, body in model.requests) == 48
    assert arm["version_tree"]["active_node_id"] == "v2"
    public = (tmp_path/"summary_exec_rsi_sanitized.json").read_text()
    assert json.loads(public) == summary
    for term in ("private", "核查", "核对", "actual", "realized_return", "as_of", "predicted",
                 *ex.ALIASES, *ex.ALIASES.values()):
        assert term not in public


def test_raw_content_only_in_private_critic_exchanges(panel, tmp_path):
    model = Model(ex.build_tasks(*panel))
    responses = []

    def send(url, payload, timeout):
        response = model(url, payload, timeout)
        if "facts" not in user(payload):
            if not responses:
                response = reply('{"invalid":"private rejected proposal"}')
            responses.append(response["choices"][0]["message"]["content"])
        return response

    run(panel, tmp_path, ("naive_prompt",), send=send)
    exchanges = json.loads((tmp_path/"exchanges.json").read_text())
    critics = [item for item in exchanges if "raw_content" in item]
    assert len(critics) == 3 and [item["raw_content"] for item in critics] == responses
    assert critics[0]["trace"]["error_type"] == "invalid_skill"
    assert critics[1]["trace"]["parse_ok"]
    public = (tmp_path/"summary_exec_rsi_sanitized.json").read_text()
    assert "raw_content" not in public and "private" not in public


def test_no_heldout_access_before_all_rounds(panel, tmp_path, monkeypatch):
    reviews = []
    review = ex.rsi.VersionStore.review
    outcome = ex.p.Task.outcome
    tasks = ex.build_tasks(*panel)
    held = {t.exit for t in tasks[-8:]}
    model = Model(tasks)

    def observe(store, *args, **kwargs):
        reviews.append(store)
        return review(store, *args, **kwargs)

    def guard(task, bars):
        if task.exit in held:
            assert len(reviews) == 9
            assert {i for i, _ in model.requests if i >= 48} == set(range(48, 56))
        return outcome(task, bars)

    monkeypatch.setattr(ex.rsi.VersionStore, "review", observe)
    monkeypatch.setattr(ex.p.Task, "outcome", guard)
    run(panel, tmp_path, send=model)
    assert len(reviews) == 9


def test_frozen_reuse_verifies_inputs_and_predictions(panel, tmp_path):
    tasks, frozen, plan = prepared(panel)
    folder = ex.PRIVATE/"run"
    folder.mkdir(parents=True)
    source, _ = run(panel, folder, ("static",))
    assert source["total_api_calls"] == 56
    plan_path = folder/"plan.json"
    summary_path = folder/"summary_exec_rsi_sanitized.json"
    prior = json.loads(plan_path.read_text())
    assert prior == plan
    prior["code_sha256"]["private_run_exec_rsi.py"] = ex.fingerprint("older runner")
    plan_path.write_text(json.dumps(prior))
    with pytest.raises(ValueError, match="plan mismatch"):
        ex.load_reuse(folder, tasks, plan["model"], "snapshot")
    source["plan_sha256"] = ex.fingerprint(prior)
    summary_path.write_text(json.dumps(source))
    archive, cache = ex.load_reuse(folder, tasks, plan["model"], "snapshot")
    assert archive == frozen
    dest = tmp_path/"second"
    dest.mkdir()
    summary, _ = run(panel, dest, ("static",), reused=cache)
    assert summary["arms"] == source["arms"] and summary["total_api_calls"] == 0
    assert summary["cached_reuses"] == 56
    for filename in ("llm_agent.py", "private_run_qwen_pilot.py"):
        changed = dict(prior, code_sha256={**prior["code_sha256"], filename: ex.fingerprint("changed")})
        plan_path.write_text(json.dumps(changed))
        summary_path.write_text(json.dumps(dict(source, plan_sha256=ex.fingerprint(changed))))
        with pytest.raises(ValueError, match="plan mismatch"):
            ex.load_reuse(folder, tasks, plan["model"], "snapshot")
    plan_path.write_text(json.dumps(prior))
    summary_path.write_text(json.dumps(source))
    frozen_path = folder/"frozen.json"
    original = frozen_path.read_text()
    changed_tasks = json.loads(original)
    changed_tasks["tasks"].reverse()
    changed_news = json.loads(original)
    changed_news["news"][0][0]["summary"] = "altered excerpt"
    for changed in (changed_tasks, changed_news):
        frozen_path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="plan mismatch"):
            ex.load_reuse(folder, tasks, plan["model"], "snapshot")
    frozen_path.write_text(original)
    with pytest.raises(ValueError):
        ex.load_reuse(folder, tasks, ex.MODELS[1], "snapshot")
    tasks[0].market["intraday_return"] += .01
    with pytest.raises(ValueError):
        ex.load_reuse(folder, tasks, plan["model"], "snapshot")
    path = folder/"static_v0.json"
    path.write_text(path.read_text().replace("private challenge", "altered"))
    with pytest.raises(ValueError, match="baseline changed"):
        ex.load_reuse(folder, ex.build_tasks(*panel), plan["model"], "snapshot")
    # A matching archive digest cannot substitute for prompt and prediction checks.
    last = next(reversed(cache))
    wrong_key = cache.copy()
    wrong_key[ex.fingerprint("unrelated prompt")] = wrong_key.pop(last)
    invalid = json.loads(json.dumps(cache))
    invalid[last]["value"]["prob_up"] = 2
    for baseline, error in ((wrong_key, "invalid baseline"), (invalid, "invalid prediction")):
        path.write_text(json.dumps(baseline))
        summary_path.write_text(json.dumps(dict(source, static_v0_sha256=ex.fingerprint(baseline))))
        with pytest.raises(ValueError, match=error):
            ex.load_reuse(folder, ex.build_tasks(*panel), plan["model"], "snapshot")
    (ex.PRIVATE/"alias").symlink_to(folder)
    with pytest.raises(ValueError):
        ex.reuse_path(ex.PRIVATE/"alias")


def test_budget_journals_are_isolated_by_model():
    with ex.shared_budget(5, model=ex.MODELS[0]) as (_, checkpoint):
        checkpoint(Decimal("2"))
        with ex.shared_budget(5, model=ex.MODELS[2]) as (_, other_checkpoint):
            other_checkpoint(Decimal("3"))
    assert (ex.PRIVATE / "budget.log").read_text() == "2000000\n"
    assert (ex.PRIVATE / "budget_Qwen_Qwen2.5-32B-Instruct.log").read_text() == "3000000\n"
    with ex.shared_budget(20) as (cap, _):
        assert cap == 18
    with ex.shared_budget(20, model=ex.MODELS[2]) as (cap, _):
        assert cap == 17
    with pytest.raises(ValueError, match="invalid model"):
        with ex.shared_budget(5, model="Qwen/unknown"):
            pytest.fail("unknown model accepted")


def test_private_budget_and_no_retry_on_timeout(panel, tmp_path):
    with ex.shared_budget(16) as (cap, checkpoint):
        assert cap == 16
        checkpoint(Decimal("15.9"))
        with pytest.raises(BlockingIOError):
            with ex.shared_budget(16):
                pytest.fail("double lock")
    with ex.shared_budget(16) as (cap, checkpoint):
        assert cap == 4.1
    assert (ex.PRIVATE/"budget.log").read_text() == "15900000\n"

    def timeout(*args):
        raise TimeoutError("no details in summary")

    result, _ = run(panel, tmp_path, send=timeout)
    assert not result["complete"] and result["error_type"] == "transport_error"
    assert result["total_api_calls"] == 1 and result["estimated_cost_rmb"] == .36864


def test_budget_stop_before_next_request(panel, tmp_path):
    result, _ = run(panel, tmp_path, cap=.37)
    assert not result["complete"] and result["error_type"] == "budget_exceeded"
    assert result["total_api_calls"] == 1 and result["estimated_cost_rmb"] == .012


def test_cli_dry_default_no_requests_or_files(panel, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(ex.p, "active_panel", lambda x: Path("synthetic"))
    monkeypatch.setattr(ex, "load_panel", lambda path: panel)
    for args in ([], ["--dry-run", "--no-db", "--arms", "static"]):
        assert ex.main(args) == 0
        output = json.loads(capsys.readouterr().out)
        assert output["dry_run"] and output["api_calls"] == 0 and output["task_count"] == 56
    for args in (["--reuse-v0", "../escape"], ["--factorlab-dir", "../escape"],
                 ["--budget-cap", "20.01"], ["--budget-cap", "nan"], ["--timeout", "0"],
                 ["--arms", "static", "static"]):
        assert ex.main(["--dry-run", *args]) == 1
    assert not list(tmp_path.iterdir())


def test_hidden_peer_still_rejected_on_post_only_replay(panel):
    task = ex.build_tasks(*panel)[0]
    peer = task.rows[-1]
    calls = []

    def insist_on_peer(url, payload, timeout):
        facts = user(payload)["facts"]
        assert all(f["symbol"] == task.target["symbol"] for f in facts)
        calls.append(facts)
        claim = {k: peer[k] for k in llm.CLAIM - {"citation"}}
        return reply(dict(direction="up", prob_up=.98, rank_score=1,
                          claims=[dict(claim, citation=peer["id"])], counter_evidence="risk",
                          falsification_condition="check", uncertainty_notes=[]))

    agent = ex.Agent(ex.MODELS[0], 1, 60, insist_on_peer, lambda spent: None)
    for operators, expected in ((("op:filter_same_issuer",), .98),
                                (("op:filter_same_issuer", "op:shrink_confidence:alpha=0.5"), .74)):
        result = agent.predict(task, "offline_only", [], "gated_exec", ex.rsi.Policy(skills=operators))
        assert result["forecast"]["prob_up"] == expected
        assert result["review"]["evidence_errors"] == ["wrong_symbol"]
        row = llm.settle(result, task.outcome(panel[0]), task.window()["settled_at"])
        assert row["quadrant"] == "lucky_hit" and not row["allow_positive_memory"]
    assert len(calls) == agent.calls == agent.reuses == 1


def test_parse_failure_is_cached_and_never_fitted(panel, tmp_path):
    def bad_json(*args):
        return reply("{")

    result, _ = run(panel, tmp_path, ("static", "gated_exec"), send=bad_json)
    assert result["total_api_calls"] == result["cached_reuses"] == 56
    arm = result["arms"]["gated_exec"]
    assert all(block["parse_failures"] == 8 and block["brier"] is None for block in arm["blocks"].values())
    assert [r["reason"] for r in arm["rounds"]] == ["no_proposal"] * 3


def parse_critic_rule(text, gated):
    trigger = "wrong_symbol" if gated else "market"
    body = dict(allowed_triggers=[trigger], evidence_correction_only=gated)
    return ex.parse_rule(json.dumps(dict(skill_id="check", trigger_error=trigger,
                                         rationale="private", rule_text=text)), body)


@pytest.mark.parametrize("gated", [False, True], ids=["naive_prompt", "gated_prompt"])
def test_rule_punctuation_and_privacy(gated):
    for text in ("若符号与目标不一致，则拒绝引用。", "若符号错误，则拒绝。",
                 "核验：主体（含别名）是否匹配？若否，则拒绝；不得引用！"):
        assert parse_critic_rule(text, gated) == text
    for term in ("招商银行", "600036", "６０００３６", "https://example.test",
                 "user" + "@example.test", "138" + "00000000"):
        with pytest.raises(ValueError):
            parse_critic_rule(f"核验主体：{term}，再判断。", gated)


def test_evidence_correction_keywords_and_trading_filter():
    for keyword in ("符号", "标的", "代码", "错配", "一致", "校验", "验证", "版本", "日期", "时点"):
        text = f"若{keyword}有误，则拒绝。"
        assert parse_critic_rule(text, True) == text
    for text in ("核验主体之后买入", "若符号错误，则卖出。", "验证：ＢＵＹ", "核对600036.SH",
                 "核验主体" * 31, "若有误，则拒绝。", "trade"):
        with pytest.raises(ValueError):
            parse_critic_rule(text, True)
