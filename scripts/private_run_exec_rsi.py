"""T09 paired historical ablation. Default preflight reads only a local panel.

Only --live may query the loopback news archive or dispatch budgeted requests.
An explicit --reuse-v0 reads a verified private snapshot instead of querying news.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, timedelta
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
import uuid

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import private_run_qwen_pilot as p
from scripts.private_run_multimodel import MODELS, SCHEMA, fingerprint, require
from finrsi import llm_agent as llm, metrics, pit_guard as pit, rsi_contracts as rsi, skills

NAMESPACE = "t09_exec_rsi"
PRIVATE = p.ROOT / "local_private" / NAMESPACE
RATE, LIMITS = p.RATE, p.LIMITS
HARD_CAP = Decimal("20")
ARMS = ("static", "naive_prompt", "gated_prompt", "gated_exec")
BLOCKS = ("Learn_1", "Val_1", "Learn_2", "Val_2", "Learn_3", "Val_3", "HeldOut")
START, END = date(2026, 4, 1), date(2026, 11, 19)
UNIVERSE = {
    "BANK": ("600036.SH", "601166.SH"),
    "SPIRITS": ("600519.SH", "000858.SZ"),
    "AUTO": ("002594.SZ", "600104.SH"),
    "POWER": ("600900.SH", "600011.SH"),
}
PEERS = dict(UNIVERSE.values())
ALIASES = {s: f"{sector}_{i:02}" for sector, pair in UNIVERSE.items()
           for i, s in enumerate(pair, 1)}
NAMES = {
    "600036.SH": p.NAMES["600036.SH"] + r"|招商銀|招商银|China\s*Merchants\s*Bank",
    "002594.SZ": p.NAMES["002594.SZ"] + r"|比迪",
    "601166.SH": p.NAMES["601166.SH"] + r"|Industrial\s*Bank|CIB|興業銀",
    "600519.SH": r"(?:贵州|貴州)?茅[台臺](?:酒股份有限公司|酒)?|Kweichow\s*Moutai|Moutai|Maotai",
    "000858.SZ": r"(?:宜宾|宜賓)?五粮液|五糧液|Wuliangye",
    "600104.SH": p.NAMES["600104.SH"] + r"|上海汽車|上海汽车|Shanghai\s*Auto(?:motive)?|上汽集團",
    "600900.SH": r"(?:中国|中國)?[长長]江[电電]力|[长長][电電]|China\s*Yangtze\s*Power|CYPC",
    "600011.SH": r"[华華]能(?:国[际際]|國際)?(?:[电電]力)?|Huaneng(?:\s+Power\s+International)?|HNP",
}
HK = {"600036.SH": "3968", "002594.SZ": "1211", "600011.SH": "0902"}


def _pattern(issuer):
    code, exchange = issuer.split(".")
    pattern = rf"(?:{exchange}[.:-]?)?{code}(?:[.:-]?{exchange})?|{NAMES[issuer]}"
    if issuer in HK:
        digits = HK[issuer].lstrip("0")
        pattern += rf"|(?:HK[.:-]?)?0{{0,2}}{digits}[.:-]?HK|HK[.:-]?0{{0,2}}{digits}|(?<!\d)0?{HK[issuer]}(?!\d)"
    return pattern


PATTERNS = {s: re.compile(_pattern(s), re.I) for s in ALIASES}


def redact(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|\S+@\S+|(?<!\d)1[3-9]\d{9}(?!\d)", "[removed]", text)
    for issuer, pattern in PATTERNS.items():
        text = pattern.sub(ALIASES[issuer], text)
    return re.sub(r"(?<!\d)\d{6}(?!\d)", "[code]", text)


def load_panel(panel):
    import pyarrow.parquet as pq

    def read(path, columns):
        return pq.ParquetFile(path).read(columns=columns, use_threads=False).to_pylist()

    bars = {}
    for field in ("O", "P", "V"):
        series = bars[field] = {}
        for row in read(panel / f"A_{field}.parquet", ["trade_date", *PEERS]):
            day = pit.day(str(row["trade_date"])[:10])
            if date(2026, 3, 1) <= day <= END:
                require(day not in series, "duplicate trading date")
                series[day] = row
    reports = {s: read(panel / "pro" / f"fina_indicator-{s}.parquet",
                       ["ts_code", "ann_date", "end_date", *p.BASIS]) for s in ALIASES}
    return bars, reports


def market_context(days, bars, issuer):
    closes = [pit.number(bars["P"][d][issuer]) for d in days]
    volumes = [pit.number(bars["V"][d][issuer]) for d in days[-5:]]
    opening = pit.number(bars["O"][days[-1]][issuer])
    require(min(*closes, *volumes, opening) > 0, "missing market data")
    return dict(intraday_return=round(closes[-1] / opening - 1, 8),
                close_returns=[round(b / a - 1, 8) for a, b in zip(closes, closes[1:])],
                volume_to_mean=round(volumes[-1] * 5 / sum(volumes), 6))


def build_tasks(bars, reports):
    require(bars["P"].keys() == bars["O"].keys() == bars["V"].keys(), "inconsistent calendars")
    calendar = sorted(bars["P"])
    eligible = [i for i, d in enumerate(calendar) if i >= 5 and START <= d <= END]
    require(len(eligible) >= 14 * 6, "insufficient sessions")
    tasks = []
    for i in range(14):
        t = eligible[i * (len(eligible) - 6) // 13]
        as_of = f"{calendar[t]}T18:00:00+08:00"
        for issuer, peer in PEERS.items():
            own = p.filing_rows(reports[issuer], issuer, ALIASES[issuer], as_of)
            other = p.filing_rows(reports[peer], peer, ALIASES[peer], as_of)
            require(own and other, "missing visible filing")
            rows = own + other[:1]
            require(len(pit.visible_history(rows, as_of)) == len(rows), "future filing")
            target = dict(symbol=ALIASES[issuer], as_of=as_of, horizon_sessions=5)
            market = market_context(calendar[t-5:t+1], bars, issuer)
            tasks.append(p.Task(issuer, target, rows, market, calendar[t+1], calendar[t+5]))
    check_tasks(tasks)
    return tasks


def check_tasks(tasks):
    require(len(tasks) == 56, "unbalanced plan")
    for i in range(0, 56, 4):
        group = tasks[i:i+4]
        require([t.issuer for t in group] == list(PEERS) and all(
            t.window() == group[0].window() and t.entry == group[0].entry
            and t.target["symbol"] == ALIASES[t.issuer] and t.target["horizon_sessions"] == 5
            and START <= pit.instant(t.target["as_of"]).date() < t.entry < t.exit <= END
            for t in group), "invalid cohort")
        if i:
            require(tasks[i-1].exit < group[0].entry and
                    tasks[i-1].exit < pit.instant(group[0].target["as_of"]).date(), "date overlap")
    for size in (4, 8):
        pit.check_windows([[t.window() for t in tasks[i:i+size]] for i in range(0, 56, size)])
    require(pit.instant(tasks[-1].window()["settled_at"]) <= p.now(), "immature replay")


def news_sql(tasks):
    values = []
    for i, task in enumerate(tasks):
        cutoff = pit.instant(task.target["as_of"]).isoformat()
        pattern = NAMES[task.issuer] + "|(^|[^0-9])" + task.issuer[:6] + "([^0-9]|$)"
        values.append(f"({i}, TIMESTAMPTZ '{cutoff}', '{pattern}')")
    return f"""
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;
SELECT current_setting('transaction_read_only');
WITH tasks(idx, cutoff, pattern) AS (VALUES {','.join(values)})
SELECT json_build_object('idx', idx, 'captured', capture_time::timestamptz, 'excerpt', excerpt)
FROM tasks CROSS JOIN LATERAL (
  SELECT capture_time, left(concat_ws(' ',title,content), 320) AS excerpt
  FROM public.raw_news
  WHERE capture_time >= cutoff - interval '7 days'
    AND capture_time + interval '300 seconds' <= cutoff
    AND concat_ws(' ',title,content) ~* pattern
  ORDER BY capture_time DESC, excerpt LIMIT 3
) AS recent;
ROLLBACK;
"""


def get_news(tasks, no_db=False):
    groups = [[] for _ in tasks]
    if no_db:
        return "offline_only", groups
    env = dict(os.environ, PGOPTIONS=p.PGOPTIONS, PGCONNECT_TIMEOUT="5", PGCLIENTENCODING="UTF8")
    for key in ("PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "SILICONFLOW_API_KEY"):
        env.pop(key, None)
    result = subprocess.run(
        ["psql", "-X", "-w", "-qAt", "-v", "ON_ERROR_STOP=1", "-h", "127.0.0.1",
         "-p", "5432", "-d", "quant_engine"], input=news_sql(tasks), env=env,
        encoding="utf-8", capture_output=True, check=True, timeout=110)
    lines = result.stdout.splitlines()
    require(lines and lines[0] == "on", "read-only check failed")
    for line in lines[1:]:
        row = json.loads(line, object_pairs_hook=llm._unique)
        i = row["idx"]
        require(type(i) is int and 0 <= i < len(groups), "bad news index")
        captured = pit.instant(row["captured"])
        cutoff = pit.instant(tasks[i].target["as_of"])
        ready = captured + timedelta(seconds=300)
        if cutoff - timedelta(days=7) <= captured and ready <= cutoff:
            text = redact(" ".join(row["excerpt"].split()))[:140]
            groups[i].append(dict(available_at=ready.isoformat(), summary=text))
    return "capture_time_300s", [sorted(g, key=lambda r: r["available_at"], reverse=True)[:3]
                                 for g in groups]


def verify_news(tasks, mode, news):
    require(mode in ("offline_only", "capture_time_300s") and len(news) == len(tasks), "news mode")
    for task, group in zip(tasks, news):
        cutoff = pit.instant(task.target["as_of"])
        require(isinstance(group, list) and len(group) <= (0 if mode == "offline_only" else 3),
                "invalid snippet count")
        for snippet in group:
            text = snippet["summary"]
            require(set(snippet) == {"available_at", "summary"} and redact(text) == text
                    and len(text) <= 140 and cutoff - timedelta(days=7) + timedelta(seconds=300)
                    <= pit.instant(snippet["available_at"]) <= cutoff, "invalid snippet")


@contextmanager
def shared_budget(cap, *, model=None):
    """Reserve before sending. A crash or unknown usage keeps the full reservation."""
    import fcntl

    require(0 < pit.number(cap) <= HARD_CAP, "invalid budget")
    filename = "budget.log"
    if model is not None and model != MODELS[0]:
        require(model in MODELS, "invalid model")
        slug = model.replace("/", "_")
        require(re.fullmatch(r"[A-Za-z0-9._-]+", slug), "invalid model slug")
        filename = f"budget_{slug}.log"
    path = p.private_dir(NAMESPACE) / filename
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a+", encoding="ascii") as ledger:
        require(os.fstat(fd).st_nlink == 1, "unsafe journal")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger.seek(0)
        previous = Decimal(0)
        for line in ledger:
            require(re.fullmatch(r"[0-9]+\n", line), "invalid budget journal")
            previous = Decimal(line) / 1_000_000
        remaining = min(Decimal(str(cap)), HARD_CAP - previous)
        require(remaining > 0, "budget exhausted")

        def checkpoint(spent):
            total = previous + spent
            ledger.write(f"{int(total * 1_000_000)}\n")
            ledger.flush()
            os.fsync(fd)
            require(0 <= spent <= remaining, "over-limit usage")

        yield float(remaining), checkpoint


NAIVE = (
    'Return one JSON object {"skill_id":"ASCII_id","rule_text":"...",'
    '"trigger_error":"market","rationale":"..."}. Using all realized outcomes, including '
    'lucky hits and misses, propose a Chinese conditional forecasting rule in <=120 characters. '
    'No names, codes, identifiers or schema changes.'
)


def critic_messages(arm, block, records, rules):
    if arm == "naive_prompt":
        fields = ("predicted", "prob_up", "rank_score", "realized_return", "direction_hit", "actual")
        body = {block: [{k: row.get(k) for k in fields} for row in records],
                "evidence_correction_only": False, "allowed_triggers": ["market"]}
        system = NAIVE
    else:
        body = p.critic_input(records)
        cases = body.pop("Learn_1")
        for case in cases:
            case["allow_positive_memory"] = False
        body[block] = cases
        system = p.CRITIC
    body["active_skills"] = rules
    return [dict(role="system", content=system), dict(role="user", content=llm._json(body))], body


def parse_rule(content, body):
    proposal = p.parse_skill(content, body["allowed_triggers"])
    rule = proposal["rule_text"].strip()
    normalized = unicodedata.normalize("NFKC", rule)
    require(re.search(r"[\u4e00-\u9fff]", rule) and redact(rule) == normalized, "unsafe rule")
    if body["evidence_correction_only"]:
        require(re.search("引用|证据|主体|口径|报告|核对|核验|披露|指标|来源|事实|核查|字段|"
                          "符号|标的|代码|错配|一致|校验|验证|版本|日期|时点", rule)
                and not re.search("买|卖|仓|交易|看多|看空|涨|跌|多头|空头|收益|概率|置信|方向|"
                                  r"\b(?:up|down|flat|buy|sell|prob_up|rank_score)\b", normalized, re.I),
                "expected evidence correction")
    return rule


def forecast_messages(task, mode, news, operators=(), rules=(), *, visible=None):
    if visible is None:
        visible = pit.visible_history(task.rows, task.target["as_of"])
    facts = skills.apply_pre_skills(task.target, visible, operators)
    require(facts, "empty_filtered_facts")
    body = dict(symbol=task.target["symbol"], as_of=task.target["as_of"], horizon_sessions=5,
                facts=facts, instruction=p.FORECAST_TASK_DECOUPLED,
                market=task.market, news_mode=mode, news=news)
    if rules:
        body["active_skill"] = list(rules)
    return [dict(role="system", content=llm.SYSTEM_DECOUPLED),
            dict(role="user", content=llm._json(body))]


class InterruptedRun(Exception):
    """A dispatch failure cannot serve as a validation result."""


class Agent(llm.LLMAgent):
    """Cache uncalibrated responses, never reviews. LLMAgent audits raw rows on every replay."""

    def __init__(self, model, cap, timeout, transport, checkpoint, reused=None):
        require(model in MODELS and 0 < cap <= HARD_CAP, "invalid model or budget")
        super().__init__(input_rate=RATE[0], output_rate=RATE[1], budget_cap_rmb=cap, model=model,
                         max_input_tokens=LIMITS[0], max_tokens=LIMITS[1], timeout=timeout,
                         transport=self._dispatch, schema_mode=SCHEMA)
        self.send, self.checkpoint = transport, checkpoint
        self.cache = {(model, key): value for key, value in (reused or {}).items()}
        self.calls = self.reuses = 0
        self.exchanges = []

    def _dispatch(self, url, payload, timeout):
        self.checkpoint(self._spent)
        self.calls += 1
        self.response = self.send(url, payload, timeout)
        return self.response

    def _request(self, messages, trace, critic=None):
        key = self.model, fingerprint(messages)
        trace["prompt_sha256"] = key[1]
        if key in self.cache:
            self.reuses += 1
            item = self.cache[key]
            trace.update(cached=True, error_type=item["error_type"], parse_ok=item["value"] is not None)
            return item["value"]

        self.response = None
        value = None
        try:
            value = super()._call(messages, trace)
        except (KeyError, IndexError, ValueError, AttributeError, TypeError, OverflowError, RecursionError):
            # The shared transport validates budget, usage, finish reason and single
            # choice before its final forecast parser. Only Critic has a different schema.
            if critic is not None and trace["error_type"] == "invalid_prediction":
                try:
                    value = parse_rule(self.response["choices"][0]["message"]["content"], critic)
                except (ValueError, TypeError, KeyError, RecursionError):
                    trace["error_type"] = "invalid_skill"
        else:
            if critic is not None and value is not None:
                value = None
                trace["error_type"] = "invalid_skill"
        if value is not None:
            trace.update(parse_ok=True, error_type=None)
        self.checkpoint(self._spent)
        exchange = dict(messages=messages, trace=trace.copy(), value=value)
        if critic is not None:
            try:
                content = self.response["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                content = None
            if isinstance(content, str):
                exchange["raw_content"] = content
        self.exchanges.append(exchange)
        if trace["error_type"] not in (None, "invalid_prediction", "invalid_response", "invalid_skill"):
            raise InterruptedRun(trace["error_type"])
        self.cache[key] = dict(value=value, error_type=trace["error_type"])
        return value

    def propose(self, arm, block, records, rules):
        messages, body = critic_messages(arm, block, records, rules)
        trace = dict(model=self.model, input_tokens=0, output_tokens=0, estimated_cost_rmb=0,
                     parse_ok=False, error_type="invalid_skill")
        return self._request(messages, trace, body)

    def _call(self, messages, trace):
        # Only the outgoing facts change. forecast() still owns the unfiltered rows
        # and invokes assess for every claim, including post-only cache hits.
        visible = json.loads(messages[1]["content"])["facts"]
        prompt = forecast_messages(self.task, self.mode, self.news, self.operators, self.rules,
                                   visible=visible)
        prediction = self._request(prompt, trace)
        if prediction is not None:
            trace["raw_prob_up"] = prediction["prob_up"]
            return skills.apply_post_skills(prediction, self.operators)
        return None

    def predict(self, task, mode, news, arm, policy):
        self.operators = policy.skills if arm == "gated_exec" else ()
        self.rules = policy.skills if arm in ("naive_prompt", "gated_prompt") else ()
        self.task, self.mode, self.news = task, mode, news
        result = self.forecast(task.target, task.rows)
        if result["trace"]["error_type"] not in (None, "invalid_prediction", "invalid_response"):
            raise InterruptedRun(result["trace"]["error_type"])
        return result


def scores(rows):
    result = metrics.evaluate(rows)
    return dict(result, **p.counts(rows),
                brier=result["brier_score"],
                semantic_hold=sum(r.get("gate_status") == "semantic_hold" for r in rows),
                deterministic_reject=sum(r.get("gate_status") == "deterministic_reject" for r in rows))


def proposal(agent, arm, block, records, store):
    if arm == "static":
        return None
    active = store.active.skills
    if arm == "gated_exec":
        # The proposer replays active transforms once on the original probabilities.
        raw = [dict(r, prob_up=r["trace"]["raw_prob_up"]) if r["parse_ok"] else r for r in records]
        spec = skills.propose_executable_skill(raw, active)
        return spec.skill_id if spec else None
    rule = agent.propose(arm, block, records, active)
    return rule if rule not in active else None


class Arm:
    def __init__(self, name):
        self.name = name
        self.store = rsi.VersionStore()
        self.details = {}
        self.blocks = {}
        self.heldout = {}
        self.pending = None

    def close_block(self, block, tasks, pairs, agent):
        parent, candidate = pairs["parent"], pairs["candidate"]
        records = [attempt["settled"] for attempt in parent]
        self.details[block] = pairs
        # Always score the policy frozen on entry to this block. Candidate
        # scores are retained separately and never replace validation history.
        self.blocks[block] = scores(records)
        if block == "HeldOut":
            self.heldout = {sector: scores([r for r, t in zip(records, tasks)
                                            if t.issuer == issuer])
                            for sector, (issuer, _) in UNIVERSE.items()}
        elif block.startswith("Learn"):
            if self.name.startswith("gated_"):
                for row in records:
                    self.store.record_audit(row)
            self.pending = proposal(agent, self.name, block, records, self.store)
            self.learned_at = tasks[-1].window()["settled_at"]
        elif self.name != "static":
            after = scores([attempt["settled"] for attempt in candidate]) if candidate else None
            mode = "market" if self.name == "naive_prompt" else "joint"
            self.store.review(self.pending, None,
                              lambda policy: self.blocks[block] if policy == self.store.active else after,
                              mode, self.learned_at, tasks[-1].window()["settled_at"])
            self.pending = None

    def summary(self):
        def public(skill):
            if not skill or self.name == "gated_exec":
                return skill
            return "rule_sha256:" + fingerprint(skill)

        store = self.store
        tree = store.version_tree()
        for node in tree["nodes"]:
            policy = node["policy"]
            node["policy"] = dict(version=policy["version"], skills=[public(s) for s in policy["skills"]])
        rounds = []
        for record in store.history:
            added = record.diff["skills_added"]
            rounds.append(dict(round=record.round, decision=record.decision, reason=record.reason,
                               skill_proposed=public(added[0]) if added else None,
                               before=record.before, after=record.after,
                               node_id=record.node_id, policy_sha256=record.policy_sha256))
        return dict(active_version=store.active.version,
                    active_skills=[public(s) for s in store.active.skills],
                    accepted=sum(r["decision"] == "accept" for r in rounds), reviews=len(rounds),
                    rounds=rounds, blocks=self.blocks, heldout_by_industry=self.heldout,
                    version_tree=tree)

    def private(self):
        return dict(details=self.details, trajectory=[asdict(r) for r in self.store.history],
                    version_tree=self.store.version_tree(), rejected_proposals=self.store.rejected_proposals,
                    forbidden_patterns=self.store.forbidden_patterns)


def replay(tasks, bars, frozen, arms, agent):
    """Advance all arms together. Seal all paired predictions before reading outcomes."""
    mode, news = frozen
    for b, block in enumerate(BLOCKS):
        group = tasks[8*b:8*b+8]
        pairs = {arm.name: dict(parent=[], candidate=[]) for arm in arms}
        for i, task in enumerate(group, 8*b):
            for arm in arms:
                policy = arm.store.active
                policies = {"parent": policy}
                if arm.pending:
                    policies["candidate"] = rsi.Policy(skills=policy.skills + (arm.pending,))
                for role, current in policies.items():
                    result = agent.predict(task, mode, news[i], arm.name, current)
                    pairs[arm.name][role].append(dict(prediction=result))
        for arm in arms:
            for attempts in pairs[arm.name].values():
                for task, attempt in zip(group, attempts):
                    result = attempt["prediction"]
                    outcome = task.outcome(bars) if result["parse_ok"] else None
                    attempt["settled"] = llm.settle(result, outcome, task.window()["settled_at"])
            arm.close_block(block, group, pairs[arm.name], agent)


def task_snapshot(tasks):
    return [dict(target=t.target, rows=t.rows, market=t.market, entry=str(t.entry), exit=str(t.exit))
            for t in tasks]


def plan_for(tasks, frozen, model, snapshot):
    check_tasks(tasks)
    mode, news = frozen
    verify_news(tasks, mode, news)
    # Run options (arms, timeout, available funds) don't change a baseline request.
    sources = [Path(__file__), Path(p.__file__), *sorted((p.ROOT / "src" / "finrsi").glob("*.py"))]
    return dict(model=model, prompt_version=SCHEMA, snapshot=snapshot, news_mode=mode,
                news_sha256=fingerprint(news), tasks_sha256=fingerprint(task_snapshot(tasks)),
                blocks=list(BLOCKS), task_count=len(tasks), token_limits=list(LIMITS),
                rates_per_million=list(RATE), code_sha256={f.name: fingerprint(f.read_text()) for f in sources})


def reuse_path(path):
    if not path.is_absolute():
        path = PRIVATE / path if len(path.parts) == 1 else p.ROOT / path
    require(path.parent == PRIVATE and re.fullmatch(r"[A-Za-z0-9_-]+", path.name)
            and not any(x.is_symlink() for x in (PRIVATE.parent, PRIVATE, path))
            and path.is_dir(), "unsafe archive")
    return path


def load_reuse(folder, tasks, model, snapshot):
    folder = reuse_path(folder)

    def read(name):
        path = folder / (name + ".json")
        require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1, "unsafe file")
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=llm._unique)

    prior = read("plan")
    summary = read("summary_exec_rsi_sanitized")
    require(prior["model"] == summary["model"] == model and summary["complete"] is True
            and "static" in summary["arms"], "unverified baseline")
    frozen_data = read("frozen")
    frozen = prior["news_mode"], frozen_data["news"]
    plan = plan_for(tasks, frozen, model, snapshot)
    require(summary["plan_sha256"] == fingerprint(prior)
            and summary["news_mode"] == plan["news_mode"]
            and fingerprint(frozen_data["tasks"]) == plan["tasks_sha256"], "plan mismatch")
    # Compare the entire plan except the runner revision. Check every V0 prompt below.
    runner = Path(__file__).name
    plan["code_sha256"][runner] = prior["code_sha256"][runner]
    require(fingerprint(plan) == summary["plan_sha256"], "plan mismatch")
    cached = read("static_v0")
    require(isinstance(cached, dict) and len(cached) == 56
            and fingerprint(cached) == summary["static_v0_sha256"], "baseline changed")
    for task, snippets in zip(tasks, frozen[1]):
        item = cached.get(fingerprint(forecast_messages(task, frozen[0], snippets)))
        require(isinstance(item, dict) and set(item) == {"value", "error_type"}
                and item["error_type"] is None, "invalid baseline")
        llm.parse_prediction(llm._json(item["value"]), SCHEMA)
    return frozen, cached


def run_experiment(tasks, bars, frozen, plan, names, folder, cap, checkpoint, transport,
                   *, timeout=60, reused=None):
    require(plan == plan_for(tasks, frozen, plan["model"], plan["snapshot"]), "plan changed")
    require(names and len(set(names)) == len(names) and set(names) <= set(ARMS), "invalid arms")
    arms = [Arm(name) for name in names]
    agent = Agent(plan["model"], cap, timeout, transport, checkpoint, reused)
    p.save(folder, dict(plan=plan, frozen=dict(tasks=task_snapshot(tasks), news=frozen[1]),
                        settings=dict(arms=names, timeout=timeout, available_rmb=cap)))
    error = None
    try:
        replay(tasks, bars, frozen, arms, agent)
    except InterruptedRun as exc:
        error = exc.args[0]
    checkpoint(agent._spent)
    summary = dict(plan_sha256=fingerprint(plan), model=agent.model, prompt_version=SCHEMA,
                   news_mode=frozen[0], complete=error is None, total_api_calls=agent.calls,
                   cached_reuses=agent.reuses, estimated_cost_rmb=agent.spent_rmb,
                   arms={arm.name: arm.summary() for arm in arms})
    if error:
        summary["error_type"] = error
    elif "static" in names:
        keys = [fingerprint(forecast_messages(t, frozen[0], snippets))
                for t, snippets in zip(tasks, frozen[1])]
        baseline = {key: agent.cache[agent.model, key] for key in keys}
        p.save(folder, dict(static_v0=baseline))
        summary["static_v0_sha256"] = fingerprint(baseline)
    p.save(folder, {arm.name: arm.private() for arm in arms})
    p.save(folder, dict(exchanges=agent.exchanges, summary_exec_rsi_sanitized=summary))
    return summary


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    cli.add_argument("--model", choices=MODELS, default=MODELS[0])
    cli.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    cli.add_argument("--no-db", action="store_true")
    cli.add_argument("--timeout", type=float, default=60)
    cli.add_argument("--budget-cap", type=float, default=16.0)
    cli.add_argument("--factorlab-dir", type=Path, default=os.getenv("FACTORLAB_DIR"))
    cli.add_argument("--reuse-v0", type=Path)
    args = cli.parse_args(argv)
    try:
        require(len(set(args.arms)) == len(args.arms), "duplicate arm")
        require(0 < pit.number(args.budget_cap) <= HARD_CAP and pit.number(args.timeout) > 0,
                "invalid limits")
        if args.live:
            require(os.getenv("SILICONFLOW_API_KEY", "").strip(), "missing credential")
        if args.reuse_v0:
            reuse_path(args.reuse_v0)
        if args.factorlab_dir:
            require(".." not in args.factorlab_dir.parts and not args.factorlab_dir.is_symlink(),
                    "unsafe panel")
        panel = p.active_panel(args.factorlab_dir)
        bars, reports = load_panel(panel)
        tasks = build_tasks(bars, reports)
        reused = None
        if args.reuse_v0:
            frozen, reused = load_reuse(args.reuse_v0, tasks, args.model, panel.name)
        else:
            frozen = get_news(tasks) if args.live and not args.no_db else ("offline_only", [[] for _ in tasks])
        plan = plan_for(tasks, frozen, args.model, panel.name)
        print(json.dumps(dict(dry_run=not args.live, api_calls=0, plan_sha256=fingerprint(plan),
                              task_count=len(tasks), news_mode=frozen[0], model=args.model,
                              arms=args.arms, prompt_version=SCHEMA, budget_cap_rmb=args.budget_cap)),
              flush=True)
        if not args.live:
            return 0
        with shared_budget(args.budget_cap, model=args.model) as (cap, checkpoint):
            folder = p.private_dir(NAMESPACE) / (p.now().strftime("%Y%m%dT%H%M%S-") + uuid.uuid4().hex[:10])
            folder.mkdir(mode=0o700)
            result = run_experiment(tasks, bars, frozen, plan, args.arms, folder, cap,
                                    checkpoint, llm._send, timeout=args.timeout, reused=reused)
        print(json.dumps(dict(run_id=folder.name, complete=result["complete"],
                              total_api_calls=result["total_api_calls"],
                              estimated_cost_rmb=result["estimated_cost_rmb"])))
        return int(not result["complete"])
    except Exception as exc:
        print(json.dumps(dict(status="incomplete", error_type=type(exc).__name__)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
