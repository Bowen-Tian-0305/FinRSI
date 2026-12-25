"""Pair a frozen 16-task legacy run with v2_enum. Offline unless --live.

The archive digest printed by offline preflight must be supplied independently
for a live run. No SQL, active panel data, automatic retries or new providers.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import private_run_qwen_pilot as p, privacy_scan
from finrsi import llm_agent as llm

FILES = ("details", "exchanges", "settings", "summary_sanitized", "proposal", "trajectory", "rejected")
MODE = "capture_time_300s"
CAP = 3.0
URL = "https://api.siliconflow.cn/v1/chat/completions"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(name):
    require(re.fullmatch(r"[\w-]+", name, re.ASCII), "bad run id")
    folder = p.PRIVATE / name
    p.output_path(folder)
    raw = {}
    for k in FILES:
        path = folder / (k + ".json")
        require(not path.is_symlink() and path.is_file(), "missing or unsafe archive")
        raw[k] = path.read_bytes()
    return ({k: json.loads(data, object_pairs_hook=llm._unique) for k, data in raw.items()},
            digest(b"".join(raw.values())))


def panel_path(snapshot):
    require(re.fullmatch(r"snapshot_[A-Za-z0-9_]+", snapshot), "invalid snapshot")
    root = os.getenv("FACTORLAB_DIR")
    if root:
        return Path(root) / "data" / snapshot
    matches = list((Path.home() / "Documents" / "ChatGPT").glob("*/FactorLab/data/" + snapshot))
    require(len(matches) == 1, "set FACTORLAB_DIR")
    return matches[0]


def checked_news(tasks, bars, data):
    """Validate even the archived labels locally. Only the news is returned."""
    require(len(tasks) == len(data) == 16, "incomplete")
    groups = []
    for task, d in zip(tasks, data):
        expected = dict(target=task.target, rows=task.rows, window=task.window(),
                        market=task.market, outcome=task.outcome(bars))
        require(all(llm._json(v) == llm._json(d[k]) for k, v in expected.items()), "panel drift")
        cutoff = p.pit.instant(task.target["as_of"])
        lower = cutoff - timedelta(days=7) + timedelta(seconds=300)
        group = d["news"]
        require(isinstance(group, list) and len(group) <= 5, "news count")
        previous = cutoff
        for item in group:
            require(set(item) == {"available_at", "summary"}, "unexpected news field")
            ready = p.pit.instant(item["available_at"])
            require(lower <= ready <= previous, "news clock")
            previous = ready
            s = item["summary"]
            require(isinstance(s, str) and len(s) <= 140 and s == p.redact(s)
                    and not re.search(r"https?://", s, re.I)
                    and not any(re.search(pattern, s) for pattern in privacy_scan.PATTERNS.values()),
                    "unsafe news")
        groups.append(group)
    return MODE, groups


def replay(old, tasks, bars, frozen):
    """Recreate every legacy request, response parse, gate and decision without a live transport."""
    calls = old["exchanges"]
    require(len(calls) == 25, "expected complete pilot")
    seen = []

    def feed(url, payload, timeout):
        x = calls[len(seen)]
        trace = x["trace"]
        require(url == URL and llm._json(payload) == llm._json(x["request"])
                and digest(llm._json(payload["messages"]).encode()) == trace["prompt_sha256"]
                and trace["parse_ok"] and len(x["outputs"]) == 1, "legacy drift")
        seen.append(trace["prompt_sha256"])
        return dict(choices=[dict(message=x["outputs"][0], finish_reason="stop")],
                    usage=dict(prompt_tokens=trace["input_tokens"], completion_tokens=trace["output_tokens"]))

    result = p.run_pilot(tasks, bars, p.PilotAgent(transport=feed), frozen_news=frozen)
    require(len(seen) == 25 and len(result["details"]) == 16, "failed legacy replay")
    for expected, rebuilt in zip(calls, result["exchanges"], strict=True):
        require(expected["stage"] == rebuilt["stage"] and expected.get("version") == rebuilt.get("version"),
                "incorrect stage or policy")
        if rebuilt.get("version") == 0:
            candidate = enum_payload(rebuilt["request"])
            # Even a 120-character skill must fit in the conservative byte limit.
            require(len(llm._json(candidate["messages"]).encode()) + 256 + 768 <= p.LIMITS[0],
                    "enum prompt too large")
    for key in ("metrics", "decision", "reason", "cases", "estimated_cost_rmb"):
        require(old["summary_sanitized"][key] == result["summary_sanitized"][key], "legacy metrics")
    for key in ("proposal", "trajectory"):
        for k, value in old[key].items():
            require(llm._json(value) == llm._json(result[key][k]), "legacy decision")
    actions_changed = 0
    for actual, expected in zip(result["details"], old["details"]):
        require(len(actual["attempts"]) == len(expected["attempts"]), "missing pair")
        for a, b in zip(actual["attempts"], expected["attempts"]):
            for k, v in b["settled"].items():
                # v0.2 prioritized free-text flags for the follow-up action only.
                r = b["settled"]
                if (k == "recommended_action" and v == "manual_review" and r["semantic_flags"]
                        and r["gate_status"] == "deterministic_reject" and not r["direction_hit"]
                        and a["settled"][k] == "correct_evidence"):
                    actions_changed += 1
                elif k != "trace":
                    require(a["settled"][k] == v, "legacy settlement drift")
            for k, v in b["prediction"]["forecast"].items():
                require(a["prediction"]["forecast"][k] == v, "legacy forecast drift")
    return seen, actions_changed


def preflight(old, tasks, bars):
    s, m = old["settings"], old["summary_sanitized"]
    require(s["model"] == llm.MODEL and s["limit"] == 16 and s["anonymize"] is True
            and s.get("prompt_version", "v1_legacy") == "v1_legacy"
            and s["token_limits"] == list(p.LIMITS) and s["rates_per_million"] == list(p.RATE)
            and s["timeout"] == p.DEFAULT_TIMEOUT and m["news_mode"] == MODE, "settings drift")
    p.dry_report(tasks, bars, 16)
    frozen = checked_news(tasks, bars, old["details"])
    prompts, changed = replay(old, tasks, bars, frozen)
    planned = [enum_payload(x["request"]) for x in old["exchanges"] if x.get("version") == 0]
    return frozen, dict(legacy_requests=len(prompts), action_differences=changed,
                        news=sum(map(len, frozen[1])), tasks=len(tasks),
                        enum_parent_sha256=digest(llm._json(planned).encode()),
                        legacy_prompts_sha256=digest(llm._json(prompts).encode()))


def enum_payload(old_request, rule=None):
    """Rebuild the only permissible differences using the exact old request."""
    body = json.loads(old_request["messages"][1]["content"], object_pairs_hook=llm._unique)
    require(body["instruction"] == p.FORECAST_TASK and "active_skill" not in body, "bad reference")
    body["instruction"] = p.FORECAST_TASK_ENUM
    if rule is not None:
        body["active_skill"] = rule
    return dict(old_request, messages=[dict(role="system", content=llm.SYSTEM_ENUM),
                                       dict(role="user", content=llm._json(body))])


def check_payload(payload, old_request, rule=None):
    expected = enum_payload(old_request, rule)
    require(llm._json(expected) == llm._json(payload), "unexpected context change")


class PairedAgent(p.PilotAgent):
    """Every forecast is checked against a frozen no-skill reference before sending."""
    def __init__(self, old, cap, checkpoint, send, progress=None, *, model=llm.MODEL,
                 timeout=p.DEFAULT_TIMEOUT, prompt_version="v2_enum"):
        super().__init__(model, cap=cap, checkpoint=checkpoint, transport=send,
                         timeout=timeout, prompt_version=prompt_version)
        self.references = {d["target"]["as_of"]: x["request"] for d, x in zip(
            old["details"], (e for e in old["exchanges"] if e.get("version") == 0))}
        require(len(self.references) == 16, "missing reference")
        self.progress = progress
        self.sent = set()
        self.critic = self.rule = None

    def propose(self, records):
        require(len(records) == 8 and len(self.sent) == 8, "critic timing")
        self.critic = [dict(role="system", content=p.CRITIC),
                       dict(role="user", content=llm._json(p.critic_input(records)))]
        proposal = super().propose(records)
        if proposal:
            self.rule = p.redact(proposal["rule_text"])
        return proposal

    def _record(self, url, payload, timeout):
        # Validate before touching the shared journal. A local mismatch has no API cost.
        try:
            key = self.check_dispatch(url, payload, timeout)
        except (ValueError, TypeError, KeyError, IndexError):
            self._spent -= self._cost(*self._limits)
            self._halted = True
            self.local_reject = True
            raise
        self.sent.add(key)
        if self.progress:
            self.progress(len(self.sent), self.exchanges[-1]["stage"])
        return super()._record(url, payload, timeout)

    def _call(self, messages, trace):
        result = super()._call(messages, trace)
        if getattr(self, "local_reject", False):
            trace.update(error_type="context_mismatch", input_tokens=0, output_tokens=0, estimated_cost_rmb=0)
        return result

    def expected_forecast(self, reference, rule):
        return enum_payload(reference, rule)

    def check_dispatch(self, url, payload, timeout):
        require(url == URL and timeout == self._timeout and len(self.sent) < 25, "unsafe dispatch")
        x = self.exchanges[-1]
        if x["stage"] == "critic":
            expected = dict(model=self.model, messages=self.critic, max_tokens=p.LIMITS[1],
                            temperature=0, response_format={"type": "json_object"})
            require(self.critic and payload == expected, "critic drift")
            key = "critic"
        else:
            date = json.loads(payload["messages"][1]["content"])["as_of"]
            skill = x["version"]
            require(not skill or (self.rule and (date, 0) in self.sent), "invalid candidate")
            expected = self.expected_forecast(self.references[date], self.rule if skill else None)
            require(llm._json(expected) == llm._json(payload), "unexpected context change")
            key = (date, skill)
        require(key not in self.sent, "duplicate call")
        return key


def live(old, tasks, bars, frozen, plan, fingerprint):
    require(os.getenv("SILICONFLOW_API_KEY", "").strip(), "missing credential")
    os.umask(0o077)
    with p.shared_budget(CAP) as (cap, checkpoint):
        require(cap == CAP, "insufficient remaining budget")
        folder = p.private_dir(p.PRIVATE.name) / ("paired-v2-" + fingerprint[:16])
        folder.mkdir(mode=0o700, exist_ok=False)
        settings = dict(old["settings"], cap_rmb=cap, prompt_version="v2_enum")
        p.save(folder, dict(settings=settings, plan=plan))
        def progress(i, stage):
            print(f"{i:02d}/25 {stage}", flush=True)

        agent = PairedAgent(old, cap, checkpoint, llm._send, progress)
        result = p.run_pilot(tasks, bars, agent, frozen_news=frozen, finish_parent=True)
        checkpoint(agent._spent)
        p.save(folder, result)
        m = result["summary_sanitized"]
        print(json.dumps(dict(run_id=folder.name, decision=m["decision"], reason=m["reason"],
                              estimated_cost_rmb=m["estimated_cost_rmb"], calls=len(agent.sent))))
        return int(len(result["details"]) != 16 or not result["trajectory"])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("legacy_run")
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--expect-sha256")
    args = cli.parse_args(argv)
    try:
        old, fingerprint = archive(args.legacy_run)
        if args.live or args.expect_sha256:
            require(args.expect_sha256 == fingerprint, "archive changed")
        bars, reports = p.load_panel(panel_path(old["settings"]["snapshot"]))
        tasks = p.build_tasks(bars, reports)
        frozen, checks = preflight(old, tasks, bars)
        plan = dict(created_at=p.now().isoformat(), archive_sha256=fingerprint, checks=checks,
                    code={file.name: digest(file.read_bytes()) for file in (
                        Path(__file__), Path(p.__file__), *sorted((p.ROOT / "src" / "finrsi").glob("*.py")))},
                    primary=["Learn_1", "Val_1_v0"], secondary="Val_1_v1: critic may differ",
                    metrics=["parse_failure", "deterministic_reject", "semantic_hold", "pass",
                             "direction_hit", "lucky_hit", "repeated_rows", "common_parsed_brier"],
                    comparison="v1_legacy vs v2_enum; fixed labels, no retries, unchanged joint gate",
                    review="mask labels and protocol for citation review; no automatic human verdict")
        print(json.dumps(dict(**checks, api_calls=0, archive_sha256=fingerprint)), flush=True)
        return live(old, tasks, bars, frozen, plan, fingerprint) if args.live else 0
    except Exception as exc:
        print(json.dumps(dict(status="incomplete", error_type=type(exc).__name__)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
