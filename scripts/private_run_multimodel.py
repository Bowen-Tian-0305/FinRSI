"""T08. Offline reconstruction by default. Live dispatch requires the pinned archive hash."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
import uuid

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import private_compare_qwen as paired
from scripts import private_run_qwen_pilot as p
from scripts.private_compare_qwen import digest, require
from finrsi import llm_agent as llm

ARCHIVE = "20261223T081245-6be9b58fc0"
SHA256 = "a19199b6010c35e1848e721583d229fd8831c4e87150fbd29efd8776c5c74f78"
MODELS = ("Qwen/Qwen3-14B", "Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-32B-Instruct")
SCHEMA = "v3_decoupled"
NAMESPACE = "t08_multimodel"


def fingerprint(value):
    return digest(llm._json(value).encode())


def forecast_request(reference, model, rule=None):
    body = json.loads(reference["messages"][1]["content"], object_pairs_hook=llm._unique)
    require(body["instruction"] == p.FORECAST_TASK and "active_skill" not in body, "reference")
    body["instruction"] = p.FORECAST_TASK_DECOUPLED
    if rule:
        body["active_skill"] = rule
    return dict(reference, model=model, messages=[
        dict(role="system", content=llm.SYSTEM_DECOUPLED), dict(role="user", content=llm._json(body))])


class Agent(paired.PairedAgent):
    def expected_forecast(self, reference, rule):
        return forecast_request(reference, self.model, rule)


def plan_for(old, checks, models, timeout, cap):
    refs = [x["request"] for x in old["exchanges"] if x.get("version") == 0]
    require(len(refs) == 16 and checks["news"] == 76, "incomplete archive")
    parents, hashes = {}, set()
    for model in models:
        requests = [forecast_request(r, model) for r in refs]
        require(all(len(llm._json(r["messages"]).encode()) + 256 + 768 <= p.LIMITS[0]
                    for r in requests), "prompt too large")
        parents[model] = fingerprint(requests)
        hashes.add(fingerprint([r["messages"] for r in requests]))
    require(len(hashes) == 1, "mismatched contexts")
    return dict(archive_sha256=SHA256, checks=checks, models=models, prompt_version=SCHEMA,
                parent_requests_sha256=parents, shared_messages_sha256=hashes.pop(),
                timeout=timeout, budget_cap_rmb=cap,
                token_limits=p.LIMITS, rates_per_million=p.RATE, max_calls=25 * len(models),
                code_sha256={path.name: digest(path.read_bytes()) for path in (
                    Path(__file__), Path(p.__file__), Path(paired.__file__),
                    *sorted((p.ROOT / "src" / "finrsi").glob("*.py")))})


def totals(traces):
    def total(key):
        values = [t[key] for t in traces]
        return None if None in values else sum(values)
    return dict(latency_ms=total("latency_ms"), input_tokens=total("input_tokens"),
                output_tokens=total("output_tokens"), estimated_cost_rmb=round(total("estimated_cost_rmb"), 6))


def aggregate(result, model):
    summary = result["summary_sanitized"]
    for name, scores in summary["metrics"].items():
        cases = summary["cases"][name]
        relevant = result["details"][:8] if name == "Learn_1" else result["details"][8:]
        idx = int(name == "Val_1_v1")
        rows = [d["attempts"][idx]["settled"] for d in relevant if len(d["attempts"]) > idx]
        require(len(rows) == scores["n"], "unpaired metrics")
        scores.update(deterministic_errors=scores["error_rows"],
                      semantic_hold=sum(r.get("gate_status") == "semantic_hold" for r in rows),
                      evidence_ok=sum(r.get("evidence_ok", False) for r in rows),
                      direction_hit=sum(r.get("direction_hit", False) for r in rows),
                      lucky_hit=cases.get("lucky_hit", 0), **totals([r["trace"] for r in rows]))
    exchanges = result["exchanges"]
    return dict(summary, model=model, complete=result["trajectory"] is not None,
                calls=sum("request" in x for x in exchanges),
                totals=totals([x["trace"] for x in exchanges]))


def run_models(old, tasks, bars, frozen, plan, folder, cap, checkpoint, send):
    """One locked journal. A new model must account for all preceding calls."""
    spent = Decimal(0)
    comparisons = []
    for i, model in enumerate(plan["models"], 1):
        remaining = max(Decimal(0), Decimal(str(cap)) - spent)
        agent = Agent(old, float(remaining), lambda cost: checkpoint(spent + cost), send,
                      model=model, timeout=plan["timeout"], prompt_version=SCHEMA)
        result = p.run_pilot(tasks, bars, agent, frozen_news=frozen, finish_parent=True)
        spent += agent._spent
        checkpoint(spent)
        comparison = aggregate(result, model)
        comparisons.append(comparison)
        subdir = folder / f"model_{i}"
        subdir.mkdir(mode=0o700)
        p.save(subdir, dict(result, model=model))
        print(json.dumps(dict(model=model, decision=comparison["decision"],
                              reason=comparison["reason"], calls=comparison["calls"])), flush=True)
        if comparison["reason"] in {"usage_over_limit", "context_mismatch", "budget_exceeded",
                                     "missing_credential", "invalid_usage"}:
            break
    complete = len(comparisons) == len(plan["models"]) and all(r["complete"] for r in comparisons)
    summary = dict(arm="Audit-Gated RSI", plan_sha256=fingerprint(plan), complete=complete,
                   estimated_cost_rmb=float(spent), results=comparisons)
    p.save(folder, {"summary_multimodel_sanitized": summary})
    return summary


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("legacy_run", nargs="?", default=ARCHIVE)
    cli.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--live", action="store_true")
    cli.add_argument("--expect-sha256")
    cli.add_argument("--budget-cap", type=float, default=10.0)
    cli.add_argument("--timeout", type=float, default=60.0)
    args = cli.parse_args(argv)
    try:
        require(len(set(args.models)) == len(args.models), "duplicate model")
        require(0 < p.pit.number(args.budget_cap) <= p.HARD_CAP and p.pit.number(args.timeout) > 0,
                "invalid limits")
        require(args.legacy_run == ARCHIVE, "wrong archive")
        if args.live or args.expect_sha256 is not None:
            require(args.expect_sha256 == SHA256, "wrong fingerprint")
        old, actual = paired.archive(ARCHIVE)
        require(actual == SHA256, "archive changed")
        bars, reports = p.load_panel(paired.panel_path(old["settings"]["snapshot"]))
        tasks = p.build_tasks(bars, reports)
        frozen, checks = paired.preflight(old, tasks, bars)
        plan = plan_for(old, checks, args.models, args.timeout, args.budget_cap)
        print(json.dumps(dict(dry_run=not args.live, api_calls=0, plan_sha256=fingerprint(plan),
                              **{k: v for k, v in plan.items() if k != "code_sha256"})), flush=True)
        if not args.live:
            return 0
        require(os.getenv("SILICONFLOW_API_KEY", "").strip(), "missing credential")
        with p.shared_budget(args.budget_cap, namespace=NAMESPACE) as (cap, checkpoint):
            folder = p.private_dir(NAMESPACE) / (p.now().strftime("%Y%m%dT%H%M%S-") + uuid.uuid4().hex[:10])
            folder.mkdir(mode=0o700)
            p.save(folder, dict(plan=plan, available_rmb=cap))
            summary = run_models(old, tasks, bars, frozen, plan, folder, cap, checkpoint, llm._send)
        print(json.dumps(dict(run_id=folder.name, complete=summary["complete"],
                              estimated_cost_rmb=summary["estimated_cost_rmb"])))
        return int(not summary["complete"])
    except Exception as exc:
        print(json.dumps(dict(status="incomplete", error_type=type(exc).__name__)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
