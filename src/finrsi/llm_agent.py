"""One-shot structured forecasts. Inject transport(url, payload, timeout) for replay."""
import hashlib
import json
import os
import time
from decimal import Decimal
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from . import audit_gate
from .pit_guard import code, day, number, visible_history

BASE_URL = "https://api.siliconflow.cn/v1"
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
SYSTEM_BASE = """Return one JSON object only. Use only supplied visible facts. Required fields:
direction ("up", "down" or "flat"), prob_up (number 0..1), rank_score (number),
claims (nonempty array of {citation: fact id, symbol, metric, basis, period_end: YYYY-MM-DD,
value: number}), counter_evidence (nonempty string), falsification_condition (nonempty string),
"""
SYSTEM = SYSTEM_BASE + "semantic_flags (array of nonempty strings, empty if none). No extra fields."
SYSTEM_ENUM = SYSTEM_BASE + (
    "uncertainty_notes (array of nonempty strings for general market randomness only), "
    "semantic_conflicts (array of {code, citation: claim fact id, reason: specific nonempty "
    "explanation}). Allowed codes: " + ", ".join(audit_gate.CONFLICT_CODES) +
    ". Use [] when absent. Never put evidence conflicts in notes. No extra fields."
)
SYSTEM_DECOUPLED = SYSTEM_BASE + (
    "uncertainty_notes (array of nonempty strings for uncertainty and limitations, "
    "use [] when absent). No extra fields."
)
PROMPTS = {"v1_legacy": SYSTEM, "v2_enum": SYSTEM_ENUM, "v3_decoupled": SYSTEM_DECOUPLED}
SEMANTIC = {"semantic_flags", "uncertainty_notes", "semantic_conflicts"}
FIELDS = {"direction", "prob_up", "rank_score", "claims", "counter_evidence",
          "falsification_condition"}
CLAIM = {"citation", "symbol", "metric", "basis", "period_end", "value"}


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def parse_prediction(content, schema_mode="auto"):
    if not isinstance(content, str):
        raise ValueError("expected JSON text")
    data = json.loads(content, object_pairs_hook=_unique)
    if not isinstance(data, dict) or not FIELDS <= data.keys() <= FIELDS | SEMANTIC:
        raise ValueError("invalid forecast fields")
    legacy = "semantic_flags" in data
    structured = {"uncertainty_notes", "semantic_conflicts"} <= data.keys()
    decoupled = data.keys() == FIELDS | {"uncertainty_notes"}
    if not {"auto": legacy or structured or decoupled, "v1_legacy": legacy,
            "v2_enum": structured, "v3_decoupled": decoupled}.get(schema_mode, False):
        raise ValueError("missing semantic fields")
    if data["direction"] not in ("up", "down", "flat") or not 0 <= number(data["prob_up"]) <= 1:
        raise ValueError("invalid prediction")
    number(data["rank_score"])
    if not _text(data["counter_evidence"]) or not _text(data["falsification_condition"]):
        raise ValueError("missing challenge")
    audit_gate.semantic_fields(data)
    if not isinstance(data["claims"], list) or not data["claims"]:
        raise ValueError("expected claims")
    for claim in data["claims"]:
        if not isinstance(claim, dict) or set(claim) != CLAIM:
            raise ValueError("invalid claim fields")
        for field in ("citation", "symbol", "metric", "basis"):
            code(claim[field])
        day(claim["period_end"])
        number(claim["value"])
    citations = {c["citation"] for c in data["claims"]}
    if any(c["citation"] not in citations for c in data.get("semantic_conflicts", [])):
        raise ValueError("conflict without matching claim")
    return data


def _send(url, payload, timeout):
    credential = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not credential:
        raise _MissingCredential
    request = Request(url, data=_json(payload).encode(), headers={"Content-Type": "application/json"})
    request.add_unredirected_header("Authorization", "Bearer " + credential)
    with urlopen(request, timeout=timeout) as response:
        return json.load(response, object_pairs_hook=_unique)


class _MissingCredential(Exception):
    pass


class LLMAgent:
    """Budget is per instance. Supply verified upper-bound tariffs in RMB per million tokens."""

    def __init__(self, *, input_rate, output_rate, budget_cap_rmb=0, model=MODEL,
                 base_url=BASE_URL, max_input_tokens=8192, max_tokens=1024, timeout=30,
                 transport=None, schema_mode="v1_legacy"):
        if schema_mode not in PROMPTS:
            raise ValueError("invalid schema mode")
        self.schema_mode = schema_mode
        parsed = urlsplit(base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.query or parsed.fragment or not _text(model) or number(timeout) <= 0):
            raise ValueError("invalid endpoint or model")
        if any(type(n) is not int or n <= 0 for n in (max_input_tokens, max_tokens)):
            raise ValueError("invalid token limits")
        if number(input_rate) <= 0 or number(output_rate) <= 0 or number(budget_cap_rmb) < 0:
            raise ValueError("invalid budget or rates")
        self.model, self.url = model, base_url.rstrip("/") + "/chat/completions"
        self._rates = Decimal(str(input_rate)), Decimal(str(output_rate))
        self._cap = Decimal(str(budget_cap_rmb))
        self._spent = Decimal(0)
        self._limits = max_input_tokens, max_tokens
        self._timeout = timeout
        self._transport = _send if transport is None else transport
        self._lock = Lock()
        self._halted = False
        self.traces = []

    @property
    def spent_rmb(self):
        return float(self._spent)

    def _cost(self, inputs, outputs):
        return (self._rates[0] * inputs + self._rates[1] * outputs) / 1_000_000

    def _call(self, messages, trace):
        prompt = _json(messages).encode()
        trace["prompt_sha256"] = hashlib.sha256(prompt).hexdigest()
        # Require a conservative byte bound plus chat-template allowance before dispatch.
        if len(prompt) + 256 > self._limits[0]:
            trace["error_type"] = "prompt_too_large"
            return None
        reserve = self._cost(*self._limits)
        if self._halted or self._spent + reserve > self._cap:
            trace["error_type"] = "budget_exceeded"
            return None
        payload = dict(model=self.model, messages=messages, max_tokens=self._limits[1],
                       temperature=0, response_format={"type": "json_object"})
        self._spent += reserve
        trace.update(input_tokens=None, output_tokens=None, estimated_cost_rmb=float(reserve))
        try:
            response = self._transport(self.url, payload, self._timeout)
        except _MissingCredential:
            self._spent -= reserve
            trace.update(input_tokens=0, output_tokens=0, estimated_cost_rmb=0,
                         error_type="missing_credential")
            return None
        except Exception:
            # Never persist exception text, headers or the response body.
            trace["error_type"] = "transport_error"
            return None

        trace["error_type"] = "invalid_usage"
        usage = response["usage"]
        inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
        if type(inputs) is not int or inputs <= 0 or type(outputs) is not int or outputs < 0:
            return None
        cost = self._cost(inputs, outputs)
        self._spent += cost - reserve
        trace.update(input_tokens=inputs, output_tokens=outputs, estimated_cost_rmb=float(cost))
        if inputs > self._limits[0] or outputs > self._limits[1]:
            self._halted = True
            trace["error_type"] = "usage_over_limit"
            return None
        trace["error_type"] = "invalid_response"
        choice, = response["choices"]
        if choice.get("finish_reason", "stop") != "stop":
            return None
        content = choice["message"]["content"]
        trace["error_type"] = "invalid_prediction"
        return parse_prediction(content, self.schema_mode)

    def forecast(self, task, rows, *, buffer_seconds=0):
        """No outcome input. Join trusted flags and reject if any claim fails the gate."""
        with self._lock:
            start = time.monotonic_ns()
            trace = dict(model=self.model, prompt_sha256=None, input_tokens=0, output_tokens=0,
                         latency_ms=0, estimated_cost_rmb=0, parse_ok=False, error_type="invalid_input")
            try:
                target = dict(symbol=code(task["symbol"]), as_of=task["as_of"],
                              horizon_sessions=task["horizon_sessions"])
                h = target["horizon_sessions"]
                if type(h) is not int or h not in (5, 20):
                    raise ValueError("invalid horizon")
                decoupled = self.schema_mode == "v3_decoupled"
                if decoupled:
                    external = audit_gate.external_conflicts(task.get("context_conflicts", []))
                else:
                    trusted = audit_gate.semantic_fields(task)
                rows = list(rows)
                visible = visible_history(rows, target["as_of"], buffer_seconds)
                messages = [dict(role="system", content=PROMPTS[self.schema_mode]),
                            dict(role="user", content=_json(dict(target, facts=visible)))]
                prediction = self._call(messages, trace)
                if prediction is not None:
                    trace["error_type"] = "audit_error"
                    forecast = dict(target, **prediction)
                    if decoupled:
                        forecast["context_conflicts"] = external
                    else:
                        for key, values in trusted.items():
                            forecast[key] = values + prediction.get(key, [])
                        forecast["semantic_flags"] = list(dict.fromkeys(forecast["semantic_flags"]))
                    errors = []
                    for claim in prediction["claims"]:
                        review = audit_gate.assess(rows, dict(forecast, claim=claim), buffer_seconds)
                        errors.extend(review["evidence_errors"])
                        if claim["symbol"] != target["symbol"]:
                            errors.append("wrong_symbol")
                    if errors:
                        review.update(evidence_errors=list(dict.fromkeys(errors)),
                                      gate_status="deterministic_reject", evidence_ok=False)
                    trace.update(parse_ok=True, error_type=None)
                    return dict(parse_ok=True, forecast=forecast, review=review, trace=trace)
            except (KeyError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
                pass  # Stage-specific failure recorded below, without untrusted text.
            finally:
                trace["latency_ms"] = (time.monotonic_ns() - start) / 1_000_000
                self.traces.append(trace.copy())
            return dict(parse_ok=False, allow_positive_memory=False, trace=trace)


def settle(result, outcome, now):
    """Failed attempts stay in the denominator without touching a label."""
    if not result["parse_ok"]:
        return result
    forecast = result["forecast"]
    audited = audit_gate.settle_review(forecast, result["review"], outcome, now)
    return dict(audited, parse_ok=True, prob_up=forecast["prob_up"],
                rank_score=forecast["rank_score"], trace=result["trace"])
