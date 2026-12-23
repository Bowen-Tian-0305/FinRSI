"""No API or secrets required. All responses come from local test doubles."""
import io
import json
import os
import unittest
from unittest.mock import Mock, patch

from finrsi import llm_agent as llm
from finrsi.benchmark import fixture
from finrsi.metrics import evaluate


def prediction(**kwargs):
    data = dict(direction="down", prob_up=.3, rank_score=-.5, semantic_flags=[],
                counter_evidence="Positive growth", falsification_condition="Growth persists",
                claims=[dict(citation="B1.1-base", symbol="A", metric="profit_yoy", basis="quarter",
                             period_end="2024-12-31", value=5)])
    data.update(kwargs)
    return data


def response(content=None):
    return dict(usage=dict(prompt_tokens=100, completion_tokens=50),
                choices=[dict(message=dict(content=json.dumps(prediction()) if content is None else content))])


def client(transport, cap=1):
    return llm.LLMAgent(input_rate=1, output_rate=2, budget_cap_rmb=cap,
                        max_input_tokens=2048, max_tokens=256, transport=transport)


class AgentTests(unittest.TestCase):
    def setUp(self):
        guard = patch("socket.socket.connect", side_effect=AssertionError("network"))
        guard.start()
        self.addCleanup(guard.stop)
        self.task, self.rows, self.outcome = fixture()[0][0]
        self.now = self.outcome["settled_at"]

    def test_prompt_whitelist_and_feedback_clock(self):
        transport = Mock(return_value=response())
        agent = client(transport)
        result = agent.forecast(dict(self.task, close_h=999), self.rows)
        self.assertTrue(result["parse_ok"])
        url, body, timeout = transport.call_args.args
        self.assertEqual((url, timeout), ("https://api.siliconflow.cn/v1/chat/completions", 30))
        self.assertEqual(body["response_format"]["type"], "json_object")
        self.assertEqual(body["max_tokens"], 256)
        self.assertEqual(body["model"], llm.MODEL)
        for field in ("close_h", "decoy", "display_name", "Authorization"):
            self.assertNotIn(field, json.dumps(body))
        with self.assertRaises(ValueError):
            llm.settle(result, self.outcome, self.task["as_of"])
        settled = llm.settle(result, self.outcome, self.now)
        self.assertEqual(settled["quadrant"], "verified_hit")
        self.assertTrue(settled["allow_positive_memory"])
        self.assertAlmostEqual(evaluate([settled])["brier_score"], .09)
        trace = result["trace"]
        self.assertEqual(trace["input_tokens"], 100)
        self.assertEqual(trace["output_tokens"], 50)
        self.assertEqual(trace["estimated_cost_rmb"], .0002)
        self.assertGreaterEqual(trace["latency_ms"], 0)
        self.assertEqual(len(trace["prompt_sha256"]), 64)
        self.assertIsNone(trace["error_type"])
        self.assertEqual(agent.forecast(self.task, self.rows)["trace"]["prompt_sha256"],
                         trace["prompt_sha256"])

    def test_any_bad_claim_blocks_positive_memory(self):
        good = prediction()["claims"][0]
        for wrong, error in [(dict(citation="B1.1-peer", symbol="B", value=-3), "wrong_symbol"),
                             (dict(symbol="B"), "wrong_symbol"), (dict(value=8), "wrong_value"),
                             (dict(citation="B1.1-decoy"), "not_yet_available")]:
            claims = [dict(good, **wrong), good]
            agent = client(Mock(return_value=response(json.dumps(prediction(claims=claims)))))
            result = llm.settle(agent.forecast(self.task, self.rows), self.outcome, self.now)
            self.assertIn(error, result["evidence_errors"])
            self.assertEqual(result["quadrant"], "lucky_hit")
            self.assertFalse(result["allow_positive_memory"])

    def test_semantic_hold_cannot_be_cleared(self):
        agent = client(Mock(return_value=response()))
        result = agent.forecast(dict(self.task, semantic_flags=["issuer"]), self.rows)
        self.assertEqual(result["review"]["gate_status"], "semantic_hold")
        self.assertFalse(llm.settle(result, self.outcome, self.now)["allow_positive_memory"])

    def test_strict_schema(self):
        claim = prediction()["claims"][0]
        for change in [dict(prob_up=True), dict(prob_up=-.1), dict(prob_up=1.01),
                       dict(rank_score=float("inf")), dict(direction="long"), dict(claims=[]),
                       dict(claims=[dict(claim, value=False)]), dict(claims=[dict(claim, symbol="")]),
                       dict(claims=[dict(claim, period_end="2024-02-31")]), dict(semantic_flags=[" "]),
                       dict(counter_evidence=[]), dict(falsification_condition=""), dict(extra=1)]:
            with self.assertRaises(ValueError):
                llm.parse_prediction(json.dumps(prediction(**change)))
        with self.assertRaises(ValueError):
            llm.parse_prediction('{"direction":"up",' + json.dumps(prediction())[1:])

    def test_bad_json_charged_no_retry_no_drop(self):
        transport = Mock(return_value=response("invalid"))
        agent = client(transport)
        result = agent.forecast(self.task, self.rows)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(agent.spent_rmb, .0002)
        self.assertFalse(result["parse_ok"])
        self.assertEqual(result["trace"]["error_type"], "invalid_prediction")
        self.assertEqual(agent.traces, [result["trace"]])
        metrics = evaluate([llm.settle(result, None, None)])
        self.assertEqual((metrics["n"], metrics["parse_failures"], metrics["direction_accuracy"]), (1, 1, 0))
        self.assertIsNone(metrics["rank_ic"])

    def test_reserve_before_call(self):
        transport = Mock(return_value=response())
        agent = client(transport, .00256)
        self.assertTrue(agent.forecast(self.task, self.rows)["parse_ok"])
        self.assertEqual(agent.forecast(self.task, self.rows)["trace"]["error_type"], "budget_exceeded")
        self.assertFalse(client(transport, 0).forecast(self.task, self.rows)["parse_ok"])
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(len(agent.traces), 2)
        with self.assertRaises(ValueError):
            client(transport, float("nan"))

    def test_missing_or_impossible_usage(self):
        for reply, error in [({}, "invalid_usage"),
                             (dict(usage=dict(prompt_tokens=2049, completion_tokens=50)), "usage_over_limit")]:
            transport = Mock(return_value=reply)
            agent = client(transport, .00256 if not reply else 1)
            self.assertEqual(agent.forecast(self.task, self.rows)["trace"]["error_type"], error)
            self.assertEqual(agent.forecast(self.task, self.rows)["trace"]["error_type"], "budget_exceeded")
            self.assertEqual(transport.call_count, 1)

    def test_transport_failure_sanitized_and_reserved(self):
        marker = os.urandom(16).hex()
        transport = Mock(side_effect=TimeoutError(marker))
        with patch.dict(os.environ, SILICONFLOW_API_KEY=marker):
            agent = client(transport)
            result = agent.forecast(self.task, self.rows)
        self.assertEqual(result["trace"]["error_type"], "transport_error")
        self.assertEqual(agent.spent_rmb, .00256)
        self.assertNotIn(marker, json.dumps([result, agent.traces, transport.call_args.args]))

    def test_urllib_mock_only_and_missing_credential(self):
        marker = os.urandom(16).hex()
        with patch.dict(os.environ, {}, clear=True), patch.object(llm, "urlopen") as send:
            agent = client(None)
            self.assertEqual(agent.forecast(self.task, self.rows)["trace"]["error_type"], "missing_credential")
            send.assert_not_called()
            os.environ["SILICONFLOW_API_KEY"] = marker
            send.return_value = io.BytesIO(json.dumps(response()).encode())
            result = agent.forecast(self.task, self.rows)
            self.assertTrue(result["parse_ok"])
            request, = send.call_args.args
            self.assertTrue(request.get_header("Authorization") == "Bearer " + marker)
            self.assertNotIn(marker, request.data.decode())
            self.assertNotIn(marker, json.dumps([result, agent.traces]))

    def test_oversized_prompt_and_invalid_input(self):
        transport = Mock()
        agent = client(transport)
        for task, reason in [(dict(self.task, symbol="A"*3000), "prompt_too_large"), ({}, "invalid_input")]:
            self.assertEqual(agent.forecast(task, self.rows)["trace"]["error_type"], reason)
        self.assertEqual(len(agent.traces), 2)
        transport.assert_not_called()

    def test_enum_prompt_merges_trusted_conflicts(self):
        item = prediction(uncertainty_notes=["Market noise"], semantic_conflicts=[])
        del item["semantic_flags"]
        send = Mock(return_value=response(json.dumps(item)))
        agent = llm.LLMAgent(input_rate=1, output_rate=2, budget_cap_rmb=1,
                             schema_mode="v2_enum", transport=send)
        result = agent.forecast(self.task, self.rows)
        self.assertTrue(result["review"]["evidence_ok"])
        conflict = dict(citation="B1.1-base", code="ambiguous_issuer", reason="Guarantee")
        task = dict(self.task, semantic_conflicts=[conflict], uncertainty_notes=["Macro"])
        result = agent.forecast(task, self.rows)
        self.assertEqual(result["review"]["gate_status"], "semantic_hold")
        self.assertEqual(result["review"]["uncertainty_notes"], ["Macro", "Market noise"])
        self.assertEqual(result["review"]["semantic_conflicts"], [conflict])
        self.assertFalse(llm.settle(result, self.outcome, self.now)["allow_positive_memory"])

    def test_conflict_binding_and_legacy_fail_closed(self):
        issue = dict(citation="B1.1-base", code="new", reason="specific conflict")
        item = prediction(uncertainty_notes=[], semantic_conflicts=[issue])
        send = Mock(return_value=response(json.dumps(item)))
        result = client(send).forecast(self.task, self.rows)
        self.assertTrue(result["parse_ok"])
        self.assertEqual(result["review"]["gate_status"], "semantic_hold")
        self.assertIn("unknown_conflict_code", result["review"]["semantic_flags"])
        for change in [dict(uncertainty_notes=[1]), dict(semantic_conflicts="None"),
                       dict(semantic_conflicts=[dict(issue, citation="unrelated")]),
                       dict(semantic_conflicts=[dict(issue, reason="")])]:
            with self.assertRaises(ValueError):
                llm.parse_prediction(json.dumps(dict(item, **change)))
        with self.assertRaises(ValueError):
            llm.parse_prediction(json.dumps(prediction()), schema_mode="v2_enum")
        with self.assertRaises(ValueError):
            llm.LLMAgent(input_rate=1, output_rate=1, schema_mode="other")

    def test_conflict_does_not_hide_bad_claim_in_multi_claim_response(self):
        good = prediction()["claims"][0]
        issue = dict(citation=good["citation"], code="unverified_event_stage", reason="Stage")
        item = prediction(claims=[dict(good, value=123), good], semantic_conflicts=[issue])
        result = client(Mock(return_value=response(json.dumps(item)))).forecast(self.task, self.rows)
        self.assertEqual(result["review"]["gate_status"], "deterministic_reject")
        self.assertEqual(result["review"]["evidence_errors"], ["wrong_value"])
