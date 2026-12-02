"""Scripted-LM tests for the real agent loop (Assignment 2). No network access or model
weights are needed:

    python -m unittest -v test_agent

ScriptedLM is the lecture's class (Lecture-03/completed_test.py), unchanged: it returns
prepared replies in order and keeps a deepcopy of every conversation it receives, so
``model.requests[1][-1]`` is the last message of the second model request.

Assignment 2's three required cases are marked REQUIRED. The lecture's four lab tests
(success, malformed reply, timeout then retry, step cap) are adapted to this agent's
tools and message format.

Class exercise (Lecture 03, slide 16): delete the line in loop.py that appends the tool
observation (``messages.append({"role": "tool", ...})``) and rerun this file. The
scripted model still returns its prepared answer, but the success and timeout tests
fail because ``model.requests[i][-1]`` is no longer the observation.
"""

import json
import unittest
from copy import deepcopy

from jsonschema import validate

from loop import CLASS1_LEDGER, ModelOutput, compact_record, run_agent, tool_call_log
from schemas import RUN_RECORD_SCHEMA, TOOL_RESULT_SCHEMA
from tools import build_registry


class ScriptedLM:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def __call__(self, messages):
        # Save the conversation as it looked at the time of this call.
        self.requests.append(deepcopy(messages))

        try:
            return next(self.replies)
        except StopIteration:
            raise AssertionError("The agent made an unexpected model call") from None


QUESTION = "When does the domain rahmantraders.com expire?"
NOTICE = {
    "notice_id": "n01",
    "title": "rahmantraders.com — expiry",
    "category": "expiry",
    "text": "Dear customer, your domain rahmantraders.com will expire on 14 January 2027.",
}
LOOKUP = {"type": "tool_call", "name": "get_notice", "arguments": {"notice_id": "n01"}}
ANSWER = {"notice_ids": ["n01"], "deadline": "2027-01-14", "text": "rahmantraders.com expires on 2027-01-14."}
FINAL = {"type": "final", "answer": ANSWER}


def ok_observation(call_id, data):
    return {"role": "tool", "content": {"type": "tool_result", "tool_call_id": call_id, "ok": True, "data": data}}


def registry_with_lookup(lookup):
    """The real registry, with get_notice's handler replaced by a fake."""
    registry = build_registry()
    registry["get_notice"].function = lookup
    return registry


class TestAgentLoop(unittest.TestCase):
    # --- Lecture lab test: success ------------------------------------------------------
    def test_successful_lookup_result_reaches_model(self):
        model = ScriptedLM([LOOKUP, FINAL])
        looked_up_ids = []

        def lookup(notice_id):
            looked_up_ids.append(notice_id)
            return NOTICE

        result = run_agent(QUESTION, model, registry=registry_with_lookup(lookup))

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_answer, ANSWER)
        self.assertEqual(looked_up_ids, ["n01"])
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(model.requests[1][-1], ok_observation("call_1", NOTICE))
        # the assistant's tool call, with its id, comes right before its observation
        self.assertEqual(model.requests[1][-2]["content"]["id"], "call_1")

    # --- REQUIRED: malformed reply ------------------------------------------------------
    def test_malformed_reply_missing_required_argument_never_runs_handler(self):
        # This tool request is missing the required notice_id argument.
        model = ScriptedLM([{"type": "tool_call", "name": "get_notice", "arguments": {}}, FINAL])
        handler_calls = []

        def lookup(**kwargs):
            handler_calls.append(kwargs)
            self.fail("The loop ran a tool with malformed arguments")

        result = run_agent(QUESTION, model, registry=registry_with_lookup(lookup))

        self.assertEqual(result.status, "malformed_reply")
        self.assertEqual(handler_calls, [])
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(result.tool_calls_requested, 1)
        self.assertEqual(result.tool_calls_executed, 0)
        self.assertIsNone(result.final_answer)
        self.assertIn("'notice_id' is a required property", result.steps[-1]["reason"])

    # --- REQUIRED: tool exception -------------------------------------------------------
    def test_tool_timeout_reaches_model_and_retry_succeeds(self):
        model = ScriptedLM([LOOKUP, LOOKUP, FINAL])
        looked_up_ids = []

        def lookup(notice_id):
            looked_up_ids.append(notice_id)
            if len(looked_up_ids) == 1:
                raise TimeoutError("The notice service took too long")
            return NOTICE

        result = run_agent(QUESTION, model, registry=registry_with_lookup(lookup), max_steps=5)

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_answer, ANSWER)
        self.assertEqual(looked_up_ids, ["n01", "n01"])
        self.assertEqual(result.tool_calls_executed, 2)
        self.assertEqual(result.model_steps, 3)
        self.assertEqual(len(model.requests), 3)
        # The second request ends with the timeout observation...
        self.assertEqual(model.requests[1][-1], {"role": "tool", "content": {
            "type": "tool_result", "tool_call_id": "call_1", "ok": False,
            "error": {"code": "TEMPORARY_TIMEOUT", "message": "The notice service took too long",
                      "retryable": True},
        }})
        # ...and the third ends with the successful observation of the retry.
        self.assertEqual(model.requests[2][-1], ok_observation("call_2", NOTICE))
        # the trace records both calls and their outcomes, in order
        self.assertEqual([s["outcome"] for s in result.steps], ["TEMPORARY_TIMEOUT", "ok", "valid_json"])

    # --- REQUIRED: step cap -------------------------------------------------------------
    def test_step_cap_prevents_a_third_model_call(self):
        model = ScriptedLM([LOOKUP, LOOKUP, FINAL])

        result = run_agent(QUESTION, model, registry=registry_with_lookup(lambda notice_id: NOTICE),
                           max_steps=2)

        self.assertEqual(result.status, "step_limit")
        self.assertEqual(result.model_steps, 2)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(result.tool_calls_executed, 2)
        self.assertIsNone(result.final_answer)
        self.assertEqual(next(model.replies), FINAL)  # the final reply was never used


class TestReplyValidation(unittest.TestCase):
    def test_unknown_tool_is_malformed(self):
        model = ScriptedLM([{"type": "tool_call", "name": "delete_notice", "arguments": {"notice_id": "n01"}}])
        self.assertEqual(run_agent(QUESTION, model).status, "malformed_reply")

    def test_wrong_argument_type_is_malformed(self):
        # Lecture slide "When input validation is missing": "2" instead of 2.
        model = ScriptedLM([{"type": "tool_call", "name": "list_notices", "arguments": {"limit": "2"}}])
        result = run_agent("List two notices.", model)
        self.assertEqual(result.status, "malformed_reply")
        self.assertEqual(result.tool_calls_executed, 0)

    def test_badly_formed_notice_id_is_malformed(self):
        model = ScriptedLM([{"type": "tool_call", "name": "get_notice", "arguments": {"notice_id": "N-042"}}])
        self.assertEqual(run_agent(QUESTION, model).status, "malformed_reply")

    def test_non_json_text_reply_is_malformed(self):
        model = ScriptedLM(["sure, let me check that for you"])
        self.assertEqual(run_agent(QUESTION, model).status, "malformed_reply")

    def test_json_text_reply_is_decoded(self):
        model = ScriptedLM([json.dumps(LOOKUP), json.dumps(FINAL)])
        result = run_agent(QUESTION, model)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_answer, ANSWER)

    def test_final_answer_with_wrong_shape_is_malformed(self):
        for bad in [
            {"type": "final", "answer": "2027-01-14"},  # a bare string, not the answer object
            {"type": "final", "answer": {"notice_ids": ["n01"], "deadline": "14 January 2027", "text": "x"}},
            {"type": "final", "answer": {"notice_ids": ["n01"], "text": "x"}},  # deadline missing
        ]:
            with self.subTest(reply=bad):
                self.assertEqual(run_agent(QUESTION, ScriptedLM([bad])).status, "malformed_reply")

    def test_model_supplied_call_id_is_kept(self):
        model = ScriptedLM([{**LOOKUP, "id": "lookup-1"}, FINAL])
        run_agent(QUESTION, model)
        self.assertEqual(model.requests[1][-1]["content"]["tool_call_id"], "lookup-1")


class TestStructuredFailure(unittest.TestCase):
    def test_missing_notice_is_a_structured_error_the_agent_can_report(self):
        missing_answer = {"notice_ids": [], "deadline": None, "text": "Notice n99 does not exist."}
        model = ScriptedLM([
            {"type": "tool_call", "name": "get_notice", "arguments": {"notice_id": "n99"}},
            {"type": "final", "answer": missing_answer},
        ])
        result = run_agent("What does notice n99 say?", model)

        observation = model.requests[1][-1]["content"]
        validate(instance=observation, schema=TOOL_RESULT_SCHEMA)
        self.assertFalse(observation["ok"])
        self.assertEqual(observation["error"]["code"], "NOTICE_NOT_FOUND")
        self.assertFalse(observation["error"]["retryable"])
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_answer, missing_answer)

    def test_tool_returning_data_outside_its_contract_becomes_invalid_tool_output(self):
        # Lecture slide "When output validation is missing".
        model = ScriptedLM([LOOKUP, FINAL])
        result = run_agent(QUESTION, model, registry=registry_with_lookup(lambda notice_id: {"status": True}))
        self.assertEqual(model.requests[1][-1]["content"]["error"]["code"], "INVALID_TOOL_OUTPUT")
        self.assertEqual(result.status, "completed")


class TestRunRecord(unittest.TestCase):
    def test_record_is_one_valid_json_line_with_usage_and_ledger_cost(self):
        usage = {"input_tokens": 600, "output_tokens": 90}
        model = ScriptedLM([ModelOutput(LOOKUP, usage), ModelOutput(FINAL, usage)])
        result = run_agent(QUESTION, model, task_id="notice-n01-expiry", run_id="run-001")
        record = result.to_record()

        validate(instance=record, schema=RUN_RECORD_SCHEMA)
        line = json.dumps(record, ensure_ascii=False)
        self.assertNotIn("\n", line)
        self.assertEqual(json.loads(line), record)
        self.assertEqual(record["usage"], {"input_tokens": 1200, "output_tokens": 180})
        expected_cost = (1200 * CLASS1_LEDGER["input_usd_per_million"]
                         + 180 * CLASS1_LEDGER["output_usd_per_million"]) / 1_000_000
        self.assertAlmostEqual(record["cost_usd"], expected_cost)
        self.assertEqual(record["model_steps"], 2)
        self.assertEqual(record["tool_calls_requested"], 1)
        self.assertEqual(record["tool_calls_executed"], 1)
        self.assertEqual([(s["step"], s["decision"], s["outcome"]) for s in record["steps"]],
                         [(1, "tool_call", "ok"), (2, "final", "valid_json")])

    def test_every_executed_call_is_logged_as_tool_call_and_tool_result(self):
        # Timeout, retry, final answer: the example run from Lecture-03/schema_notice.py.
        attempts = []

        def lookup(notice_id):
            attempts.append(notice_id)
            if len(attempts) == 1:
                raise TimeoutError("The notice service did not respond in time.")
            return NOTICE

        record = run_agent(QUESTION, ScriptedLM([LOOKUP, LOOKUP, FINAL]),
                           registry=registry_with_lookup(lookup), task_id="t", run_id="r").to_record()
        validate(instance=record, schema=RUN_RECORD_SCHEMA)  # steps embed both objects, schema-checked

        call_1, call_2 = tool_call_log(record)
        self.assertEqual(call_1["tool_call"], {"type": "tool_call", "id": "call_1", "name": "get_notice",
                                               "arguments": {"notice_id": "n01"}})
        self.assertEqual(call_1["tool_result"], {
            "type": "tool_result", "tool_call_id": "call_1", "ok": False,
            "error": {"code": "TEMPORARY_TIMEOUT", "message": "The notice service did not respond in time.",
                      "retryable": True}})
        self.assertEqual(call_1["outcome"], "TEMPORARY_TIMEOUT")
        self.assertEqual(call_2["tool_call"]["id"], "call_2")
        self.assertEqual(call_2["tool_result"], {"type": "tool_result", "tool_call_id": "call_2",
                                                 "ok": True, "data": NOTICE})
        self.assertEqual([c["run_id"] for c in (call_1, call_2)], ["r", "r"])  # the final step is not a call

    def test_compact_record_matches_the_lecture_example_shape(self):
        attempts = []

        def lookup(notice_id):
            attempts.append(notice_id)
            if len(attempts) == 1:
                raise TimeoutError("The notice service did not respond in time.")
            return NOTICE

        usage = {"input_tokens": 400, "output_tokens": 60}
        model = ScriptedLM([ModelOutput(LOOKUP, usage), ModelOutput(LOOKUP, usage), ModelOutput(FINAL, usage)])
        record = run_agent(QUESTION, model, registry=registry_with_lookup(lookup),
                           task_id="notice-042-deadline", run_id="run-002").to_record()
        compact = compact_record(record)

        self.assertEqual(compact["steps"], [
            {"step": 1, "decision": "tool_call", "call_id": "call_1", "outcome": "TEMPORARY_TIMEOUT"},
            {"step": 2, "decision": "tool_call", "call_id": "call_2", "outcome": "ok"},
            {"step": 3, "decision": "final", "outcome": "valid_json"},
        ])
        self.assertEqual({k: compact[k] for k in ("task_id", "run_id", "status", "model_steps",
                                                  "tool_calls_requested", "tool_calls_executed", "usage")},
                         {"task_id": "notice-042-deadline", "run_id": "run-002", "status": "completed",
                          "model_steps": 3, "tool_calls_requested": 2, "tool_calls_executed": 2,
                          "usage": {"input_tokens": 1200, "output_tokens": 180}})
        self.assertEqual(list(compact), ["task_id", "run_id", "status", "final_answer", "model_steps",
                                         "tool_calls_requested", "tool_calls_executed", "usage", "cost_usd",
                                         "wall_clock_ms", "steps"])

    def test_unavailable_usage_and_cost_are_null(self):
        result = run_agent(QUESTION, ScriptedLM([FINAL]))  # ScriptedLM reports no usage
        self.assertEqual(result.usage, {"input_tokens": None, "output_tokens": None})
        self.assertIsNone(result.cost_usd)
        validate(instance=result.to_record(), schema=RUN_RECORD_SCHEMA)

    def test_model_failure_is_a_handled_terminal_status(self):
        def broken_model(messages):
            raise ConnectionError("server unreachable")

        record = run_agent(QUESTION, broken_model).to_record()
        self.assertEqual(record["status"], "model_error")
        validate(instance=record, schema=RUN_RECORD_SCHEMA)


if __name__ == "__main__":
    unittest.main()
