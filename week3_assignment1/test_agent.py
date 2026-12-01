"""Loop tests with a scripted model. No network and no real model needed."""
import copy
import json
import unittest
from dataclasses import replace

from loop import ModelReply, run_agent
from tools import build_tools

NOTICE_TEXT = "Domain example.com expires on 14 January 2027."
CORPUS = [{"id": "n42", "title": "Expiry notice", "category": "expiry", "text": NOTICE_TEXT}]


class ScriptedModel:
    """Returns prepared replies in order and keeps a deep copy of every request."""

    def __init__(self, *replies):
        self.replies = [json.dumps(r) for r in replies]
        self.requests = []

    def complete(self, messages):
        self.requests.append(copy.deepcopy(messages))
        return ModelReply(self.replies[len(self.requests) - 1])


def tool_call(tool, **arguments):
    return {"type": "tool_call", "tool": tool, "arguments": arguments}


def final(answer):
    return {"type": "final_answer", "answer": answer}


def tools_with_handler(handler):
    tools = build_tools(CORPUS)
    tools["get_notice"] = replace(tools["get_notice"], handler=handler)
    return tools


def observation(message):
    prefix = "Observation: "
    assert message["content"].startswith(prefix), message
    return json.loads(message["content"][len(prefix):])


class AgentLoopTest(unittest.TestCase):
    def test_malformed_reply_does_not_run_the_handler(self):
        calls = []
        tools = tools_with_handler(lambda **kwargs: calls.append(kwargs))
        model = ScriptedModel(tool_call("get_notice"))  # notice_id is missing

        record = run_agent(model, tools, "t", "Read n42", max_steps=3)

        self.assertEqual(calls, [])
        self.assertEqual(record["status"], "malformed_reply")
        self.assertIn("notice_id", record["error"])
        self.assertIsNone(record["final_answer"])
        self.assertEqual((record["steps"], record["tool_calls"]), (1, 0))
        self.assertEqual(len(model.requests), 1)

    def test_tool_exception_becomes_an_observation_and_retry_succeeds(self):
        outcomes = [TimeoutError("tool timed out"), {"id": "n42", "text": NOTICE_TEXT}]

        def flaky(notice_id):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        model = ScriptedModel(tool_call("get_notice", notice_id="n42"),
                              tool_call("get_notice", notice_id="n42"),
                              final("2027-01-14"))

        record = run_agent(model, tools_with_handler(flaky), "t", "Deadline of n42?", max_steps=5)

        first = observation(model.requests[1][-1])
        self.assertFalse(first["ok"])
        self.assertIn("TimeoutError", first["error"])
        second = observation(model.requests[2][-1])
        self.assertTrue(second["ok"])
        self.assertEqual(second["result"]["text"], NOTICE_TEXT)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["final_answer"], "2027-01-14")
        self.assertEqual((record["steps"], record["tool_calls"]), (3, 2))

    def test_step_cap_stops_before_the_final_reply(self):
        model = ScriptedModel(tool_call("get_notice", notice_id="n42"),
                              tool_call("get_notice", notice_id="n42"),
                              final("must never be used"))

        record = run_agent(model, build_tools(CORPUS), "t", "Read n42", max_steps=2)

        self.assertEqual(record["status"], "step_limit")
        self.assertEqual(len(model.requests), 2)
        self.assertIsNone(record["final_answer"])
        self.assertEqual((record["steps"], record["tool_calls"]), (2, 2))
        self.assertTrue(observation(model.requests[1][-1])["ok"])


if __name__ == "__main__":
    unittest.main()
