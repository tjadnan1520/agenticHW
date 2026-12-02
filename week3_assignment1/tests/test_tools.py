"""Tests for the tool contracts: the input and output schemas, the three functions over the
real Class 2 corpus, and the validating executor (Lecture 03, slides-02 pp. 7-11).

Run with: python -m unittest -v tests.test_tools
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jsonschema import Draft202012Validator, validate  # noqa: E402

import schemas  # noqa: E402
from corpus import DEFAULT_CORPUS  # noqa: E402
from tools import TOOLS, build_registry, execute_tool, get_notice, list_notices, search_notices  # noqa: E402


class SchemaDefinitionTests(unittest.TestCase):
    def test_every_schema_is_a_valid_json_schema(self):
        for name in dir(schemas):
            value = getattr(schemas, name)
            if name.endswith("_SCHEMA"):
                with self.subTest(schema=name):
                    Draft202012Validator.check_schema(value)
        for spec in schemas.TOOL_SPECS:
            with self.subTest(tool=spec["name"]):
                Draft202012Validator.check_schema(spec["parameters"])

    def test_tool_definitions_have_lecture_shape(self):
        for spec in schemas.TOOL_SPECS:
            with self.subTest(tool=spec["name"]):
                self.assertEqual(set(spec), {"name", "description", "parameters"})
                params = spec["parameters"]
                self.assertEqual(params["type"], "object")
                self.assertFalse(params["additionalProperties"])
                self.assertTrue(set(params["required"]) <= set(params["properties"]))

    def test_registry_lists_exactly_the_three_tools(self):
        self.assertEqual(sorted(TOOLS), ["get_notice", "list_notices", "search_notices"])
        input_schema, function, output_schema = TOOLS["get_notice"]  # lecture tuple unpacking
        self.assertIs(input_schema, schemas.GET_NOTICE_TOOL["parameters"])
        self.assertIs(output_schema, schemas.GET_NOTICE_OUTPUT_SCHEMA)
        self.assertTrue(callable(function))

    def test_categories_in_schema_match_corpus(self):
        self.assertEqual(sorted(schemas.CATEGORIES), sorted(DEFAULT_CORPUS.categories()))


class FunctionTests(unittest.TestCase):
    def test_search_is_case_insensitive_and_sorted(self):
        result = search_notices("BYTEPRESS")
        self.assertEqual([r["notice_id"] for r in result["results"]], ["n06"])
        validate(instance=result, schema=schemas.SEARCH_NOTICES_OUTPUT_SCHEMA)

    def test_topic_search(self):
        ids = [r["notice_id"] for r in search_notices("suspend")["results"]]
        self.assertEqual(ids, ["n30", "n31", "n32", "n33", "n35"])

    def test_get_notice_returns_full_notice(self):
        result = get_notice("n01")
        self.assertEqual(result["category"], "expiry")
        self.assertIn("rahmantraders.com", result["text"])
        validate(instance=result, schema=schemas.GET_NOTICE_OUTPUT_SCHEMA)

    def test_list_is_bounded_and_filterable(self):
        self.assertEqual([r["notice_id"] for r in list_notices(5)["results"]], ["n01", "n02", "n03", "n04", "n05"])
        self.assertEqual([r["notice_id"] for r in list_notices(3, "payment")["results"]], ["n22", "n36", "n37"])
        self.assertEqual(list_notices(1000)["count"], 50)  # capped at MAX_LIST_LIMIT
        validate(instance=list_notices(1000), schema=schemas.LIST_NOTICES_OUTPUT_SCHEMA)


class ExecuteToolTests(unittest.TestCase):
    def test_valid_call_returns_validated_data(self):
        outcome = execute_tool("get_notice", {"notice_id": "n06"})
        self.assertTrue(outcome["ok"])
        self.assertIn("bytepress.dev", outcome["data"]["text"])

    def test_unknown_tool(self):
        outcome = execute_tool("delete_notice", {"notice_id": "n01"})
        self.assertEqual(outcome["error"]["code"], "UNKNOWN_TOOL")

    def test_invalid_arguments_are_rejected_before_the_function_runs(self):
        calls = []
        registry = build_registry()
        registry["list_notices"].function = lambda **kw: calls.append(kw) or list_notices(**kw)
        for arguments in [{}, {"limit": "2"}, {"limit": 0}, {"limit": 3, "category": "urgent"},
                          {"limit": 3, "extra": True}]:
            with self.subTest(arguments=arguments):
                outcome = execute_tool("list_notices", arguments, registry)
                self.assertEqual(outcome["error"]["code"], "INVALID_ARGUMENTS")
                self.assertTrue(outcome["error"]["retryable"])
        self.assertEqual(calls, [])

    def test_whitespace_query_and_bad_id_are_invalid(self):
        self.assertEqual(execute_tool("search_notices", {"query": "   "})["error"]["code"], "INVALID_ARGUMENTS")
        self.assertEqual(execute_tool("get_notice", {"notice_id": "N-042"})["error"]["code"], "INVALID_ARGUMENTS")

    def test_well_formed_but_missing_notice(self):
        outcome = execute_tool("get_notice", {"notice_id": "n99"})
        self.assertEqual(outcome["error"], {
            "code": "NOTICE_NOT_FOUND",
            "message": "No notice with id 'n99' exists in the corpus.",
            "retryable": False,
        })

    def test_timeout_becomes_retryable_error(self):
        registry = build_registry()

        def slow(notice_id):
            raise TimeoutError()

        registry["get_notice"].function = slow
        outcome = execute_tool("get_notice", {"notice_id": "n01"}, registry)
        self.assertEqual(outcome["error"]["code"], "TEMPORARY_TIMEOUT")
        self.assertTrue(outcome["error"]["retryable"])

    def test_output_outside_contract_is_invalid_tool_output(self):
        registry = build_registry()
        registry["get_notice"].function = lambda notice_id: {"status": True}
        outcome = execute_tool("get_notice", {"notice_id": "n01"}, registry)
        self.assertEqual(outcome["error"]["code"], "INVALID_TOOL_OUTPUT")

    def test_unexpected_exception_becomes_tool_error(self):
        registry = build_registry()
        registry["search_notices"].function = lambda query: 1 / 0
        outcome = execute_tool("search_notices", {"query": "x"}, registry)
        self.assertEqual(outcome["error"]["code"], "TOOL_ERROR")
        self.assertIn("ZeroDivisionError", outcome["error"]["message"])


if __name__ == "__main__":
    unittest.main()


class ModelReplySchemaTests(unittest.TestCase):
    def test_accepts_valid_replies_and_rejects_bad_arguments(self):
        from jsonschema import ValidationError
        good = [
            {"type": "tool_call", "name": "get_notice", "arguments": {"notice_id": "n01"}},
            {"type": "tool_call", "name": "list_notices", "arguments": {"limit": 3, "category": "payment"}},
            {"type": "final", "answer": {"notice_ids": [], "deadline": None, "text": "No such notice."}},
        ]
        for reply in good:
            validate(instance=reply, schema=schemas.MODEL_REPLY_SCHEMA)
        bad = [
            {"type": "tool_call", "name": "get_notice", "arguments": {}},
            {"type": "tool_call", "name": "list_notices", "arguments": {"category": "payment"}},
            {"type": "tool_call", "name": "delete_notice", "arguments": {}},
        ]
        for reply in bad:
            with self.subTest(reply=reply), self.assertRaises(ValidationError):
                validate(instance=reply, schema=schemas.MODEL_REPLY_SCHEMA)
