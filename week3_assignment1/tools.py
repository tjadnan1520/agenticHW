"""The three notice tools, the allowlisted registry, and the validating executor.

Follows the "registry and input validation" and "execution and output validation" code
from Lecture 03 (slides-02, pp. 7-8):

    TOOLS = {name: (input_schema, function, output_schema)}

    def execute_tool(name, arguments):
        unknown name                -> UNKNOWN_TOOL error
        arguments fail input schema -> INVALID_ARGUMENTS error
        result = function(**arguments)
        result fails output schema  -> INVALID_TOOL_OUTPUT error
        return result

This version extends the lecture's executor in two ways:

* Errors use the Lecture-03/schema_notice.py shape, ``{"code", "message", "retryable"}``,
  instead of a bare string.
* Exceptions raised by a tool become error observations instead of crashing the loop:
  TimeoutError becomes TEMPORARY_TIMEOUT (retryable), ToolError carries its own code
  (for example NOTICE_NOT_FOUND), and any other exception becomes TOOL_ERROR.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

from jsonschema import ValidationError, validate

from corpus import DEFAULT_CORPUS, Corpus
from schemas import (
    GET_NOTICE_OUTPUT_SCHEMA,
    GET_NOTICE_TOOL,
    LIST_NOTICES_OUTPUT_SCHEMA,
    LIST_NOTICES_TOOL,
    MAX_LIST_LIMIT,
    SEARCH_NOTICES_OUTPUT_SCHEMA,
    SEARCH_NOTICES_TOOL,
)


class ToolError(Exception):
    """An expected, in-contract tool failure that becomes a structured error observation."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------------------
# The Python functions. Each takes keyword arguments matching its input schema and
# returns a dict matching its output schema (see schemas.py).
# ---------------------------------------------------------------------------------------
def search_notices(query: str, *, corpus: Corpus = DEFAULT_CORPUS) -> dict[str, Any]:
    """search_notices(query: str) -> {"query", "count", "results": [{"notice_id", "title"}]}"""
    needle = query.strip().lower()
    results = [
        {"notice_id": n["id"], "title": n["title"]}
        for n in sorted(corpus.all(), key=lambda n: n["id"])
        if needle in n["title"].lower() or needle in n["text"].lower()
    ]
    return {"query": query.strip(), "count": len(results), "results": results}


def get_notice(notice_id: str, *, corpus: Corpus = DEFAULT_CORPUS) -> dict[str, Any]:
    """get_notice(notice_id: str) -> {"notice_id", "title", "category", "text"}

    Raises ToolError(NOTICE_NOT_FOUND) for a well-formed ID that is not in the corpus.
    """
    notice = corpus.get(notice_id)
    if notice is None:
        raise ToolError("NOTICE_NOT_FOUND", f"No notice with id '{notice_id}' exists in the corpus.")
    return {
        "notice_id": notice["id"],
        "title": notice["title"],
        "category": notice["category"],
        "text": notice["text"],
    }


def list_notices(limit: int, category: str | None = None, *, corpus: Corpus = DEFAULT_CORPUS) -> dict[str, Any]:
    """list_notices(limit: int, category?: str) -> {"category", "count", "results": [...]}"""
    pool = sorted(corpus.all(), key=lambda n: n["id"])
    if category is not None:
        pool = [n for n in pool if n["category"] == category]
    results = [{"notice_id": n["id"], "title": n["title"]} for n in pool[: min(limit, MAX_LIST_LIMIT)]]
    return {"category": category, "count": len(results), "results": results}


# ---------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------
@dataclass
class RegisteredTool:
    """One registry entry: the lecture's (input_schema, function, output_schema) triple,
    plus the full tool definition (name, description, parameters) shown to the model."""

    spec: dict[str, Any]
    function: Callable[..., dict[str, Any]]
    output_schema: dict[str, Any]

    @property
    def name(self) -> str:
        return self.spec["name"]

    @property
    def input_schema(self) -> dict[str, Any]:
        return self.spec["parameters"]

    def __iter__(self):  # allows `input_schema, function, output_schema = TOOLS[name]`
        return iter((self.input_schema, self.function, self.output_schema))


def build_registry(corpus: Corpus = DEFAULT_CORPUS) -> dict[str, RegisteredTool]:
    """Builds a fresh allowlisted registry over `corpus`. Tests replace `.function` on an
    entry to script tool behaviour (for example, raising TimeoutError once)."""
    return {
        "search_notices": RegisteredTool(
            SEARCH_NOTICES_TOOL, partial(search_notices, corpus=corpus), SEARCH_NOTICES_OUTPUT_SCHEMA),
        "get_notice": RegisteredTool(
            GET_NOTICE_TOOL, partial(get_notice, corpus=corpus), GET_NOTICE_OUTPUT_SCHEMA),
        "list_notices": RegisteredTool(
            LIST_NOTICES_TOOL, partial(list_notices, corpus=corpus), LIST_NOTICES_OUTPUT_SCHEMA),
    }


TOOLS = build_registry()  # the default registry over the Class 2 corpus


# ---------------------------------------------------------------------------------------
# Validation and execution
# ---------------------------------------------------------------------------------------
def _error(code: str, message: str, retryable: bool) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message, "retryable": retryable}}


def validate_arguments(tool: RegisteredTool, arguments: Any) -> str | None:
    """Returns None if `arguments` satisfy the tool's input schema, else the reason."""
    try:
        validate(instance=arguments, schema=tool.input_schema)
    except ValidationError as exc:
        where = "/".join(str(p) for p in exc.absolute_path)
        return f"{tool.name}: {exc.message}" + (f" (at '{where}')" if where else "")
    return None


def execute_tool(name: str, arguments: Any, registry: dict[str, RegisteredTool] | None = None) -> dict[str, Any]:
    """Runs one tool call and returns ``{"ok": True, "data": result}`` or
    ``{"ok": False, "error": {"code", "message", "retryable"}}``. Never raises for a tool
    failure; the caller turns the return value into a tool_result observation."""
    registry = TOOLS if registry is None else registry
    if name not in registry:
        return _error("UNKNOWN_TOOL", f"'{name}' is not a registered tool.", False)
    tool = registry[name]
    input_schema, function, output_schema = tool

    reason = validate_arguments(tool, arguments)
    if reason is not None:
        return _error("INVALID_ARGUMENTS", reason, True)

    try:
        result = function(**arguments)
    except TimeoutError as exc:
        return _error("TEMPORARY_TIMEOUT", str(exc) or "The notice service did not respond in time.", True)
    except ToolError as exc:
        return _error(exc.code, exc.message, exc.retryable)
    except Exception as exc:  # unexpected tool failure: report it instead of crashing the run
        return _error("TOOL_ERROR", f"{type(exc).__name__}: {exc}", False)

    try:
        validate(instance=result, schema=output_schema)
    except ValidationError as exc:
        return _error("INVALID_TOOL_OUTPUT", f"{name} returned data outside its contract: {exc.message}", False)
    return {"ok": True, "data": result}
