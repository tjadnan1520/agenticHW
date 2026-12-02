"""JSON Schemas for every contract in the notice agent.

Follows Lecture 03 ("Tool Schemas in Raw Python" and "Three contracts in a tool-using
agent"):

1. Tool input   -- each tool's ``parameters`` schema: what the model may send.
2. Tool output  -- each tool's output schema: what the Python function must return.
3. Final answer -- FINAL_ANSWER_SCHEMA: the JSON shape a final reply must have before a
                   grader checks whether it is correct.

It also defines the shapes the runtime produces, following Lecture-03/schema_notice.py:
TOOL_CALL_SCHEMA (the model's structured tool request), TOOL_RESULT_SCHEMA (the
observation sent back with the call's id), and RUN_RECORD_SCHEMA (one JSONL line per
attempt).

A schema only defines the rules; ``jsonschema.validate`` applies them (see tools.py and
loop.py). Business rules, such as "this well-formed ID is not in the corpus", are
checked in Python.
"""

from __future__ import annotations

NOTICE_ID_PATTERN = "^n[0-9]{2}$"  # Class 2 corpus IDs: n01 .. n50
ISO_DATE_PATTERN = "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$"
CATEGORIES = ["expiry", "other", "payment", "renewal", "suspension", "transfer"]
MAX_LIST_LIMIT = 50

# ---------------------------------------------------------------------------------------
# 1. Tool input schemas (the tool definitions shown to the model)
# ---------------------------------------------------------------------------------------
SEARCH_NOTICES_TOOL = {
    "name": "search_notices",
    "description": (
        "Search the notice corpus by topic or keyword. Case-insensitive substring match "
        "on each notice's title and text. Returns every matching notice ID and title, "
        "sorted by notice_id."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Text to look for, such as 'suspend' or 'bytepress'.",
                "minLength": 1,
                "maxLength": 100,
                "pattern": "\\S",  # must contain at least one non-space character
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

GET_NOTICE_TOOL = {
    "name": "get_notice",
    "description": (
        "Fetch one notice by its ID and return its full text. A well-formed ID can still "
        "be missing from the corpus; that returns a NOTICE_NOT_FOUND error."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "notice_id": {
                "type": "string",
                "description": "The notice ID, such as 'n07'.",
                "pattern": NOTICE_ID_PATTERN,
            },
        },
        "required": ["notice_id"],
        "additionalProperties": False,
    },
}

LIST_NOTICES_TOOL = {
    "name": "list_notices",
    "description": (
        "List notices in notice_id order, optionally only one category. Returns at most "
        f"min(limit, {MAX_LIST_LIMIT}) notice IDs and titles."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": f"Maximum number of notices to return (values above {MAX_LIST_LIMIT} are capped).",
                "minimum": 1,
            },
            "category": {
                "type": "string",
                "description": "Optional category filter.",
                "enum": CATEGORIES,
            },
        },
        "required": ["limit"],
        "additionalProperties": False,
    },
}

TOOL_SPECS = [SEARCH_NOTICES_TOOL, GET_NOTICE_TOOL, LIST_NOTICES_TOOL]

# ---------------------------------------------------------------------------------------
# 2. Tool output schemas (what each Python function must return on success)
# ---------------------------------------------------------------------------------------
_NOTICE_SUMMARY = {
    "type": "object",
    "properties": {
        "notice_id": {"type": "string", "pattern": NOTICE_ID_PATTERN},
        "title": {"type": "string", "minLength": 1},
    },
    "required": ["notice_id", "title"],
    "additionalProperties": False,
}

SEARCH_NOTICES_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "count": {"type": "integer", "minimum": 0},
        "results": {"type": "array", "items": _NOTICE_SUMMARY},
    },
    "required": ["query", "count", "results"],
    "additionalProperties": False,
}

GET_NOTICE_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "notice_id": {"type": "string", "pattern": NOTICE_ID_PATTERN},
        "title": {"type": "string", "minLength": 1},
        "category": {"type": "string", "enum": CATEGORIES},
        "text": {"type": "string", "minLength": 1},
    },
    "required": ["notice_id", "title", "category", "text"],
    "additionalProperties": False,
}

LIST_NOTICES_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": ["string", "null"], "enum": CATEGORIES + [None]},
        "count": {"type": "integer", "minimum": 0, "maximum": MAX_LIST_LIMIT},
        "results": {"type": "array", "items": _NOTICE_SUMMARY, "maxItems": MAX_LIST_LIMIT},
    },
    "required": ["category", "count", "results"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------------------
# Tool calls and tool results (observations), as in Lecture-03/schema_notice.py
# ---------------------------------------------------------------------------------------
ERROR_CODES = [
    "TEMPORARY_TIMEOUT",    # the tool raised TimeoutError; retryable
    "NOTICE_NOT_FOUND",     # well-formed ID that is not in the corpus
    "INVALID_ARGUMENTS",    # arguments failed the input schema (execute_tool only)
    "UNKNOWN_TOOL",         # name not in the allowlisted registry (execute_tool only)
    "INVALID_TOOL_OUTPUT",  # the function returned data outside its output schema
    "TOOL_ERROR",           # any other exception raised by the tool
]

TOOL_ERROR_SCHEMA = {
    "type": "object",
    "properties": {
        "code": {"type": "string", "enum": ERROR_CODES},
        "message": {"type": "string"},
        "retryable": {"type": "boolean"},
    },
    "required": ["code", "message", "retryable"],
    "additionalProperties": False,
}

TOOL_CALL_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"const": "tool_call"},
        "id": {"type": "string", "minLength": 1},  # optional; the runtime assigns one if absent
        "name": {"type": "string", "minLength": 1},
        "arguments": {"type": "object"},
    },
    "required": ["type", "name", "arguments"],
    "additionalProperties": False,
}

TOOL_RESULT_SCHEMA = {
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "type": {"const": "tool_result"},
                "tool_call_id": {"type": "string", "minLength": 1},
                "ok": {"const": True},
                "data": {"type": "object"},
            },
            "required": ["type", "tool_call_id", "ok", "data"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "type": {"const": "tool_result"},
                "tool_call_id": {"type": "string", "minLength": 1},
                "ok": {"const": False},
                "error": TOOL_ERROR_SCHEMA,
            },
            "required": ["type", "tool_call_id", "ok", "error"],
            "additionalProperties": False,
        },
    ]
}

# ---------------------------------------------------------------------------------------
# 3. Final answer schema
# ---------------------------------------------------------------------------------------
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "notice_ids": {
            "type": "array",
            "description": "Every notice ID the answer is about (all IDs for a search or list question).",
            "items": {"type": "string", "pattern": NOTICE_ID_PATTERN},
            "uniqueItems": True,
        },
        "deadline": {
            "type": ["string", "null"],
            "description": "The ISO date (YYYY-MM-DD) the question asks for, or null if there is none.",
            "pattern": ISO_DATE_PATTERN,
        },
        "text": {"type": "string", "minLength": 1, "description": "A one-sentence answer."},
    },
    "required": ["notice_ids", "deadline", "text"],
    "additionalProperties": False,
}

FINAL_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"const": "final"},
        "answer": ANSWER_SCHEMA,
    },
    "required": ["type", "answer"],
    "additionalProperties": False,
}

def model_reply_schema(tool_specs: list[dict] = TOOL_SPECS) -> dict:
    """The schema of one valid model reply: a call to one registered tool with arguments
    matching that tool's input schema, or a final answer. local_model.py can pass it to
    Ollama as ``format`` (structured outputs). The loop still validates every reply
    itself, so a reply that breaks the schema is still a malformed_reply."""
    tool_calls = [
        {
            "type": "object",
            "properties": {
                "type": {"const": "tool_call"},
                "name": {"const": spec["name"]},
                "arguments": spec["parameters"],
            },
            "required": ["type", "name", "arguments"],
            "additionalProperties": False,
        }
        for spec in tool_specs
    ]
    return {"anyOf": tool_calls + [FINAL_ANSWER_SCHEMA]}


MODEL_REPLY_SCHEMA = model_reply_schema()

# ---------------------------------------------------------------------------------------
# Run record: one JSONL line per attempt (Lecture-03/schema_notice.py)
# ---------------------------------------------------------------------------------------
RUN_STATUSES = ["completed", "malformed_reply", "step_limit", "model_error"]

STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "step": {"type": "integer", "minimum": 1},
        "decision": {"enum": ["tool_call", "final", "malformed", "model_error"]},
        "call_id": {"type": "string"},
        "tool_call": TOOL_CALL_SCHEMA,      # the validated call, with its id
        "tool_result": TOOL_RESULT_SCHEMA,  # the observation sent back for that id
        "outcome": {"type": "string", "minLength": 1},
        "reason": {"type": "string"},
        "model_reply": {},
        "model_ms": {"type": "integer", "minimum": 0},
        "tool_ms": {"type": "integer", "minimum": 0},
    },
    "required": ["step", "decision", "outcome"],
    "additionalProperties": False,
}

RUN_RECORD_SCHEMA = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string", "minLength": 1},
        "run_id": {"type": "string", "minLength": 1},
        "status": {"enum": RUN_STATUSES},
        "final_answer": {"anyOf": [ANSWER_SCHEMA, {"type": "null"}]},
        "model_steps": {"type": "integer", "minimum": 0},
        "tool_calls_requested": {"type": "integer", "minimum": 0},
        "tool_calls_executed": {"type": "integer", "minimum": 0},
        "usage": {
            "type": "object",
            "properties": {
                "input_tokens": {"type": ["integer", "null"], "minimum": 0},
                "output_tokens": {"type": ["integer", "null"], "minimum": 0},
            },
            "required": ["input_tokens", "output_tokens"],
            "additionalProperties": False,
        },
        "cost_usd": {"type": ["number", "null"], "minimum": 0},
        "wall_clock_ms": {"type": "integer", "minimum": 0},
        "steps": {"type": "array", "items": STEP_SCHEMA},
    },
    "required": [
        "task_id", "run_id", "status", "final_answer", "model_steps",
        "tool_calls_requested", "tool_calls_executed", "usage", "cost_usd",
        "wall_clock_ms", "steps",
    ],
    "additionalProperties": True,  # run_eval.py adds grading and reproduction fields
}
