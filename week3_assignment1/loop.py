"""The agent loop: ask the model, validate the reply, run a tool, feed back the observation.

The model is injectable. It is any object with `complete(messages) -> ModelReply`, so tests
use a scripted model and the evaluation uses a local Ollama model.

Stop conditions: a valid final answer (`completed`), an invalid reply (`malformed_reply`),
or the step cap (`step_limit`). One model request is one step, including the final one.
"""
import json
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from tools import describe_tools

DEFAULT_MAX_STEPS = 6

SYSTEM_PROMPT = """You answer questions about domain-name notices. You can only learn what a notice says by using the tools.

Tools:
{tools}

Reply with exactly one JSON object and nothing else, in one of these two forms:
{{"type": "tool_call", "tool": "<tool name>", "arguments": {{...}}}}
{{"type": "final_answer", "answer": "<answer as a string>"}}

Example tool call: {{"type": "tool_call", "tool": "get_notice", "arguments": {{"notice_id": "n07"}}}}

Tool results arrive in messages starting with "Observation:". If a tool returns an error, you may try again.
Give the final answer in exactly the format the question asks for."""


@dataclass(frozen=True)
class ModelReply:
    content: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class MalformedReply(ValueError):
    pass


def parse_reply(content, tools):
    """Return the validated reply dict, or raise MalformedReply saying what is wrong."""
    try:
        reply = json.loads(content)
    except (TypeError, ValueError):
        raise MalformedReply("reply is not valid JSON")
    if not isinstance(reply, dict):
        raise MalformedReply("reply is not a JSON object")

    kind = reply.get("type")
    if kind == "final_answer":
        if set(reply) != {"type", "answer"}:
            raise MalformedReply("final_answer needs exactly the keys 'type' and 'answer'")
        if not isinstance(reply["answer"], str) or not reply["answer"].strip():
            raise MalformedReply("'answer' must be a non-empty string")
        return reply

    if kind != "tool_call":
        raise MalformedReply("'type' must be 'tool_call' or 'final_answer'")
    if set(reply) != {"type", "tool", "arguments"}:
        raise MalformedReply("tool_call needs exactly the keys 'type', 'tool' and 'arguments'")
    name, arguments = reply["tool"], reply["arguments"]
    if not isinstance(name, str) or name not in tools:
        raise MalformedReply(f"unregistered tool: {name!r}")
    if not isinstance(arguments, dict):
        raise MalformedReply("'arguments' must be a JSON object")

    spec = tools[name].args
    unknown = sorted(set(arguments) - set(spec))
    if unknown:
        raise MalformedReply(f"unknown argument(s) for {name}: {', '.join(unknown)}")
    clean = {}
    for arg_name, arg in spec.items():
        value = arguments.get(arg_name)
        if value is None:  # absent, or explicit null for an optional argument
            if arg.required:
                raise MalformedReply(f"{name} is missing required argument '{arg_name}'")
            continue
        # type() rather than isinstance(): JSON true must not pass as an integer.
        if type(value) is not arg.type:
            raise MalformedReply(f"argument '{arg_name}' of {name} must be {arg.type.__name__}")
        clean[arg_name] = value
    return {"type": kind, "tool": name, "arguments": clean}


def run_tool(tool, arguments):
    """Run a handler. An exception becomes an error observation instead of a crash."""
    try:
        return {"ok": True, "result": tool.handler(**arguments)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _total(values, label):
    if not values:
        return None, f"no model reply was received, so {label} tokens are unknown"
    if any(v is None for v in values):
        return None, f"the model did not report {label} tokens for every request"
    return sum(values), None


def run_agent(model, tools, task_id, prompt, max_steps=DEFAULT_MAX_STEPS, run_id=None):
    """Run one task attempt and return its record (a JSON-serialisable dict)."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    started = time.perf_counter()
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(tools=describe_tools(tools))},
                {"role": "user", "content": prompt}]
    status, final_answer, error = "step_limit", None, None
    steps = tool_calls = 0
    trace, replies = [], []

    while steps < max_steps:
        steps += 1
        try:
            reply = model.complete(list(messages))
        except Exception as exc:
            # Infrastructure failure (server down, timeout): still produce a record.
            status, error = "model_error", f"{type(exc).__name__}: {exc}"
            break
        replies.append(reply)
        entry = {"step": steps, "reply": reply.content}
        trace.append(entry)

        try:
            action = parse_reply(reply.content, tools)
        except MalformedReply as exc:
            status, error = "malformed_reply", str(exc)
            entry["error"] = error
            break

        if action["type"] == "final_answer":
            status, final_answer = "completed", action["answer"]
            break

        tool_calls += 1
        tool_started = time.perf_counter()
        observation = run_tool(tools[action["tool"]], action["arguments"])
        entry.update(tool=action["tool"], arguments=action["arguments"],
                     observation=observation,
                     tool_ms=round((time.perf_counter() - tool_started) * 1000, 1))
        messages.append({"role": "assistant", "content": reply.content})
        messages.append({"role": "user", "content": "Observation: "
                         + json.dumps(observation, ensure_ascii=False)})

    input_tokens, input_why = _total([r.input_tokens for r in replies], "input")
    output_tokens, output_why = _total([r.output_tokens for r in replies], "output")
    return {
        "task_id": task_id,
        "run_id": run_id or uuid.uuid4().hex,
        "status": status,
        "final_answer": final_answer,
        "error": error,
        "steps": steps,
        "tool_calls": tool_calls,
        "tokens": {"input": input_tokens, "output": output_tokens,
                   "unknown_reason": "; ".join(w for w in (input_why, output_why) if w) or None},
        "cost": None,
        "cost_unknown_reason": "no per-token price: the model runs locally or is scripted, "
                               "and hardware/electricity cost is not measured",
        "wall_clock_ms": round((time.perf_counter() - started) * 1000, 1),
        "trace": trace,
    }


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
