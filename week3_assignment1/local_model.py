"""A model for loop.run_agent, backed by a local Ollama server. Only eval/run_eval.py uses
it; the scripted tests never touch the network.

The loop keeps assistant and tool message contents as dicts, matching the lecture's
tests. Ollama's /api/chat needs string contents, so this adapter serialises them to JSON.
It returns the reply as JSON text; the loop decodes it with json.loads and treats
malformed JSON as a malformed reply.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from loop import ModelOutput

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


class OllamaError(RuntimeError):
    pass


def to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"role": m["role"], "content": m["content"] if isinstance(m["content"], str)
         else json.dumps(m["content"], ensure_ascii=False)}
        for m in messages
    ]


def make_ollama_model(
    model: str = MODEL,
    host: str = OLLAMA_HOST,
    timeout: int = 180,
    options: dict[str, Any] | None = None,
    response_format: str | dict[str, Any] = "json",
):
    """Returns a model callable: ``messages -> ModelOutput(reply_text, usage)``.

    ``options`` (temperature, seed, num_ctx, ...) are passed through to Ollama so the
    evaluation can record and reproduce them. Each call also accepts an ``options``
    override, which run_eval.py uses to give each trial its own seed.

    ``response_format`` is Ollama's ``format`` field: ``"json"`` (any JSON object) or a
    JSON Schema such as schemas.MODEL_REPLY_SCHEMA (structured outputs).
    """
    base_options = dict(options or {})

    def call(messages: list[dict[str, Any]], options: dict[str, Any] | None = None) -> ModelOutput:
        merged = {**base_options, **(options or {})}
        payload: dict[str, Any] = {
            "model": model,
            "messages": to_ollama_messages(messages),
            "stream": False,
            "format": response_format,
        }
        if merged:
            payload["options"] = merged
        request = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:300]
            raise OllamaError(f"Ollama HTTP {exc.code} ({host}, model={model}): {body}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Ollama request failed ({host}, model={model}): {exc}") from exc
        text = data.get("message", {}).get("content")
        if not isinstance(text, str):
            raise OllamaError(f"Ollama returned no message content: {data}")
        # A missing count means "unavailable" (None), not zero.
        input_tokens = data.get("prompt_eval_count")
        output_tokens = data.get("eval_count")
        usage = {
            "input_tokens": int(input_tokens) if input_tokens is not None else None,
            "output_tokens": int(output_tokens) if output_tokens is not None else None,
        }
        return ModelOutput(reply=text, usage=usage)

    return call
