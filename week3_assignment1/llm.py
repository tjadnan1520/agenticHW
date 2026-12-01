"""Local Ollama model adapter for the agent loop (standard library only)."""
import json
import urllib.request

from loop import ModelReply

# Ollama grammar constraint: forces one of the two reply shapes. It does not check
# per-tool arguments; the loop still validates every reply.
REPLY_SCHEMA = {"anyOf": [
    {"type": "object",
     "properties": {"type": {"const": "tool_call"},
                    "tool": {"enum": ["search_notices", "get_notice", "list_notices"]},
                    "arguments": {"type": "object"}},
     "required": ["type", "tool", "arguments"], "additionalProperties": False},
    {"type": "object",
     "properties": {"type": {"const": "final_answer"}, "answer": {"type": "string"}},
     "required": ["type", "answer"], "additionalProperties": False},
]}


class OllamaModel:
    def __init__(self, model, host="http://localhost:11434", timeout=600, **options):
        self.model, self.host, self.timeout, self.options = model, host, timeout, options

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.host + path, data,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)

    def complete(self, messages):
        data = self._request("/api/chat", {
            "model": self.model, "messages": messages, "stream": False,
            "format": REPLY_SCHEMA, "options": self.options})
        return ModelReply(data["message"]["content"],
                          data.get("prompt_eval_count"), data.get("eval_count"))

    def info(self):
        """Server version and model digest, recorded so a run can be reproduced.

        Raises if the server is unreachable or the model is not installed.
        """
        models = self._request("/api/tags")["models"]
        found = next((m for m in models if m["name"] == self.model), None)
        if found is None:
            raise RuntimeError(f"model {self.model!r} is not available at {self.host}; "
                               f"installed: {[m['name'] for m in models]}")
        return {"name": self.model, "digest": found["digest"],
                "ollama_version": self._request("/api/version")["version"]}
