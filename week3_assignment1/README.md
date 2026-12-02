# Week 03, Assignment: a three-tool agent over domain-name notices

A small agent that answers questions about 50 domain-registrar notices. It extends the Lecture 03
`run_agent` loop with JSON-Schema tool inputs and outputs, a validating `execute_tool` over an
allowlisted registry, `tool_call`/`tool_result` messages with call IDs, a schema-validated final
answer, and one JSONL run record per attempt.

**Results** (`qwen2.5:3b`, 20 tasks x 3 fresh trials): pass@3 = **85.0%** (17/20),
pass^3 = **55.0%** (11/20), per-trial pass rate = **73.3%** (44/60), median 14.5 s and p95 29.8 s
per attempt, notional cost $0.025 under the Class 1 ledger.
Details: [artifacts/results_summary.md](artifacts/results_summary.md).

## Setup

Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
```

## Commands

```bash
python -m unittest -v test_agent      # scripted-model tests (no network, no model)
python -m unittest discover -v        # every test
python eval/run_eval.py               # 20 tasks x 3 trials -> artifacts/ (overwrites)
python ask.py "How much is the renewal fee in notice n01?"
```

The submitted run used `--host http://localhost:11435` (a second `ollama serve`).
Quick check: `python eval/run_eval.py --tasks T01,T05 --trials 1`, but note that this also
overwrites `artifacts/` unless you pass the `--out`, `--summary-out`, `--manifest-out`,
`--calls-out` and `--compact-out` options.

## Layout

```
data/notices.json   the 50 notices (id, title, category, text)
corpus.py           read-only index of the corpus
schemas.py          every JSON Schema: tools, tool call/result, final answer, run record
tools.py            the three tools, the registry, execute_tool
loop.py             run_agent, RunResult
local_model.py      Ollama adapter
ask.py              ask your own questions and see every step
test_agent.py       scripted-model tests
tests/              tool, grader, metric and harness tests
eval/               tasks.py, graders.py, metrics.py, run_eval.py, export_compact.py
artifacts/          output of the submitted evaluation
```

## Tools

| Tool | Arguments | Result | Errors |
|---|---|---|---|
| `search_notices` | `query` (string, required) | `{query, count, results: [{notice_id, title}]}`: case-insensitive substring match on title or text | rejected by schema if blank |
| `get_notice` | `notice_id` (required, `^n[0-9]{2}$`) | `{notice_id, title, category, text}` | `NOTICE_NOT_FOUND` |
| `list_notices` | `limit` (integer >= 1, required, capped at 50), `category` (optional) | `{category, count, results}` | rejected by schema |

Categories: expiry, other, payment, renewal, suspension, transfer.

## Messages and loop

- Tool call: `{"type": "tool_call", "name": ..., "arguments": {...}}`
- Observation: `{"type": "tool_result", "tool_call_id": ..., "ok": true, "data": {...}}`, or
  `"ok": false` with `error: {code, message, retryable}`
- Final answer: `{"type": "final", "answer": {"notice_ids": [...], "deadline": "YYYY-MM-DD" or null, "text": ...}}`
- Every model request is one step (default cap 6). A run ends as `completed`,
  `malformed_reply`, `step_limit` or `model_error`. An invalid reply never runs a tool.

## Output files

| File | One entry per |
|---|---|
| `eval_run.jsonl` | attempt (60), with the full trace and grading |
| `run_summaries.json` | attempt (60), short form |
| `tool_calls.jsonl` | **executed tool call** (98), so one attempt can have several lines |
| `results_summary.md` | the run: metrics, failures, per-task result |
| `run_manifest.json` | settings and full system prompt needed to reproduce |

## Tasks and grading

| Tasks | Group | Passes when |
|---|---|---|
| T01-T05 | direct lookup | `text` has the right amount, domain or company, and `notice_ids` includes the notice |
| T06-T10 | topic search | the right notice ID, domain or amount |
| T11-T16 | deadline with distracting dates | `deadline` equals the date asked for |
| T17-T20 | no deadline | `deadline` is `null` and `notice_ids` includes the notice |

T05 and T10 make one tool raise `TimeoutError` on its first call. The expected answers are in
`eval/tasks.py`, which only the graders use; prompts never contain them.

## Failures and limitations

- `search_notices` matches the whole query as one substring, so a multi-word query often finds
  nothing. In some failed trials (for example T09, T13, T19) the model then gave up.
- In T17-T19 some trials answered correctly that there is no date, or found nothing, but left
  `notice_ids` empty, which fails the grader.
- T14 hit the step cap twice.
- Amount, domain and company answers are checked by pattern matching on `text`.
