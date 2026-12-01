# Week 03, Assignment: a three-tool agent over domain-name notices

A small agent loop over the 50 class-2 notices, tested with a scripted model and evaluated with a
local Ollama model. Standard library only.

```
loop.py        agent loop, reply validation, system prompt, per-attempt record
tools.py       search_notices, get_notice, list_notices and their argument specs
llm.py         local Ollama adapter (the injectable model used in evaluation)
test_agent.py  three scripted-model tests
evaluate.py    one command: 20 tasks x 3 trials, grading, summary
grader.py      code grader
data/          notices.json (corpus), tasks.json (20 tasks), expected.json (grader only)
results/       attempts.jsonl (60 records), grades.jsonl, summary.json, summary.md
```

## Setup

Python 3.10+ and [Ollama](https://ollama.com). No pip packages.

```bash
ollama pull qwen2.5:3b
```

## Tests (no network, no model)

```bash
python -m unittest -v test_agent
```

## Ask your own questions

```bash
python ask.py                                               # type questions one by one, 'exit' to quit
python ask.py "How much is the renewal fee in notice n01?"  # one question
```

## Evaluation

```bash
python evaluate.py
```

Useful options: `--model`, `--host`, `--trials`, `--max-steps` (default 6), `--temperature`,
`--seed`, `--limit N --out smoke` (smoke test), `--overwrite` (needed to replace `results/`).

The committed results were produced with `--host http://localhost:11435`, a second `ollama serve`
pointed at the local model directory. The exact command is recorded in `results/summary.md`.

## Tools

| Tool | Arguments | Result |
|---|---|---|
| `search_notices` | `query` (string, required) | `{total_matches, results: [{id, title}]}`, best 5 |
| `get_notice` | `notice_id` (string, required) | `{id, text}`; error `missing notice` for an unknown ID |
| `list_notices` | `limit` (integer, required, capped at 20), `category` (string, optional) | `{total_matches, results: [{id, title}]}` |

Categories: expiry, renewal, transfer, suspension, payment, other.

## Loop behaviour

- The model must reply with one JSON object: `tool_call` (`tool`, `arguments`) or `final_answer`
  (`answer`).
- A tool runs only if it is registered and its arguments match the spec (required present, correct
  type, no unknown names). Anything else ends the attempt as `malformed_reply`.
- A tool result or exception goes back as `Observation: {"ok": ..., ...}`; exceptions never crash
  the loop.
- One model request is one step, including the final answer. At the cap the status is `step_limit`.
- The model is any object with `complete(messages) -> ModelReply`.

## Record format (one JSON line per attempt)

`task_id`, `run_id`, `status`, `final_answer`, `error`, `steps`, `tool_calls`,
`tokens {input, output, unknown_reason}`, `cost` (always `null`), `cost_unknown_reason`,
`wall_clock_ms`, `trace` (each reply, tool call, observation and tool time).

A fourth status, `model_error`, covers an infrastructure failure (server down or timeout), so that
every attempt still leaves a record. `evaluate.py` warns if any run ends this way.

## Tasks and grading

20 tasks: 5 direct lookup, 5 topic search, 6 deadline with distracting dates, 4 with no deadline.
T05 and T10 inject a one-time `TimeoutError` through their fixture. Tools are rebuilt for every
trial, which resets that state.

Expected answers live only in `data/expected.json`, read by the grader after each run. The grader
parses the answer (date, amount with currency, domain, notice ID, company name, or `NONE`) and
records a reason such as `distractor_date`, `invented_deadline` or `wrong_amount`.

Metrics: **pass@3** = tasks passing at least once / 20, **pass^3** = tasks passing all three times
/ 20, **per-trial pass rate** = passing trials / 60. p95 latency uses the nearest-rank method.

## Notes and limitations

- No staff `loop.py` was available in this repository, so `loop.py` was written from the
  assignment description.
- The class-2 corpus has only `id` and `text`. `title` (first ~70 characters) and `category`
  (class-2 `notice_type` label) were added in `data/notices.json`.
- Ollama's `format` option constrains replies to the two JSON shapes. It does not check tool
  arguments; the loop does that.
- Prompt change after a 5-task smoke test: `qwen2.5:3b` produced a broken argument key
  (`"notice_id: "`) on some tasks, with and without the format constraint. One example tool call
  (using a notice no task asks about) was added to the system prompt. The smoke test used
  evaluation tasks, so read the scores as slightly optimistic for unseen tasks.
