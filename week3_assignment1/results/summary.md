# Evaluation results

20 tasks x 3 trials = 60 runs

| Metric | Count | Rate |
|---|---|---|
| pass@3 | 12/20 | 60.0% |
| pass^3 | 10/20 | 50.0% |
| per_trial_pass_rate | 33/60 | 55.0% |

## Failure reasons (per trial)

| Reason | Trials |
|---|---|
| malformed_reply | 14 |
| wrong_amount | 3 |
| wrong_name | 3 |
| step_limit | 3 |
| wrong_currency | 2 |
| wrong_domain | 1 |
| wrong_date | 1 |

## By category

| Category | Passed trials |
|---|---|
| direct_lookup | 4/15 |
| topic_search | 12/15 |
| deadline | 11/18 |
| no_deadline | 6/12 |

## Latency, tokens, cost

- Wall clock per run: median 10.7 s, p95 21.0 s
- Tokens: input 78819, output 3907
- Cost: unknown (no per-token price: the model runs locally or is scripted, and hardware/electricity cost is not measured)

## Reproduce

- Command: `python evaluate.py --host http://localhost:11435`
- Model: `qwen2.5:3b` (digest `357c53fb659c`), Ollama 0.40.19, Python 3.13.7
- Options: `{"temperature": 0.3, "num_ctx": 8192, "num_predict": 256}`; trial k uses seed 100 + k
- max_steps: 6
- Corpus sha256: `3292c3a370e89318ae528cad29a1efaccc15addd2b87417e31bd0b0a6401835d`
- Tasks sha256: `a05216c431eb8e9252c148a5512fa0c49b101cef9b73f1e181878a7b035f0a0b`
- Started (UTC): 2026-12-01T15:14:50+00:00

System prompt:

```
You answer questions about domain-name notices. You can only learn what a notice says by using the tools.

Tools:
search_notices: Keyword search over notice text (e.g. a domain name or topic words).
  - query (string, required): search words
  returns: {"total_matches": int, "results": [{"id", "title"}]} - best 5 matches
get_notice: Read the full text of one notice.
  - notice_id (string, required): notice ID such as "n07"
  returns: {"id": str, "text": str}; error "missing notice" if the ID does not exist
list_notices: List notices, optionally filtered by category.
  - limit (integer, required): maximum number to return (capped at 20)
  - category (string, optional): one of: expiry, renewal, transfer, suspension, payment, other
  returns: {"total_matches": int, "results": [{"id", "title"}]}

Reply with exactly one JSON object and nothing else, in one of these two forms:
{"type": "tool_call", "tool": "<tool name>", "arguments": {...}}
{"type": "final_answer", "answer": "<answer as a string>"}

Example tool call: {"type": "tool_call", "tool": "get_notice", "arguments": {"notice_id": "n07"}}

Tool results arrive in messages starting with "Observation:". If a tool returns an error, you may try again.
Give the final answer in exactly the format the question asks for.
```
