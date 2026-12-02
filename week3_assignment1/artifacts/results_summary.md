# Evaluation summary

## Reproduction
- Eval run ID: `20261202T102239Z-444a99` (started 2026-12-02T10:22:39Z UTC)
- Command: `python eval/run_eval.py --host http://localhost:11435`
- Local model: `qwen2.5:3b` via Ollama at `http://localhost:11435`; response format: schemas.MODEL_REPLY_SCHEMA (Ollama structured outputs)
- Sampling options: temperature=0.7, num_ctx=8192, seed=42 + (trial - 1)
- Corpus: `data/notices.json` (50 notices), sha256[:16] `3292c3a370e89318`
- System prompt: sha256[:16] `9c9ad35ecdc9ec07` (full text in `artifacts/run_manifest.json`)
- Tasks: 20, fresh trials per task: 3, max_steps: 6
- Python 3.13.7 on Windows-11-10.0.26200-SP0

## Metrics
- pass@3: 17/20 = 85.0%
- pass^3: 11/20 = 55.0%
- Per-trial pass rate: 44/60 = 73.3%
- Wall-clock per attempt: median 14510 ms, p95 29810 ms (nearest-rank), max 38207 ms
- Tokens: 146185 input / 5708 output (complete counts for 60/60 attempts; unavailable counts are null)
- Cost: $0.025353 total, $0.000423 per attempt, for 60/60 attempts with complete token counts (Class 1 ledger: $0.15/M input, $0.6/M output; notional, since the model runs locally)
- Terminal statuses: completed=58, step_limit=2

## Pass rate by task group

| Group | Trials passed |
|---|---|
| direct_lookup | 15/15 = 100.0% |
| topic_search | 10/15 = 66.7% |
| deadline | 11/18 = 61.1% |
| no_deadline | 8/12 = 66.7% |

## Most common failure reasons

- **wrong_notice_ids** (4x) -- e.g. `T07-t3-a8c971eb`: missing=['n44'] extra=[] (expected ['n44'])
- **wrong_notice_id** (4x) -- e.g. `T17-t2-418f7b59`: expected notice n19 in notice_ids, got []
- **wrong_date** (3x) -- e.g. `T13-t2-f42e2b05`: expected 2027-05-21, got 2105-05-21
- **status:step_limit** (2x) -- e.g. `T14-t2-c69a6e0e`: run ended with status=step_limit; no final answer to grade
- **wrong_domain** (1x) -- e.g. `T08-t3-25e80fdf`: expected only quickloans-now.biz, found []
- **distractor_date** (1x) -- e.g. `T11-t1-1883c88d`: gave 2026-12-01, a different date from the same notice, instead of 2026-12-31
- **missed_date** (1x) -- e.g. `T13-t1-4e1b1347`: expected 2027-05-21, but the answer said there is no date

## Per-task result

| Task | Group | Trials | Failure kinds |
|---|---|---|---|
| T01 | direct_lookup | PPP | - |
| T02 | direct_lookup | PPP | - |
| T03 | direct_lookup | PPP | - |
| T04 | direct_lookup | PPP | - |
| T05 | direct_lookup | PPP | - |
| T06 | topic_search | PPP | - |
| T07 | topic_search | PPF | wrong_notice_ids |
| T08 | topic_search | PPF | wrong_domain |
| T09 | topic_search | FFF | wrong_notice_ids |
| T10 | topic_search | PPP | - |
| T11 | deadline | FPP | distractor_date |
| T12 | deadline | PPP | - |
| T13 | deadline | FFF | missed_date; wrong_date |
| T14 | deadline | FFF | status:step_limit; wrong_date |
| T15 | deadline | PPP | - |
| T16 | deadline | PPP | - |
| T17 | no_deadline | PFP | wrong_notice_id |
| T18 | no_deadline | PFP | wrong_notice_id |
| T19 | no_deadline | FFP | wrong_notice_id |
| T20 | no_deadline | PPP | - |
