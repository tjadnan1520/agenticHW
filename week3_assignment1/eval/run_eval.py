"""Runs all 20 tasks three times each (60 attempts) against a local Ollama model, grades
every trial with its code grader, and writes:

  artifacts/eval_run.jsonl      one run record per attempt (RUN_RECORD_SCHEMA + grading)
  artifacts/results_summary.md  pass@3, pass^3, per-trial rate, failures, latency, cost
  artifacts/run_manifest.json   model, prompt, corpus version, and settings to reproduce

    python eval/run_eval.py

See README.md for setup (an Ollama server must be running) and for all CLI flags.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jsonschema import validate  # noqa: E402

import corpus as corpus_module  # noqa: E402
from corpus import DATA_PATH, Corpus  # noqa: E402
from local_model import MODEL as DEFAULT_MODEL, OLLAMA_HOST as DEFAULT_HOST, make_ollama_model  # noqa: E402
from loop import CLASS1_LEDGER, append_run_record, build_system_prompt, compact_record, run_agent, tool_call_log  # noqa: E402
from metrics import compute_metrics, percentile  # noqa: E402
from schemas import MODEL_REPLY_SCHEMA, RUN_RECORD_SCHEMA  # noqa: E402
from tasks import TASKS  # noqa: E402
from tools import build_registry  # noqa: E402

DEFAULT_OUT = PROJECT_ROOT / "artifacts" / "eval_run.jsonl"
DEFAULT_SUMMARY = PROJECT_ROOT / "artifacts" / "results_summary.md"
DEFAULT_MANIFEST = PROJECT_ROOT / "artifacts" / "run_manifest.json"
DEFAULT_CALLS = PROJECT_ROOT / "artifacts" / "tool_calls.jsonl"
DEFAULT_COMPACT = PROJECT_ROOT / "artifacts" / "run_summaries.json"


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def corpus_fingerprint() -> str:
    return sha16(DATA_PATH.read_bytes())


def inject_timeout(registry: dict, name: str) -> None:
    """Makes the first call of one tool raise TimeoutError; later calls run normally."""
    real, pending = registry[name].function, [True]

    def flaky(**kwargs):
        if pending:
            pending.pop()
            raise TimeoutError("injected fault: tool timed out")
        return real(**kwargs)

    registry[name].function = flaky


def run(args: argparse.Namespace) -> None:
    ledger = None if args.no_cost else {
        "input_usd_per_million": args.price_input_per_million,
        "output_usd_per_million": args.price_output_per_million,
    }
    options = {"temperature": args.temperature, "num_ctx": args.num_ctx}
    response_format = MODEL_REPLY_SCHEMA if args.format == "schema" else "json"
    base_model = make_ollama_model(model=args.model, host=args.host, timeout=args.timeout, options=options,
                                   response_format=response_format)
    selected = TASKS if not args.tasks else [t for t in TASKS if t.task_id in set(args.tasks.split(","))]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    calls_path = Path(args.calls_out)
    if not args.append:
        for stale in (out_path, calls_path):
            if stale.exists():
                stale.unlink()

    expected_fingerprint = corpus_fingerprint()
    system_prompt = build_system_prompt(build_registry())
    eval_run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    run_started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    records: list[dict] = []
    for task in selected:
        for trial in range(1, args.trials + 1):
            # Fixture reset before every trial: confirm the corpus is unchanged, reload it
            # from disk, and build a fresh tool registry. run_agent starts a new conversation.
            if corpus_fingerprint() != expected_fingerprint:
                raise SystemExit("data/notices.json changed during the evaluation -- aborting")
            corpus_module._load_raw.cache_clear()
            registry = build_registry(Corpus())
            if task.fail_first:
                inject_timeout(registry, task.fail_first)
            seed = args.seed + trial - 1

            def model(messages, _seed=seed):
                return base_model(messages, options={"seed": _seed})

            run_id = f"{task.task_id}-t{trial}-{uuid.uuid4().hex[:8]}"
            result = run_agent(
                task.prompt, model, registry=registry, max_steps=args.max_steps,
                task_id=task.task_id, run_id=run_id, ledger=ledger, system_prompt=system_prompt,
            )
            record = result.to_record()
            if result.status == "completed":
                passed, reason, kind = task.grade(result.final_answer, record)
            else:
                passed, reason, kind = (False, f"run ended with status={result.status}; no final answer to grade",
                                        f"status:{result.status}")
            record.update({
                "eval_run_id": eval_run_id,
                "trial": trial,
                "task_group": task.group,
                "model": args.model,
                "seed": seed,
                "grading": {"passed": passed, "reason": reason, "failure_kind": kind},
            })
            validate(instance=record, schema=RUN_RECORD_SCHEMA)  # every line is a valid record
            append_run_record(record, out_path)
            records.append(record)

            # Every executed call, in the lecture's tool_call / tool_result formats.
            for call in tool_call_log(record):
                append_run_record(call, calls_path)
                if args.verbose:
                    print("  tool_call  ", json.dumps(call["tool_call"], ensure_ascii=False))
                    print("  tool_result", json.dumps(call["tool_result"], ensure_ascii=False)[:400])

            print(f"{run_id}: status={result.status} passed={passed} steps={result.model_steps} "
                  f"tools={result.tool_calls_executed} ({result.wall_clock_ms} ms) -- {reason}", flush=True)

    manifest = {
        "eval_run_id": eval_run_id,
        "run_started_utc": run_started,
        "command": " ".join(["python"] + sys.argv),
        "model": args.model,
        "host": args.host,
        "ollama_options": {**options, "seed": f"{args.seed} + (trial - 1)"},
        "response_format": ("schemas.MODEL_REPLY_SCHEMA (Ollama structured outputs)"
                            if args.format == "schema" else "json"),
        "max_steps": args.max_steps,
        "trials": args.trials,
        "task_ids": [t.task_id for t in selected],
        "corpus_path": "data/notices.json",
        "corpus_sha256_16": expected_fingerprint,
        "system_prompt_sha256_16": sha16(system_prompt.encode()),
        "system_prompt": system_prompt,
        "cost_ledger": ledger,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "output_jsonl": str(out_path.relative_to(PROJECT_ROOT) if out_path.is_relative_to(PROJECT_ROOT) else out_path),
    }
    Path(args.compact_out).write_text(
        json.dumps([compact_record(r) for r in records], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.manifest_out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_summary(records, selected, args, manifest, Path(args.summary_out))


def write_summary(records, tasks, args, manifest, summary_path: Path) -> None:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_task[record["task_id"]].append(record)

    n_tasks, k = len(tasks), args.trials
    metrics = compute_metrics({t.task_id: [r["grading"]["passed"] for r in by_task[t.task_id]] for t in tasks})
    at_least_one, all_pass = metrics["tasks_with_a_pass"], metrics["tasks_all_passed"]
    total_trials, total_passing = metrics["trials"], metrics["passing_trials"]

    def pct(num, den):
        return f"{num}/{den} = {num / den:.1%}" if den else "n/a"

    elapsed = [r["wall_clock_ms"] for r in records]
    median_ms = statistics.median(elapsed) if elapsed else 0
    p95_ms = percentile(elapsed, 95)

    input_tokens = [r["usage"]["input_tokens"] for r in records if r["usage"]["input_tokens"] is not None]
    output_tokens = [r["usage"]["output_tokens"] for r in records if r["usage"]["output_tokens"] is not None]
    costs = [r["cost_usd"] for r in records if r["cost_usd"] is not None]
    ledger = manifest["cost_ledger"]
    if ledger is None:
        cost_line = "null (run with --no-cost)"
    else:
        cost_line = (f"${sum(costs):.6f} total, ${sum(costs) / len(costs) if costs else 0:.6f} per attempt, "
                     f"for {len(costs)}/{total_trials} attempts with complete token counts "
                     f"(Class 1 ledger: ${ledger['input_usd_per_million']}/M input, "
                     f"${ledger['output_usd_per_million']}/M output; notional, since the model runs locally)")

    statuses = Counter(r["status"] for r in records)
    failures = [r for r in records if not r["grading"]["passed"]]
    kinds = Counter(r["grading"]["failure_kind"] for r in failures)
    examples: dict[str, dict] = {}
    for r in failures:
        examples.setdefault(r["grading"]["failure_kind"], r)

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r["task_group"]].append(r)

    lines = [
        "# Evaluation summary",
        "",
        "## Reproduction",
        f"- Eval run ID: `{manifest['eval_run_id']}` (started {manifest['run_started_utc']} UTC)",
        f"- Command: `{manifest['command']}`",
        f"- Local model: `{args.model}` via Ollama at `{args.host}`; response format: {manifest['response_format']}",
        f"- Sampling options: temperature={args.temperature}, num_ctx={args.num_ctx}, "
        f"seed={args.seed} + (trial - 1)",
        f"- Corpus: `data/notices.json` ({len(Corpus())} notices), sha256[:16] `{manifest['corpus_sha256_16']}`",
        f"- System prompt: sha256[:16] `{manifest['system_prompt_sha256_16']}` "
        "(full text in `artifacts/run_manifest.json`)",
        f"- Tasks: {n_tasks}, fresh trials per task: {k}, max_steps: {args.max_steps}",
        f"- Python {manifest['python']} on {manifest['platform']}",
        "",
        "## Metrics",
        f"- pass@{k}: {pct(at_least_one, n_tasks)}",
        f"- pass^{k}: {pct(all_pass, n_tasks)}",
        f"- Per-trial pass rate: {pct(total_passing, total_trials)}",
        f"- Wall-clock per attempt: median {median_ms:.0f} ms, p95 {p95_ms:.0f} ms (nearest-rank), "
        f"max {max(elapsed) if elapsed else 0} ms",
        f"- Tokens: {sum(input_tokens)} input / {sum(output_tokens)} output "
        f"(complete counts for {len(input_tokens)}/{total_trials} attempts; unavailable counts are null)",
        f"- Cost: {cost_line}",
        "- Terminal statuses: " + ", ".join(f"{s}={c}" for s, c in statuses.most_common()),
        "",
        "## Pass rate by task group",
        "",
        "| Group | Trials passed |",
        "|---|---|",
    ]
    for group, rs in groups.items():
        lines.append(f"| {group} | {pct(sum(r['grading']['passed'] for r in rs), len(rs))} |")

    lines += ["", "## Most common failure reasons", ""]
    if kinds:
        for kind, count in kinds.most_common():
            ex = examples[kind]
            lines.append(f"- **{kind}** ({count}x) -- e.g. `{ex['run_id']}`: {ex['grading']['reason']}")
    else:
        lines.append("- none -- every trial passed")

    lines += ["", "## Per-task result", "", "| Task | Group | Trials | Failure kinds |", "|---|---|---|---|"]
    for task in tasks:
        trials = by_task.get(task.task_id, [])
        verdicts = "".join("P" if r["grading"]["passed"] else "F" for r in trials)
        reasons = "; ".join(sorted({r["grading"]["failure_kind"] for r in trials if not r["grading"]["passed"]}))
        lines.append(f"| {task.task_id} | {task.group} | {verdicts} | {reasons or '-'} |")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the notice agent against the local model.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name (default from $OLLAMA_MODEL or qwen2.5:3b)")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Ollama host (default from $OLLAMA_HOST or http://localhost:11434)")
    parser.add_argument("--trials", type=int, default=3, help="Fresh trials per task (default 3)")
    parser.add_argument("--max-steps", type=int, default=6, help="Step cap per attempt (default 6)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default 0.7, so trials can differ)")
    parser.add_argument("--seed", type=int, default=42, help="Base seed; trial N uses seed + N - 1 (default 42)")
    parser.add_argument("--num-ctx", type=int, default=8192, help="Ollama context window (default 8192)")
    parser.add_argument("--format", choices=["schema", "json"], default="schema",
                        help="Ollama response format: the reply JSON Schema (default) or plain JSON mode")
    parser.add_argument("--timeout", type=int, default=180, help="Seconds before one model request times out")
    parser.add_argument("--tasks", default=None, help="Comma-separated task IDs to run instead of all 20 (e.g. T01,T02)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="JSONL output path")
    parser.add_argument("--append", action="store_true", help="Append to --out instead of overwriting it")
    parser.add_argument("--calls-out", default=str(DEFAULT_CALLS),
                        help="JSONL log with one tool_call/tool_result pair per executed call")
    parser.add_argument("--verbose", action="store_true", help="Print every tool_call and tool_result as it happens")
    parser.add_argument("--compact-out", default=str(DEFAULT_COMPACT),
                        help="JSON array with every attempt in the short run-record form")
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY), help="Markdown summary output path")
    parser.add_argument("--manifest-out", default=str(DEFAULT_MANIFEST), help="Reproduction manifest (JSON) path")
    parser.add_argument("--price-input-per-million", type=float, default=CLASS1_LEDGER["input_usd_per_million"],
                        help="USD per 1M input tokens (default: Class 1 ledger, 0.15)")
    parser.add_argument("--price-output-per-million", type=float, default=CLASS1_LEDGER["output_usd_per_million"],
                        help="USD per 1M output tokens (default: Class 1 ledger, 0.60)")
    parser.add_argument("--no-cost", action="store_true", help="Report cost_usd as null instead of applying the ledger")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run(args)


if __name__ == "__main__":
    main()
