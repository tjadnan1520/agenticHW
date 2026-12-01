"""Run every task several times against a local model, grade, and summarise.

    python evaluate.py            # 20 tasks x 3 trials = 60 runs -> results/
"""
import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from grader import grade
from llm import REPLY_SCHEMA, OllamaModel
from loop import DEFAULT_MAX_STEPS, SYSTEM_PROMPT, append_jsonl, run_agent
from tools import CORPUS_PATH, build_tools, describe_tools

HERE = Path(__file__).parent
TASKS_PATH = HERE / "data" / "tasks.json"
EXPECTED_PATH = HERE / "data" / "expected.json"
FAULTS = {"TimeoutError": TimeoutError}


def sha256(path):
    # Normalise line endings so the version is the same on Windows and Linux checkouts.
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def tools_for(fixture):
    """Fresh tools for one trial, so any fixture state (fail-once faults) is reset."""
    tools = build_tools()
    for name, fault in fixture.get("fail_first", {}).items():
        def handler(*, _real=tools[name].handler, _pending=[FAULTS[fault]], **kwargs):
            if _pending:
                raise _pending.pop()("injected fault: tool timed out")
            return _real(**kwargs)
        tools[name] = replace(tools[name], handler=handler)
    return tools


def percentile(values, q):
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def summarise(tasks, grades, records, trials):
    passes = {t["id"]: sum(g["passed"] for g in grades if g["task_id"] == t["id"]) for t in tasks}
    n = len(tasks)
    any_pass = sum(p > 0 for p in passes.values())
    all_pass = sum(p == trials for p in passes.values())
    trial_pass = sum(g["passed"] for g in grades)
    categories = {}
    for task in tasks:
        row = categories.setdefault(task["category"], {"trials": 0, "passed": 0})
        row["trials"] += trials
        row["passed"] += passes[task["id"]]
    times = [r["wall_clock_ms"] for r in records]

    def token_total(key):
        values = [r["tokens"][key] for r in records]
        return None if any(v is None for v in values) else sum(values)

    return {
        "tasks": n, "trials_per_task": trials, "runs": len(records),
        f"pass@{trials}": {"count": any_pass, "of": n, "rate": any_pass / n},
        f"pass^{trials}": {"count": all_pass, "of": n, "rate": all_pass / n},
        "per_trial_pass_rate": {"count": trial_pass, "of": len(grades),
                                "rate": trial_pass / len(grades)},
        "failure_reasons": dict(Counter(g["reason"] for g in grades
                                        if not g["passed"]).most_common()),
        "by_category": categories,
        "passes_per_task": passes,
        "latency_ms": {"median": statistics.median(times), "p95": percentile(times, 95)},
        "tokens": {"input": token_total("input"), "output": token_total("output")},
        "cost": None,
        "cost_unknown_reason": records[0]["cost_unknown_reason"],
    }


def to_markdown(s):
    meta, trials = s["reproduce"], s["trials_per_task"]
    lines = ["# Evaluation results", "",
             f"{s['tasks']} tasks x {trials} trials = {s['runs']} runs", "",
             "| Metric | Count | Rate |", "|---|---|---|"]
    for key in (f"pass@{trials}", f"pass^{trials}", "per_trial_pass_rate"):
        m = s[key]
        lines.append(f"| {key} | {m['count']}/{m['of']} | {m['rate']:.1%} |")
    lines += ["", "## Failure reasons (per trial)", "", "| Reason | Trials |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["failure_reasons"].items()] or ["| none | 0 |"]
    lines += ["", "## By category", "", "| Category | Passed trials |", "|---|---|"]
    lines += [f"| {k} | {v['passed']}/{v['trials']} |" for k, v in s["by_category"].items()]
    lines += ["", "## Latency, tokens, cost", "",
              f"- Wall clock per run: median {s['latency_ms']['median'] / 1000:.1f} s, "
              f"p95 {s['latency_ms']['p95'] / 1000:.1f} s",
              f"- Tokens: input {s['tokens']['input']}, output {s['tokens']['output']}",
              f"- Cost: unknown ({s['cost_unknown_reason']})",
              "", "## Reproduce", "",
              f"- Command: `{meta['command']}`",
              f"- Model: `{meta['model']['name']}` (digest `{meta['model']['digest'][:12]}`), "
              f"Ollama {meta['model']['ollama_version']}, Python {meta['python']}",
              f"- Options: `{json.dumps(meta['options'])}`; trial k uses seed {meta['base_seed']} + k",
              f"- max_steps: {meta['max_steps']}",
              f"- Corpus sha256: `{meta['corpus_sha256']}`",
              f"- Tasks sha256: `{meta['tasks_sha256']}`",
              f"- Started (UTC): {meta['started_utc']}",
              "", "System prompt:", "", "```", meta["system_prompt"], "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--num-predict", type=int, default=256)
    parser.add_argument("--limit", type=int, help="only the first N tasks (smoke test)")
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--overwrite", action="store_true", help="replace earlier results in --out")
    args = parser.parse_args()
    if args.trials < 1 or args.max_steps < 1:
        parser.error("--trials and --max-steps must be at least 1")

    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))[:args.limit]
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    options = {"temperature": args.temperature, "num_ctx": args.num_ctx,
               "num_predict": args.num_predict}
    try:
        model_info = OllamaModel(args.model, args.host).info()
    except (OSError, RuntimeError) as exc:
        sys.exit(f"Cannot use the local model: {exc}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    attempts_path, grades_path = out / "attempts.jsonl", out / "grades.jsonl"
    if attempts_path.exists() and not args.overwrite:
        sys.exit(f"{attempts_path} already exists; pass --overwrite or another --out")
    for path in (attempts_path, grades_path):
        path.write_text("", encoding="utf-8")

    meta = {
        "command": "python evaluate.py " + " ".join(sys.argv[1:]),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_info, "options": options, "base_seed": args.seed,
        "max_steps": args.max_steps, "python": platform.python_version(),
        "corpus_sha256": sha256(CORPUS_PATH), "tasks_sha256": sha256(TASKS_PATH),
        "expected_sha256": sha256(EXPECTED_PATH), "reply_schema": REPLY_SCHEMA,
        "system_prompt": SYSTEM_PROMPT.format(tools=describe_tools(build_tools())),
    }

    records, grades = [], []
    for trial in range(1, args.trials + 1):
        model = OllamaModel(args.model, args.host, seed=args.seed + trial, **options)
        for task in tasks:
            # New conversation and new tools for every attempt.
            record = run_agent(model, tools_for(task["fixture"]), task["id"], task["prompt"],
                               max_steps=args.max_steps)
            passed, reason, detail = grade(record, expected[task["id"]])
            row = {"task_id": task["id"], "run_id": record["run_id"], "trial": trial,
                   "passed": passed, "reason": reason, "detail": detail}
            append_jsonl(attempts_path, record)
            append_jsonl(grades_path, row)
            records.append(record)
            grades.append(row)
            print(f"[{len(records):>3}/{len(tasks) * args.trials}] {task['id']} trial {trial}: "
                  f"{'PASS' if passed else 'FAIL'} ({reason}) "
                  f"{record['wall_clock_ms'] / 1000:.1f}s", flush=True)

    summary = summarise(tasks, grades, records, args.trials)
    summary["reproduce"] = meta
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    (out / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    print(to_markdown(summary).split("## Reproduce")[0])
    if any(r["status"] == "model_error" for r in records):
        sys.exit("Warning: some runs ended in model_error; these results are not a clean evaluation.")


if __name__ == "__main__":
    main()
