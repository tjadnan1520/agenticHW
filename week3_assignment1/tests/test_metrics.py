"""Tests for Assignment 3: the metrics, the one-command evaluation harness (run with a fake
model, so no Ollama is needed), and the submitted artifacts.

Run with: python -m unittest -v tests.test_metrics
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from jsonschema import validate  # noqa: E402

import run_eval  # noqa: E402
from loop import ModelOutput  # noqa: E402
from metrics import compute_metrics, percentile  # noqa: E402
from schemas import RUN_RECORD_SCHEMA  # noqa: E402
from tools import execute_tool  # noqa: E402

P, F = True, False


class MetricTests(unittest.TestCase):
    def test_assignment_example_pass_fail_pass(self):
        # "Pass, Fail, Pass": counts toward pass@3, two successful trials, zero toward pass^3.
        m = compute_metrics({"T": [P, F, P]})
        self.assertEqual((m["tasks_with_a_pass"], m["tasks_all_passed"], m["passing_trials"]), (1, 0, 2))

    def test_lecture_worked_example_four_tasks(self):
        # Lecture 03, "Worked example with three trials".
        m = compute_metrics({
            "A": [P, P, P],  # both metrics count this task
            "B": [F, P, F],  # only pass@3 counts it
            "C": [F, F, F],  # neither
            "D": [P, P, F],  # passes twice: only pass@3 counts it
        })
        self.assertAlmostEqual(m["pass_at_k"], 0.75)
        self.assertAlmostEqual(m["pass_pow_k"], 0.25)
        self.assertAlmostEqual(m["per_trial_pass_rate"], 0.5)  # 6/12
        self.assertEqual((m["tasks"], m["trials"], m["passing_trials"]), (4, 12, 6))

    def test_twenty_tasks_three_trials(self):
        verdicts = {f"T{i:02d}": [P, P, P] for i in range(1, 11)}      # 10 tasks: 3/3
        verdicts.update({f"T{i:02d}": [P, F, P] for i in range(11, 16)})  # 5 tasks: 2/3
        verdicts.update({f"T{i:02d}": [F, F, F] for i in range(16, 21)})  # 5 tasks: 0/3
        m = compute_metrics(verdicts)
        self.assertEqual((m["pass_at_k"], m["pass_pow_k"]), (15 / 20, 10 / 20))
        self.assertAlmostEqual(m["per_trial_pass_rate"], 40 / 60)

    def test_empty_input_does_not_divide_by_zero(self):
        self.assertEqual(compute_metrics({})["pass_at_k"], 0.0)
        self.assertEqual(compute_metrics({"T": []})["pass_pow_k"], 0.0)  # no trials is not "all passed"

    def test_percentiles_are_nearest_rank(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 50), 51)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile([7], 95), 7)
        self.assertEqual(percentile([], 95), 0.0)


def fake_ollama(**kwargs):
    """A stand-in for local_model.make_ollama_model: answers T11 correctly and T13 wrongly."""
    calls = []

    def model(messages, options=None):
        calls.append({"messages": len(messages), "seed": (options or {}).get("seed")})
        correct = "mysticlens.photo" in messages[1]["content"]
        answer = ({"notice_ids": ["n04"], "deadline": "2026-12-31", "text": "mysticlens.photo expires 2026-12-31."}
                  if correct else
                  {"notice_ids": ["n08"], "deadline": "2026-01-01", "text": "Wrong date on purpose."})
        return ModelOutput(json.dumps({"type": "final", "answer": answer}),
                           {"input_tokens": 100, "output_tokens": 10})

    fake_ollama.calls = calls
    return model


class HarnessTests(unittest.TestCase):
    """Runs the real `python eval/run_eval.py` code path with a fake model."""

    def run_harness(self, tmp: Path) -> tuple[list[dict], str]:
        argv = ["run_eval.py", "--tasks", "T11,T13", "--trials", "3",
                "--out", str(tmp / "runs.jsonl"), "--summary-out", str(tmp / "summary.md"),
                "--manifest-out", str(tmp / "manifest.json"), "--calls-out", str(tmp / "calls.jsonl"),
                "--compact-out", str(tmp / "compact.json")]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(run_eval, "make_ollama_model", fake_ollama), \
                mock.patch("builtins.print"):
            run_eval.main()
        records = [json.loads(line) for line in (tmp / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        return records, (tmp / "summary.md").read_text(encoding="utf-8")

    def test_one_command_runs_every_task_three_fresh_trials(self):
        fake_ollama.calls = []
        with tempfile.TemporaryDirectory() as tmp:
            records, summary = self.run_harness(Path(tmp))
            tmp = Path(tmp)

            self.assertEqual(len(records), 6)  # 2 tasks x 3 trials
            self.assertEqual(len({r["run_id"] for r in records}), 6)  # a unique run_id per attempt
            self.assertEqual([(r["task_id"], r["trial"]) for r in records],
                             [(t, n) for t in ("T11", "T13") for n in (1, 2, 3)])
            for record in records:
                validate(instance=record, schema=RUN_RECORD_SCHEMA)  # every line is a valid record
                self.assertEqual(set(record["grading"]), {"passed", "reason", "failure_kind"})
            self.assertEqual([r["grading"]["passed"] for r in records], [P, P, P, F, F, F])
            self.assertEqual([r["grading"]["failure_kind"] for r in records[3:]], ["wrong_date"] * 3)
            self.assertEqual([r["seed"] for r in records[:3]], [42, 43, 44])  # one seed per trial

            # each trial starts a fresh conversation: only the system prompt and the question
            self.assertEqual({c["messages"] for c in fake_ollama.calls}, {2})

            # metrics in the summary: T11 passes 3/3, T13 0/3
            self.assertIn("pass@3: 1/2 = 50.0%", summary)
            self.assertIn("pass^3: 1/2 = 50.0%", summary)
            self.assertIn("Per-trial pass rate: 3/6 = 50.0%", summary)
            self.assertIn("wrong_date", summary)
            self.assertIn("median", summary)
            self.assertIn("p95", summary)
            self.assertIn("$0.", summary)  # cost from the Class 1 ledger

            manifest = json.loads((tmp / "manifest.json").read_text(encoding="utf-8"))
            for key in ("model", "system_prompt", "system_prompt_sha256_16", "corpus_sha256_16",
                        "ollama_options", "max_steps", "cost_ledger"):
                self.assertIn(key, manifest)
            self.assertEqual(len(json.loads((tmp / "compact.json").read_text(encoding="utf-8"))), 6)

    def test_the_answer_key_never_reaches_the_model(self):
        seen: list[str] = []

        def spy(**kwargs):
            def model(messages, options=None):
                seen.extend(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
                            for m in messages)
                return ModelOutput(json.dumps({"type": "final", "answer": {
                    "notice_ids": [], "deadline": None, "text": "x"}}), {"input_tokens": 1, "output_tokens": 1})
            return model

        argv = ["run_eval.py", "--tasks", "T11,T13,T16", "--trials", "1"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sys, "argv", argv + [
                "--out", f"{tmp}/r.jsonl", "--summary-out", f"{tmp}/s.md", "--manifest-out", f"{tmp}/m.json",
                "--calls-out", f"{tmp}/c.jsonl", "--compact-out", f"{tmp}/k.json"]), \
                mock.patch.object(run_eval, "make_ollama_model", spy), mock.patch("builtins.print"):
            run_eval.main()
        everything = "\n".join(seen)
        for secret in ("2026-12-31", "2027-05-21", "2026-12-06"):  # expected answers from tasks.py
            self.assertNotIn(secret, everything)


class FaultInjectionTests(unittest.TestCase):
    def test_first_call_times_out_and_the_second_succeeds(self):
        registry = run_eval.build_registry()
        run_eval.inject_timeout(registry, "get_notice")
        first = execute_tool("get_notice", {"notice_id": "n02"}, registry)
        second = execute_tool("get_notice", {"notice_id": "n02"}, registry)
        self.assertEqual(first["error"]["code"], "TEMPORARY_TIMEOUT")
        self.assertTrue(second["ok"])


class SubmittedArtifactTests(unittest.TestCase):
    """The submitted evaluation output must be complete and consistent with itself."""

    manifest_path = ROOT / "artifacts" / "run_manifest.json"
    runs_path = ROOT / "artifacts" / "eval_run.jsonl"
    summary_path = ROOT / "artifacts" / "results_summary.md"

    def setUp(self):
        if not (self.manifest_path.exists() and self.runs_path.exists() and self.summary_path.exists()):
            self.skipTest("no evaluation artifacts yet")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if len(manifest["task_ids"]) != 20 or manifest["trials"] != 3:
            self.skipTest("artifacts are from a partial run")
        self.records = [json.loads(line) for line in self.runs_path.read_text(encoding="utf-8").splitlines()]

    def test_sixty_valid_run_records_with_unique_ids(self):
        self.assertEqual(len(self.records), 60)
        self.assertEqual(len({r["run_id"] for r in self.records}), 60)
        counts = {}
        for record in self.records:
            validate(instance=record, schema=RUN_RECORD_SCHEMA)
            counts[record["task_id"]] = counts.get(record["task_id"], 0) + 1
        self.assertEqual(sorted(counts.values()), [3] * 20)

    def test_summary_metrics_match_the_records(self):
        verdicts: dict[str, list[bool]] = {}
        for record in self.records:
            verdicts.setdefault(record["task_id"], []).append(record["grading"]["passed"])
        m = compute_metrics(verdicts)
        summary = self.summary_path.read_text(encoding="utf-8")
        self.assertIn(f"pass@3: {m['tasks_with_a_pass']}/20", summary)
        self.assertIn(f"pass^3: {m['tasks_all_passed']}/20", summary)
        self.assertIn(f"Per-trial pass rate: {m['passing_trials']}/60", summary)

    def test_failed_trials_have_a_reason_and_every_trial_has_a_verdict(self):
        for record in self.records:
            grading = record["grading"]
            self.assertIsInstance(grading["passed"], bool)
            self.assertTrue(grading["reason"])
            self.assertEqual(grading["failure_kind"] == "pass", grading["passed"])


if __name__ == "__main__":
    unittest.main()
