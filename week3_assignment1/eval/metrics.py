"""The Assignment 3 metrics, as pure functions so they can be unit tested.

Decide yes or no per task first, then divide by the number of tasks (Lecture 03, "pass@k
and pass^k"):

  pass@k          tasks with at least one passing trial / tasks
  pass^k          tasks whose trials all passed / tasks
  per-trial rate  passing trials / all trials
"""

from __future__ import annotations


def compute_metrics(verdicts: dict[str, list[bool]]) -> dict[str, int | float]:
    """`verdicts` maps each task_id to its trials' pass/fail results, in trial order."""
    n_tasks = len(verdicts)
    at_least_one = sum(1 for trials in verdicts.values() if any(trials))
    all_pass = sum(1 for trials in verdicts.values() if trials and all(trials))
    total_trials = sum(len(trials) for trials in verdicts.values())
    total_passing = sum(sum(trials) for trials in verdicts.values())
    return {
        "tasks": n_tasks,
        "trials": total_trials,
        "tasks_with_a_pass": at_least_one,
        "tasks_all_passed": all_pass,
        "passing_trials": total_passing,
        "pass_at_k": at_least_one / n_tasks if n_tasks else 0.0,
        "pass_pow_k": all_pass / n_tasks if n_tasks else 0.0,
        "per_trial_pass_rate": total_passing / total_trials if total_trials else 0.0,
    }


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (no interpolation)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]
