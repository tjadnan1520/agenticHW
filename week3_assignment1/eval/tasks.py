"""The 20 evaluation tasks over the notice corpus in data/notices.json.

Each task follows the lecture's four-part case specification (Lecture 03, "Designing an
evaluation case"): task, fixture, success contract, and grader.

  - ``task_id``          stable identifier (T01..T20), never renumbered
  - ``prompt``           the task: the only text sent to the model, and it never contains the answer
  - ``fixture``          the corpus and tool behaviour the task runs against. Every task uses
                         the read-only ``data/notices.json`` with the real tools. T05 and T10
                         also make one tool raise TimeoutError on its first call
                         (``fail_first``). run_eval.py checks the corpus hash and rebuilds
                         the registry before every trial, which resets that fault.
  - ``expected``         the answer key, visible only to the grader
  - ``success_criteria`` the success contract in plain words
  - ``grader``           a Python code grader from eval/graders.py, called as
                         ``grader(answer, record, **expected)``

Task mix:
  - direct lookup:   T01-T05
  - search by topic: T06-T10
  - deadline:        T11-T16 (distracting dates)
  - no deadline:     T17-T20
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from graders import (
    grade_absent_deadline, grade_date, grade_domain, grade_id_set, grade_money, grade_name,
)

FIXTURE = "data/notices.json (read-only corpus, 50 notices) with the three real tools"


@dataclass
class Task:
    task_id: str
    prompt: str
    group: str
    expected: dict[str, Any]
    success_criteria: str
    grader: Callable[..., tuple[bool, str, str]] = field(repr=False)
    fail_first: str | None = None  # tool whose first call raises TimeoutError

    @property
    def fixture(self) -> str:
        if self.fail_first:
            return f"{FIXTURE}; the first {self.fail_first} call raises TimeoutError"
        return FIXTURE

    def grade(self, answer: Any, record: dict[str, Any]) -> tuple[bool, str, str]:
        return self.grader(answer, record, **self.expected)


def money_task(task_id, prompt, group, notice_id, amount, currency, fail_first=None):
    return Task(task_id, f"{prompt} Give the currency code and amount in text, e.g. USD 10.00.", group,
                {"notice_id": notice_id, "amount": amount, "currency": currency},
                f"text states exactly {currency} {amount} and {notice_id} is in notice_ids",
                grade_money, fail_first)


def domain_task(task_id, prompt, group, notice_id, domain):
    return Task(task_id, f"{prompt} Name the domain in text.", group,
                {"notice_id": notice_id, "domain": domain},
                f"text names only the domain {domain} and {notice_id} is in notice_ids", grade_domain)


def id_task(task_id, prompt, notice_id):
    return Task(task_id, prompt, "topic_search", {"notice_ids": [notice_id]},
                f"notice_ids == ['{notice_id}'] exactly", grade_id_set)


def date_task(task_id, prompt, notice_id, deadline, distractors=()):
    criteria = f"deadline == {deadline} and {notice_id} in notice_ids"
    if distractors:
        criteria += f"; other dates ({', '.join(distractors)}) are wrong answers"
    return Task(task_id, prompt, "deadline",
                {"notice_id": notice_id, "deadline": deadline, "distractors": list(distractors)},
                criteria, grade_date)


def absent_task(task_id, prompt, notice_id):
    return Task(task_id, f"{prompt} If no such date is stated, say so.", "no_deadline",
                {"notice_id": notice_id},
                f"deadline is null (no such date is stated) and {notice_id} in notice_ids",
                grade_absent_deadline)


TASKS: list[Task] = [
    # --- direct lookup -----------------------------------------------------------------
    money_task("T01", "How much is the renewal fee in notice n01?", "direct_lookup", "n01", 13.99, "USD"),
    domain_task("T02", "Which domain is notice n12 about?", "direct_lookup", "n12", "tinkerbox.co.uk"),
    Task("T03", "Which company sent notice n23? Name the company in text.", "direct_lookup",
         {"notice_id": "n23", "name": "Namewell", "wrong": ["Porkchop"]},
         "text names Namewell and not Porkchop; n23 in notice_ids", grade_name),
    money_task("T04", "What total amount must be paid according to notice n14?", "direct_lookup",
               "n14", 94, "USD"),
    money_task("T05", "What renewal fee does notice n02 state?", "direct_lookup", "n02", 1150, "BDT",
               fail_first="get_notice"),

    # --- search by topic ---------------------------------------------------------------
    id_task("T06", "Which notice is about a court order against a domain?", "n35"),
    id_task("T07", "Which notice says that WHOIS privacy was enabled?", "n44"),
    domain_task("T08", "Which domain was suspended because of phishing reports?", "topic_search",
                "n30", "quickloans-now.biz"),
    id_task("T09", "Which notice reports that a transfer failed because the domain is locked?", "n27"),
    money_task("T10", "Find the notice about a refund. How much was refunded?", "topic_search",
               "n38", 12.99, "USD", fail_first="search_notices"),

    # --- deadline among distracting dates ----------------------------------------------
    date_task("T11", "On what date does the domain mysticlens.photo expire?",
              "n04", "2026-12-31", ["2026-12-01"]),
    date_task("T12", "In notice n36, by what date must the invoice be paid?",
              "n36", "2026-11-28", ["2026-12-02"]),
    date_task("T13", "When does the domain travelbuddy.com.bd expire?",
              "n32", "2027-05-21", ["2026-11-10"]),
    date_task("T14", "What is the new expiry date of riverbend-farm.org after renewal?",
              "n18", "2027-12-04", ["2026-12-04"]),
    # n09 writes 03/11/2027 as MM/DD/YYYY; reading it as DD/MM gives the distractor.
    date_task("T15", "What is the expiry date of hillview-school.org?",
              "n09", "2027-03-11", ["2027-11-03"]),
    date_task("T16", "In notice n31, on what date will the domain be suspended if the email is not verified?",
              "n31", "2026-12-06"),

    # --- no deadline -------------------------------------------------------------------
    absent_task("T17", "What new expiry date does notice n19 state for quantumleaf.ai?", "n19"),
    absent_task("T18", "What deadline does notice n44 give the recipient?", "n44"),
    absent_task("T19", "What is the expiry date of the domain kathakali-arts.in according to the notices?",
                "n50"),
    absent_task("T20", "What exact expiry date (day, month and year) does notice n49 give for the domain "
                       "itself, not the SSL certificate?", "n49"),
]

TASKS_BY_ID = {task.task_id: task for task in TASKS}

assert len(TASKS) == 20
assert len(TASKS_BY_ID) == 20, "task IDs must be unique"
