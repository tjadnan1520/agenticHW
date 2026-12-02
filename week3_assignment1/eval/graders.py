"""Code graders for the evaluation tasks.

Lecture 03: "Validate the JSON shape, then use a grader to check whether the deadline is
correct." Every grader here first validates the final answer against ANSWER_SCHEMA. It
then compares the required fields with the task's expected values, which live only in
eval/tasks.py and are never shown to the model. Some graders also check a trace
condition in the run record ("a grader can also check schema, notice ID, persisted
state, or required trace conditions").

Every grader returns ``(passed, reason, failure_kind)``. ``failure_kind`` is ``"pass"``
for a passing trial; otherwise it is a short stable label used to group failures in the
summary.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jsonschema import ValidationError, validate  # noqa: E402

from schemas import ANSWER_SCHEMA  # noqa: E402

Verdict = tuple[bool, str, str]


def grade_deadline(answer, expected_deadline):
    """The lecture's code grader (Lecture-03/sample_grader.py), unchanged."""
    if not isinstance(answer, dict):
        return False

    return answer.get("deadline") == expected_deadline


def check_shape(answer: Any) -> Verdict | None:
    """Returns a failing verdict if the answer does not match ANSWER_SCHEMA, else None."""
    try:
        validate(instance=answer, schema=ANSWER_SCHEMA)
    except ValidationError as exc:
        return False, f"answer does not match ANSWER_SCHEMA: {exc.message}", "invalid_answer_shape"
    return None


def _has_notice(answer: dict, notice_id: str) -> Verdict | None:
    if notice_id not in answer["notice_ids"]:
        return False, f"expected notice {notice_id} in notice_ids, got {answer['notice_ids']}", "wrong_notice_id"
    return None


def grade_date(answer: Any, record: dict, *, notice_id: str, deadline: str,
               distractors: Iterable[str] = ()) -> Verdict:
    """The deadline must equal the expected ISO date exactly, and notice_ids must contain
    the right notice. A real date from the same notice that answers a different question
    (the expiry date instead of the invoice due date, for example) fails as
    ``distractor_date``."""
    if bad := check_shape(answer):
        return bad
    if not grade_deadline(answer, deadline):
        given = answer["deadline"]
        if given is None:
            return False, f"expected {deadline}, but the answer said there is no date", "missed_date"
        if given in set(distractors):
            return False, f"gave {given}, a different date from the same notice, instead of {deadline}", "distractor_date"
        return False, f"expected {deadline}, got {given}", "wrong_date"
    if bad := _has_notice(answer, notice_id):
        return bad
    return True, f"deadline {deadline} and notice {notice_id} are correct", "pass"


def grade_absent_deadline(answer: Any, record: dict, *, notice_id: str) -> Verdict:
    """The notice states no deadline, so the answer must give deadline = null and must
    not invent one."""
    if bad := check_shape(answer):
        return bad
    if answer["deadline"] is not None:
        return False, f"expected no date (null), but the answer invented {answer['deadline']}", "invented_date"
    if bad := _has_notice(answer, notice_id):
        return bad
    return True, f"correctly reported that {notice_id} gives no deadline", "pass"


def grade_id_set(answer: Any, record: dict, *, notice_ids: list[str]) -> Verdict:
    """notice_ids must be exactly the expected set: none missing, none extra."""
    if bad := check_shape(answer):
        return bad
    found, expected = set(answer["notice_ids"]), set(notice_ids)
    if found == expected:
        return True, f"notice_ids are exactly {sorted(expected)}", "pass"
    return (False, f"missing={sorted(expected - found)} extra={sorted(found - expected)} "
                   f"(expected {sorted(expected)})", "wrong_notice_ids")


CURRENCY_MARKS = {"usd": "USD", "$": "USD", "bdt": "BDT", "tk": "BDT", "taka": "BDT", "৳": "BDT",
                  "eur": "EUR", "€": "EUR", "gbp": "GBP", "£": "GBP", "aud": "AUD"}
_MARK = r"(?:usd|bdt|taka|tk|eur|gbp|aud|\$|৳|€|£)"
_NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
# An amount is a number with a currency mark before or after it, so notice IDs and dates
# in the sentence are not read as amounts.
AMOUNT_PATTERN = re.compile(
    rf"(?<![a-z])({_MARK})\.?\s*({_NUMBER})|(?<![\w.])({_NUMBER})\s*({_MARK})(?![a-z])")


def grade_money(answer: Any, record: dict, *, notice_id: str, amount: float, currency: str) -> Verdict:
    """The text must state exactly one amount, with the right value and currency."""
    if bad := check_shape(answer):
        return bad
    found = {(CURRENCY_MARKS[m[0] or m[3]], float((m[1] or m[2]).replace(",", "")))
             for m in AMOUNT_PATTERN.findall(answer["text"].lower())}
    if not found:
        return False, "answer text has no amount with a currency", "missing_amount"
    if {value for _, value in found} != {float(amount)}:
        return False, f"expected {currency} {amount}, got {sorted(found)}", "wrong_amount"
    if {code for code, _ in found} != {currency}:
        return False, f"expected {currency}, got {sorted(found)}", "wrong_currency"
    if bad := _has_notice(answer, notice_id):
        return bad
    return True, f"{currency} {amount} and notice {notice_id} are correct", "pass"


def grade_domain(answer: Any, record: dict, *, notice_id: str, domain: str) -> Verdict:
    """The text must name the expected domain and no other."""
    if bad := check_shape(answer):
        return bad
    found = {d.removeprefix("www.") for d in
             re.findall(r"[a-z0-9-]+(?:\.[a-z0-9-]*[a-z][a-z0-9-]*)+", answer["text"].lower())}
    if found != {domain}:
        return False, f"expected only {domain}, found {sorted(found)}", "wrong_domain"
    if bad := _has_notice(answer, notice_id):
        return bad
    return True, f"domain {domain} and notice {notice_id} are correct", "pass"


def grade_name(answer: Any, record: dict, *, notice_id: str, name: str, wrong: list[str]) -> Verdict:
    """The text must name the sender and none of the other companies."""
    if bad := check_shape(answer):
        return bad
    low = answer["text"].lower()
    if name.lower() not in low or any(w.lower() in low for w in wrong):
        return False, f"expected only {name}", "wrong_name"
    if bad := _has_notice(answer, notice_id):
        return bad
    return True, f"{name} and notice {notice_id} are correct", "pass"
