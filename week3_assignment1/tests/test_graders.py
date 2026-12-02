"""Tests for the code graders and the 20-task answer key. No model is needed.

Run with: python -m unittest -v tests.test_graders
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from corpus import DEFAULT_CORPUS  # noqa: E402
from graders import (  # noqa: E402
    grade_absent_deadline, grade_date, grade_deadline, grade_domain, grade_id_set, grade_money, grade_name,
)
from tasks import TASKS, TASKS_BY_ID  # noqa: E402
from tools import TOOLS  # noqa: E402

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]


def answer(notice_ids, deadline, text="answer"):
    return {"notice_ids": notice_ids, "deadline": deadline, "text": text}


def dates_in(text: str) -> set[str]:
    """Every '14 January 2027', 'Dec 8, 2026' or '2027-01-14' date in a notice, as ISO strings."""
    found = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text))
    month_number = {name[:3]: i + 1 for i, name in enumerate(MONTHS)}
    day_month_year = re.findall(r"\b(\d{1,2}) ([A-Za-z]+) (\d{4})\b", text)
    month_day_year = [(d, m, y) for m, d, y in re.findall(r"\b([A-Za-z]+)\.? (\d{1,2}),? (\d{4})\b", text)]
    for day, month, year in day_month_year + month_day_year:
        number = month_number.get(month.lower()[:3]) if month.lower()[:3] in month_number else None
        if number and (month.lower() in MONTHS or len(month) == 3):
            found.add(f"{year}-{number:02d}-{int(day):02d}")
    return found


class LectureGraderTests(unittest.TestCase):
    def test_lecture_examples(self):
        self.assertTrue(grade_deadline({"deadline": "2026-11-30"}, "2026-11-30"))
        self.assertFalse(grade_deadline({"deadline": "2026-11-15"}, "2026-11-30"))
        self.assertFalse(grade_deadline("2026-11-30", "2026-11-30"))


class DateGraderTests(unittest.TestCase):
    kwargs = {"notice_id": "n36", "deadline": "2026-11-28", "distractors": ["2026-12-02"]}

    def test_correct_deadline_and_notice_passes(self):
        self.assertEqual(grade_date(answer(["n36"], "2026-11-28"), {}, **self.kwargs)[2], "pass")

    def test_right_format_wrong_date_fails(self):
        # the date of a different event in the same notice, in the correct ISO format
        self.assertEqual(grade_date(answer(["n36"], "2026-12-02"), {}, **self.kwargs)[2], "distractor_date")
        self.assertEqual(grade_date(answer(["n36"], "2026-11-27"), {}, **self.kwargs)[2], "wrong_date")

    def test_null_deadline_wrong_notice_and_bad_shape_fail(self):
        self.assertEqual(grade_date(answer(["n36"], None), {}, **self.kwargs)[2], "missed_date")
        self.assertEqual(grade_date(answer(["n37"], "2026-11-28"), {}, **self.kwargs)[2], "wrong_notice_id")
        self.assertEqual(grade_date({"deadline": "2026-11-28"}, {}, **self.kwargs)[2], "invalid_answer_shape")
        self.assertEqual(grade_date(answer(["n36"], "28 November 2026"), {}, **self.kwargs)[2],
                         "invalid_answer_shape")


class OtherGraderTests(unittest.TestCase):
    def test_absent_deadline(self):
        self.assertTrue(grade_absent_deadline(answer(["n43"], None), {}, notice_id="n43")[0])
        self.assertEqual(grade_absent_deadline(answer(["n43"], "2027-01-01"), {}, notice_id="n43")[2],
                         "invented_date")

    def test_id_set_must_be_exact(self):
        expected = {"notice_ids": ["n22", "n36", "n37"]}
        self.assertTrue(grade_id_set(answer(["n37", "n22", "n36"], None), {}, **expected)[0])
        self.assertFalse(grade_id_set(answer(["n22", "n36"], None), {}, **expected)[0])
        self.assertFalse(grade_id_set(answer(["n22", "n36", "n37", "n38"], None), {}, **expected)[0])

    def test_money_needs_one_amount_with_the_right_currency(self):
        kwargs = {"notice_id": "n02", "amount": 1150, "currency": "BDT"}
        def kind(text, ids=("n02",)):
            return grade_money(answer(list(ids), None, text), {}, **kwargs)[2]
        for text in ["BDT 1150", "The fee in notice n02 is Tk 1,150.", "1150 BDT", "\u09f3 1,150"]:
            self.assertEqual(kind(text), "pass", text)
        self.assertEqual(kind("The fee is USD 1150."), "wrong_currency")
        self.assertEqual(kind("The fee is BDT 1200."), "wrong_amount")
        self.assertEqual(kind("BDT 1150 or BDT 99"), "wrong_amount")
        self.assertEqual(kind("The fee is 1150."), "missing_amount")
        self.assertEqual(kind("BDT 1150", ids=("n01",)), "wrong_notice_id")

    def test_domain_must_be_the_only_one_named(self):
        kwargs = {"notice_id": "n12", "domain": "tinkerbox.co.uk"}
        self.assertTrue(grade_domain(answer(["n12"], None, "It is about tinkerbox.co.uk."), {}, **kwargs)[0])
        self.assertEqual(grade_domain(answer(["n12"], None, "tinkerbox.co.uk and mintleaf.co"), {}, **kwargs)[2],
                         "wrong_domain")

    def test_name_rejects_the_other_company(self):
        kwargs = {"notice_id": "n23", "name": "Namewell", "wrong": ["Porkchop"]}
        self.assertTrue(grade_name(answer(["n23"], None, "Namewell sent it."), {}, **kwargs)[0])
        self.assertEqual(grade_name(answer(["n23"], None, "Porkchop and Namewell"), {}, **kwargs)[2],
                         "wrong_name")


class AnswerKeyTests(unittest.TestCase):
    """The expected values in eval/tasks.py must actually be true of the corpus."""

    def test_twenty_tasks_with_four_part_specification(self):
        self.assertEqual(len(TASKS), 20)
        for task in TASKS:
            with self.subTest(task=task.task_id):
                self.assertTrue(task.prompt and task.fixture and task.success_criteria)
                self.assertTrue(callable(task.grader))

    def test_expected_dates_are_not_in_prompts(self):
        for task in TASKS:
            deadline = task.expected.get("deadline")
            if deadline:
                self.assertNotIn(deadline, task.prompt, task.task_id)
                self.assertNotIn(deadline, dates_in(task.prompt), task.task_id)

    def test_expected_dates_and_distractors_appear_in_the_notice(self):
        # Dates this simple parser reads. n09 (MM/DD/YYYY) is checked separately.
        for task in TASKS:
            if "deadline" in task.expected and task.task_id != "T15":
                with self.subTest(task=task.task_id):
                    dates = dates_in(DEFAULT_CORPUS.get(task.expected["notice_id"])["text"])
                    self.assertIn(task.expected["deadline"], dates)
                    self.assertTrue(set(task.expected["distractors"]) <= dates)
        self.assertIn("03/11/2027", DEFAULT_CORPUS.get("n09")["text"])

    def test_values_and_notice_ids_are_true_of_the_corpus(self):
        for task in TASKS:
            expected = task.expected
            ids = expected.get("notice_ids") or [expected["notice_id"]]
            text = " ".join(DEFAULT_CORPUS.get(i)["text"] for i in ids)
            with self.subTest(task=task.task_id):
                if "amount" in expected:
                    self.assertIn(f"{expected['amount']:g}", text.replace(",", ""))
                for key in ("domain", "name"):
                    if key in expected:
                        self.assertIn(expected[key], text)

    def test_only_t05_and_t10_inject_a_fault(self):
        self.assertEqual({t.task_id: t.fail_first for t in TASKS if t.fail_first},
                         {"T05": "get_notice", "T10": "search_notices"})


if __name__ == "__main__":
    unittest.main()
