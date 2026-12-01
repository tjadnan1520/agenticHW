"""Code grader. Only this module reads data/expected.json; the model never sees it.

`grade(record, expected)` returns (passed, reason_code, detail).
"""
import re
from datetime import date

MONTHS = {name: i for i, name in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
MONTHS.update({name[:3]: i for name, i in list(MONTHS.items())})
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
DATE_PATTERNS = [
    re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b"),
    re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mon>{_MONTH})\.?,?\s+(?P<y>\d{{4}})\b", re.I),
    re.compile(rf"\b(?P<mon>{_MONTH})\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y>\d{{4}})\b", re.I),
]
CURRENCY_MARKS = {"USD": ("usd", "$"), "BDT": ("bdt", "tk", "৳"), "EUR": ("eur", "€"),
                  "GBP": ("gbp", "£"), "AUD": ("aud",)}


def parse_dates(text):
    """All distinct valid dates in the text. Ambiguous numeric forms like 03/11/2027 are ignored."""
    found = set()
    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(text):
            parts = match.groupdict()
            month = int(parts["m"]) if parts.get("m") else MONTHS[parts["mon"].lower()]
            try:
                found.add(date(int(parts["y"]), month, int(parts["d"])).isoformat())
            except ValueError:
                pass
    return found


def _grade_date(answer, expected):
    dates = parse_dates(answer)
    if not dates:
        if answer.strip(" .\"'").casefold() == "none":
            return False, "missed_deadline", f"answered NONE but the date is {expected['value']}"
        return False, "unparseable_answer", "no recognisable date"
    if len(dates) > 1:
        return False, "ambiguous_answer", f"several dates: {sorted(dates)}"
    got = dates.pop()
    if got == expected["value"]:
        return True, "pass", got
    if got in expected.get("distractors", {}):
        return False, "distractor_date", expected["distractors"][got]
    return False, "wrong_date", f"got {got}, expected {expected['value']}"


def _grade_none(answer, expected):
    if answer.strip(" .\"'").casefold() == "none":
        return True, "pass", "correctly reported that there is no date"
    for got in parse_dates(answer):
        why = expected.get("distractors", {}).get(got, f"stated {got} but there is no such date")
        return False, "invented_deadline", why
    return False, "unparseable_answer", "expected exactly NONE"


def _grade_money(answer, expected):
    numbers = re.findall(r"\d+(?:\.\d+)?", answer.replace(",", ""))
    if len(numbers) != 1:
        return False, "unparseable_answer", f"expected one amount, found {len(numbers)}"
    if abs(float(numbers[0]) - expected["value"]) > 0.001:
        return False, "wrong_amount", f"got {numbers[0]}, expected {expected['value']}"
    low = answer.casefold()
    found = {code for code, marks in CURRENCY_MARKS.items() if any(m in low for m in marks)}
    if found != {expected["currency"]}:
        return False, "wrong_currency", f"expected {expected['currency']}, found {sorted(found)}"
    return True, "pass", f"{expected['currency']} {numbers[0]}"


def _grade_domain(answer, expected):
    domains = {d.removeprefix("www.") for d in
               re.findall(r"[a-z0-9-]+(?:\.[a-z0-9-]*[a-z][a-z0-9-]*)+", answer.casefold())}
    if domains == {expected["value"]}:
        return True, "pass", expected["value"]
    return False, "wrong_domain", f"found {sorted(domains)}, expected {expected['value']}"


def _grade_notice_id(answer, expected):
    ids = set(re.findall(r"\bn\d{2}\b", answer.casefold()))
    if ids == {expected["value"]}:
        return True, "pass", expected["value"]
    return False, "wrong_notice_id", f"found {sorted(ids)}, expected {expected['value']}"


def _grade_name(answer, expected):
    low = answer.casefold()
    if expected["value"].casefold() in low and not any(w.casefold() in low for w in expected["wrong"]):
        return True, "pass", expected["value"]
    return False, "wrong_name", f"expected only {expected['value']}"


GRADERS = {"date": _grade_date, "none": _grade_none, "money": _grade_money,
           "domain": _grade_domain, "notice_id": _grade_notice_id, "name": _grade_name}


def grade(record, expected):
    if record["status"] != "completed":
        return False, record["status"], record.get("error") or "no final answer"
    return GRADERS[expected["type"]](record["final_answer"], expected)
