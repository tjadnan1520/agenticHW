"""The three notice tools and their specifications.

Each `Tool` declares its argument names, types, which ones are required, and what the
result looks like. The loop validates arguments against this spec before calling a handler.
"""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CORPUS_PATH = Path(__file__).parent / "data" / "notices.json"
CATEGORIES = ("expiry", "renewal", "transfer", "suspension", "payment", "other")
SEARCH_RESULT_LIMIT = 5
MAX_LIST_LIMIT = 20


@dataclass(frozen=True)
class Arg:
    type: type
    required: bool
    description: str


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: dict  # argument name -> Arg
    returns: str
    handler: Callable


def load_corpus(path=CORPUS_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _tokens(text):
    # Split on whitespace and ASCII punctuation only, so Bangla combining marks survive.
    return {t for t in re.split(r"[\s!-/:-@\[-`{-~।—–…]+", text.casefold()) if t}


def build_tools(corpus=None):
    """Return {name: Tool} bound to a corpus. The corpus is never modified."""
    notices = load_corpus() if corpus is None else corpus
    by_id = {n["id"]: n for n in notices}
    indexed = [(n, _tokens(n["text"])) for n in notices]

    def brief(notice):
        return {"id": notice["id"], "title": notice["title"]}

    def search_notices(query):
        scored = []
        wanted = _tokens(query)
        # Rare words (a domain name) weigh more than common ones ("domain", "com").
        weight = {}
        for word in wanted:
            seen = sum(word in words for _, words in indexed)
            if seen:
                weight[word] = math.log(1 + len(indexed) / seen)
        for notice, words in indexed:
            score = sum(w for word, w in weight.items() if word in words)
            if score:
                scored.append((-score, notice["id"], notice))
        scored.sort(key=lambda item: item[:2])
        return {"total_matches": len(scored),
                "results": [brief(n) for _, _, n in scored[:SEARCH_RESULT_LIMIT]]}

    def get_notice(notice_id):
        notice = by_id.get(notice_id.strip().lower())
        if notice is None:
            raise LookupError(f"missing notice: {notice_id!r} does not exist")
        return {"id": notice["id"], "text": notice["text"]}

    def list_notices(limit, category=None):
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if category and category not in CATEGORIES:
            raise ValueError(f"unknown category {category!r}; use one of {', '.join(CATEGORIES)}")
        matches = [n for n in notices if not category or n["category"] == category]
        shown = matches[:min(limit, MAX_LIST_LIMIT)]
        return {"total_matches": len(matches), "results": [brief(n) for n in shown]}

    tools = [
        Tool("search_notices", "Keyword search over notice text (e.g. a domain name or topic words).",
             {"query": Arg(str, True, "search words")},
             f'{{"total_matches": int, "results": [{{"id", "title"}}]}} - best '
             f"{SEARCH_RESULT_LIMIT} matches", search_notices),
        Tool("get_notice", "Read the full text of one notice.",
             {"notice_id": Arg(str, True, 'notice ID such as "n07"')},
             '{"id": str, "text": str}; error "missing notice" if the ID does not exist',
             get_notice),
        Tool("list_notices", "List notices, optionally filtered by category.",
             {"limit": Arg(int, True, f"maximum number to return (capped at {MAX_LIST_LIMIT})"),
              "category": Arg(str, False, "one of: " + ", ".join(CATEGORIES))},
             '{"total_matches": int, "results": [{"id", "title"}]}', list_notices),
    ]
    return {t.name: t for t in tools}


def describe_tools(tools):
    """Human/model readable specification of every tool."""
    type_names = {str: "string", int: "integer"}
    blocks = []
    for tool in tools.values():
        lines = [f"{tool.name}: {tool.description}"]
        for name, arg in tool.args.items():
            need = "required" if arg.required else "optional"
            lines.append(f"  - {name} ({type_names[arg.type]}, {need}): {arg.description}")
        lines.append(f"  returns: {tool.returns}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
