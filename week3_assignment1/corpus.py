"""Loads the Class 2 notice corpus (50 domain-registrar notices) used by the three tools."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_PATH = Path(__file__).resolve().parent / "data" / "notices.json"


class CorpusError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _load_raw(path: str) -> tuple[dict[str, Any], ...]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusError(f"Could not load notice corpus from {path}: {exc}") from exc
    if not isinstance(raw, list):
        raise CorpusError(f"Notice corpus at {path} must be a JSON array")
    return tuple(raw)


class Corpus:
    """A read-only, in-memory view of the notice corpus, indexed by notice ID."""

    def __init__(self, path: Path = DATA_PATH):
        self.path = path
        self._notices: tuple[dict[str, Any], ...] = _load_raw(str(path))
        self._by_id: dict[str, dict[str, Any]] = {n["id"]: n for n in self._notices}

    def __len__(self) -> int:
        return len(self._notices)

    def all(self) -> tuple[dict[str, Any], ...]:
        return self._notices

    def get(self, notice_id: str) -> dict[str, Any] | None:
        return self._by_id.get(notice_id)

    def categories(self) -> set[str]:
        return {n["category"] for n in self._notices}


DEFAULT_CORPUS = Corpus()
