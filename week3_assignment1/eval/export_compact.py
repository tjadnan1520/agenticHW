"""Writes artifacts/run_summaries.json from an existing eval_run.jsonl, without re-running the
model: every attempt in the short run-record form of Lecture-03/schema_notice.py.

    python eval/export_compact.py [eval_run.jsonl] [run_summaries.json]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loop import compact_record  # noqa: E402


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts" / "eval_run.jsonl"
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "artifacts" / "run_summaries.json"
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    target.write_text(json.dumps([compact_record(r) for r in records], indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print(f"wrote {len(records)} compact records to {target}")


if __name__ == "__main__":
    main()
