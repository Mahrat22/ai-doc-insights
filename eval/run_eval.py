"""Measure field extraction on three small, fictional clinic-style reports.

Runs the same code path as POST /api/extract against the real Claude API, so it
costs a few API calls. Run it by hand from the repository root; it is not part
of the test suite or CI:

    python eval/run_eval.py

Expected answers live in `expected.json`. Each report is asked only for the
fields listed under it; a field has a list of accepted spellings, or null when
the report does not state the value.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from app.analyzer import AnalyzerError, ClaudeAnalyzer, FieldExtractor
from app.config import Settings
from app.extraction import extract_verified_fields
from app.parsing import extract_text
from app.schemas import FieldSpecList

EVAL_DIR = Path(__file__).resolve().parent

HOW_TO_RUN = """\
ANTHROPIC_API_KEY is not set, so nothing was run (the eval calls the real API).

  macOS/Linux:           export ANTHROPIC_API_KEY=sk-ant-...
  Windows (PowerShell):  $env:ANTHROPIC_API_KEY = "sk-ant-..."

Then, from the repository root:  python eval/run_eval.py"""


def is_correct(value: str | None, accepted: list[str] | None) -> bool:
    """Exact match on an accepted spelling, ignoring case and extra whitespace."""
    if value is None or accepted is None:
        return value is None and accepted is None
    return _normalize(value) in {_normalize(option) for option in accepted}


def _normalize(value: str) -> str:
    return " ".join(value.split()).casefold()


def run(extractor: FieldExtractor) -> bool:
    """Run every report, print the scores, and return whether all calls succeeded."""
    data = json.loads((EVAL_DIR / "expected.json").read_text(encoding="utf-8"))
    specs = FieldSpecList.model_validate(data["fields"]).root
    reports: dict[str, dict[str, list[str] | None]] = data["reports"]

    asked = {spec.name: sum(spec.name in report for report in reports.values()) for spec in specs}
    correct = dict.fromkeys(asked, 0)
    returned = verified = failed_reports = 0

    for filename, expected in reports.items():
        print(filename)
        text = extract_text(filename, (EVAL_DIR / "reports" / filename).read_bytes())
        try:
            fields = extract_verified_fields(
                extractor, text, filename, [spec for spec in specs if spec.name in expected]
            )
        except AnalyzerError as exc:
            failed_reports += 1
            print(f"  FAILED, all fields counted as wrong: {exc}")
            continue
        for field in fields:
            ok = is_correct(field.value, expected[field.name])
            correct[field.name] += ok
            if field.value is not None:
                returned += 1
                verified += field.status == "verified"
            print(f"  {'ok   ' if ok else 'WRONG'} {field.name}: {field.value!r} [{field.status}]")
            if not ok:
                print(f"        expected {expected[field.name]}, evidence {field.evidence!r}")

    print("\nAccuracy per field")
    for name, count in correct.items():
        print(f"  {name:<21}{_share(count, asked[name])}")
    print(f"  {'all fields':<21}{_share(sum(correct.values()), sum(asked.values()))}")
    print(f"\nVerified values: {_share(verified, returned)}")
    print("(share of non-null values whose quote was found; null answers have no quote to check)")
    return failed_reports == 0


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "0/0 (n/a)"


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(HOW_TO_RUN)
        return 0
    settings = Settings.from_env()
    print(f"Model: {settings.model}\n")
    return 0 if run(ClaudeAnalyzer(model=settings.model)) else 1


if __name__ == "__main__":
    sys.exit(main())
