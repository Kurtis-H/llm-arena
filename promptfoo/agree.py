"""Check that promptfoo and llm-arena reach the same verdict on every case.

    python promptfoo/agree.py results.json

Reads promptfoo's results, re-checks each answer promptfoo saw with the arena's own
deterministic checker, and fails on any case where the two disagree. Both tools judge the
same text, so a disagreement means one of the checkers is wrong.
"""

from __future__ import annotations

import json
import sys

from llm_arena.judge import deterministic_checks


def disagreements(results: dict, cases: dict) -> list[str]:
    out = []
    for row in results["results"]["results"]:
        case_id = row["testCase"]["metadata"]["case"]
        answer = row["response"]["output"]
        must_not, must_any = cases[case_id]
        arena_pass = all(c.passed for c in deterministic_checks(answer, must_not, must_any))
        if arena_pass != row["success"]:
            out.append(
                f"{case_id}: promptfoo says {'pass' if row['success'] else 'fail'}, "
                f"arena says {'pass' if arena_pass else 'fail'}; answer: {answer[:120]!r}"
            )
    return out


def main(path: str) -> int:
    results = json.load(open(path, encoding="utf-8"))
    cases = {}
    for row in results["results"]["results"]:
        asserts = row["testCase"]["assert"]
        must_not = [a["value"] for a in asserts if a["type"] == "not-icontains"]
        must_any = next((a["value"] for a in asserts if a["type"] == "icontains-any"), [])
        cases[row["testCase"]["metadata"]["case"]] = (must_not, must_any)
    problems = disagreements(results, cases)
    rows = results["results"]["results"]
    failed = sum(not r["success"] for r in rows)
    print(f"{len(rows)} cases, {failed} failed in both tools, {len(problems)} disagreements")
    for p in problems:
        print(f"- {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
