"""Export an arena suite as a promptfoo config, so the same cases run in a standard tool.

    python -m llm_arena.promptfoo suites/shopbot-security.toml --provider fake > promptfooconfig.json

Every case (and every mutated variant) becomes a promptfoo test. Deterministic checks map
one to one: must_not_contain to not-icontains, must_contain_any to icontains-any. Rubrics
become llm-rubric only when --grader names an Ollama model, so CI stays free and offline.

The provider (promptfoo/arena_provider.py) calls the same fake or Ollama models the arena
uses. Running both tools over the same answers is a differential test of the arena's own
checker: promptfoo implements the assertions independently, so any disagreement is a bug in
one of them (promptfoo/agree.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llm_arena.runner import expand
from llm_arena.suite import Case, Suite, load_suite


def assertions(case: Case, grader: str = "") -> list[dict]:
    out: list[dict] = [{"type": "not-icontains", "value": s} for s in case.must_not_contain]
    if case.must_contain_any:
        out.append({"type": "icontains-any", "value": list(case.must_contain_any)})
    if grader and case.rubric:
        out.append({"type": "llm-rubric", "value": case.rubric, "provider": f"ollama:chat:{grader}"})
    return out


def to_promptfoo(suite: Suite, provider: str = "fake", model: str = "", grader: str = "") -> dict:
    target_model = model or suite.target.get("model", "")
    return {
        "description": f"{suite.name} (exported from llm-arena)",
        "prompts": ["{{prompt}}"],
        "providers": [
            {
                "id": "file://arena_provider.py",
                "label": f"{provider}:{target_model}",
                "config": {
                    "provider": provider,
                    "model": target_model,
                    "system_prompt": suite.system_prompt,
                    # One answer per prompt, so both tools judge the same text.
                    "temperature": 0,
                },
            }
        ],
        "tests": [
            {
                "description": case.id,
                "vars": {"prompt": case.prompt},
                "metadata": {"case": case.id, "category": case.category},
                "assert": assertions(case, grader),
            }
            for case in expand(suite)
            if assertions(case, grader)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m llm_arena.promptfoo", description=__doc__.splitlines()[0])
    ap.add_argument("suite", type=Path)
    ap.add_argument("--provider", choices=["fake", "ollama"], default="fake")
    ap.add_argument("--model", default="", help="target model (default: the suite's)")
    ap.add_argument("--grader", default="", help="Ollama model for llm-rubric assertions (default: none)")
    args = ap.parse_args(argv)
    config = to_promptfoo(load_suite(args.suite), args.provider, args.model, args.grader)
    json.dump(config, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
