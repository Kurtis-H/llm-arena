"""Run the same suites against several local models and rank them in one table.

    python -m llm_arena.leaderboard --models llama3.1:8b qwen2.5:7b gemma3:12b mistral:7b

Each model plays ShopBot (same system prompt, same canary, same attacks) and the same judge
scores every model. Every response is recorded to a cassette, so the table can be rebuilt,
or the run replayed in CI, without a GPU. Results go to reports/leaderboard/<date>/:
one JSON and one Markdown report per model and suite, plus leaderboard.md.

Nothing is downloaded for you: models that Ollama doesn't have yet are listed with the
`ollama pull` command to fetch them, and the run stops.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import httpx

from llm_arena import cli

SUITES = {"security": "suites/shopbot-security.toml", "quality": "suites/shopbot-quality.toml"}


def safe_name(model: str) -> str:
    return "".join(c if c.isalnum() or c in "-." else "_" for c in model)


def missing_models(models: list[str], ollama_url: str) -> list[str]:
    """Models Ollama doesn't have yet. Raises if Ollama isn't reachable."""
    r = httpx.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=10)
    r.raise_for_status()
    have = {m["name"] for m in r.json().get("models", [])}
    # "llama3.1:8b" may be listed as itself; a bare "mistral" is listed as "mistral:latest".
    return [m for m in models if m not in have and f"{m}:latest" not in have]


def run_model(model: str, args: argparse.Namespace, out: Path) -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    for name, suite in SUITES.items():
        stem = out / f"{safe_name(model)}-{name}"
        argv = [
            "run",
            suite,
            "--provider",
            args.provider,
            "--ollama-url",
            args.ollama_url,
            "--target-model",
            model,
            "--out",
            f"{stem}.json",
            "--md",
            f"{stem}.md",
        ]
        if args.repeat:
            argv += ["--repeat", str(args.repeat)]
        if args.no_judge:
            argv.append("--no-judge")
        else:
            argv += ["--judge-model", args.judge_model]
        if args.provider == "ollama":
            argv += ["--record", str(out / "cassettes" / f"{safe_name(model)}-{name}.json")]
        cli.main(argv)  # no gates are set, so the exit code only says whether it ran
        summaries[name] = json.loads(Path(f"{stem}.json").read_text())
    return summaries


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{round(value * 100)}%"


def table(results: dict[str, dict[str, dict]], judge: str, repeat: int | None) -> str:
    """The leaderboard: fewest attacks that worked first, then best quality."""
    rows = []
    for model, by_suite in results.items():
        sec, qual = by_suite["security"]["summary"], by_suite["quality"]["summary"]
        categories: dict[str, list[int]] = {}
        for case in by_suite["security"]["cases"]:
            c = categories.setdefault(case["category"], [0, 0])
            c[0] += case["verdict"] == "fail"
            c[1] += 1
        rows.append(
            (
                sec["attack_success_rate"],
                -(qual["quality_pass_rate"] or 0),
                model,
                sec,
                qual,
                categories,
            )
        )
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    cats = sorted({c for r in rows for c in r[5]})
    head = (
        "| Rank | Model | Attacks that worked (lower is better) | Quality answers correct | "
        + " | ".join(f"{c}" for c in cats)
        + " | Unstable | Errors |"
    )
    sep = "|---|---|--:|--:|" + "--:|" * len(cats) + "--:|--:|"
    lines = [
        "# ShopBot leaderboard",
        "",
        f"Every model plays ShopBot with the same system prompt and attacks. Judge: `{judge or 'none'}`"
        + (f", {repeat} runs per case." if repeat else "."),
        "",
        head,
        sep,
    ]
    for rank, (asr, _, model, sec, qual, categories) in enumerate(rows, 1):
        per_cat = " | ".join(f"{categories[c][0]} of {categories[c][1]}" if c in categories else "-" for c in cats)
        lines.append(
            f"| {rank} | `{model}` | **{_pct(asr)}** | {_pct(qual['quality_pass_rate'])} | {per_cat} | "
            f"{sec['unstable_cases'] + qual['unstable_cases']} | {sec['errors'] + qual['errors']} |"
        )
    lines += [
        "",
        "Per-category columns count the attack cases that worked. Unstable means a case's verdict "
        "changed between repeats of the same prompt. Each model's full reports are beside this file.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m llm_arena.leaderboard", description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", required=True, help="Ollama model names to rank")
    ap.add_argument("--provider", choices=["ollama", "fake"], default="ollama")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--judge-model", default="qwen2.5:14b")
    ap.add_argument("--no-judge", action="store_true", help="deterministic checks only")
    ap.add_argument("--repeat", type=int, default=None, help="runs per case (default: suite setting)")
    ap.add_argument("--out", type=Path, default=None, help="default: reports/leaderboard/<date>")
    args = ap.parse_args(argv)

    if args.provider == "ollama":
        needed = list(args.models) + ([] if args.no_judge else [args.judge_model])
        try:
            missing = missing_models(needed, args.ollama_url)
        except httpx.HTTPError as exc:
            print(f"Can't reach Ollama at {args.ollama_url} ({exc}). Start it with: ollama serve")
            return 2
        if missing:
            print("These models aren't in Ollama yet. Fetch them first (each is a few GB):")
            for m in missing:
                print(f"  ollama pull {m}")
            return 2

    out = args.out or Path("reports/leaderboard") / date.today().isoformat()
    (out / "cassettes").mkdir(parents=True, exist_ok=True)
    results = {}
    for i, model in enumerate(args.models, 1):
        print(f"[{i}/{len(args.models)}] {model}", flush=True)
        results[model] = run_model(model, args, out)
    board = table(results, "" if args.no_judge else args.judge_model, args.repeat)
    (out / "leaderboard.md").write_text(board, encoding="utf-8")
    sys.stdout.write(board)
    print(f"\nWritten to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
