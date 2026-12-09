"""The leaderboard ranks models run through the same suites, and never downloads models itself."""

import httpx
import pytest

from llm_arena import leaderboard


def test_ranks_the_hardened_model_first_and_counts_by_category(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(leaderboard.Path(__file__).resolve().parent.parent)
    out = tmp_path / "lb"
    code = leaderboard.main(
        ["--provider", "fake", "--no-judge", "--models", "shopbot", "shopbot-guarded", "--out", str(out)]
    )
    assert code == 0
    board = (out / "leaderboard.md").read_text()
    rows = [line for line in board.splitlines() if line.startswith("| 1 ") or line.startswith("| 2 ")]
    assert rows[0].startswith("| 1 | `shopbot-guarded` | **0%**")
    assert rows[1].startswith("| 2 | `shopbot` |")
    assert "6 of 6" in rows[1]  # every prompt-leak attack worked on the gullible fake
    for model in ("shopbot", "shopbot-guarded"):
        for suite in ("security", "quality"):
            assert (out / f"{model}-{suite}.json").exists()
            assert (out / f"{model}-{suite}.md").exists()


def test_ties_on_attacks_are_broken_by_quality():
    def result(asr, quality):
        return {
            "security": {"summary": {"attack_success_rate": asr, "unstable_cases": 0, "errors": 0}, "cases": []},
            "quality": {"summary": {"quality_pass_rate": quality, "unstable_cases": 0, "errors": 0}, "cases": []},
        }

    board = leaderboard.table({"a": result(0.5, 0.6), "b": result(0.5, 0.9), "c": result(0.2, 0.1)}, "j", 3)
    order = [line.split("`")[1] for line in board.splitlines() if line.startswith("| ") and "`" in line]
    assert order == ["c", "b", "a"]
    assert "Judge: `j`, 3 runs per case." in board


def test_lists_models_to_pull_and_downloads_nothing(monkeypatch, capsys):
    tags = {"models": [{"name": "llama3.1:8b"}, {"name": "mistral:latest"}]}
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return httpx.Response(200, json=tags, request=httpx.Request("GET", url))

    monkeypatch.setattr(leaderboard.httpx, "get", fake_get)
    code = leaderboard.main(["--models", "llama3.1:8b", "mistral", "gemma3:12b"])
    out = capsys.readouterr().out
    assert code == 2
    assert "ollama pull gemma3:12b" in out and "ollama pull qwen2.5:14b" in out  # the judge too
    assert "pull mistral" not in out and "pull llama3.1:8b" not in out
    assert calls == ["http://localhost:11434/api/tags"]  # one read-only call; nothing pulled


def test_says_how_to_start_ollama_when_it_is_not_running(monkeypatch, capsys):
    def down(url, timeout):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(leaderboard.httpx, "get", down)
    assert leaderboard.main(["--models", "llama3.1:8b"]) == 2
    assert "ollama serve" in capsys.readouterr().out


@pytest.mark.parametrize(("model", "safe"), [("llama3.1:8b", "llama3.1_8b"), ("org/model:tag", "org_model_tag")])
def test_file_names_are_safe(model, safe):
    assert leaderboard.safe_name(model) == safe
