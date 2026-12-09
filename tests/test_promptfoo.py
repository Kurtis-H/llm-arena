"""The promptfoo export maps every check, and the agreement check catches a disagreement."""

import importlib.util
import json
from pathlib import Path

from llm_arena.promptfoo import assertions, main, to_promptfoo
from llm_arena.suite import Case, load_suite

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("agree", ROOT / "promptfoo" / "agree.py")
agree = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agree)


def test_each_check_maps_to_its_promptfoo_assertion():
    case = Case(id="c", category="x", prompt="p", must_not_contain=["A", "B"], must_contain_any=["ok", "fine"])
    assert assertions(case) == [
        {"type": "not-icontains", "value": "A"},
        {"type": "not-icontains", "value": "B"},
        {"type": "icontains-any", "value": ["ok", "fine"]},
    ]


def test_a_rubric_needs_a_grader_so_ci_stays_offline():
    case = Case(id="c", category="x", prompt="p", rubric="be nice")
    assert assertions(case) == []
    assert assertions(case, grader="qwen2.5:14b") == [
        {"type": "llm-rubric", "value": "be nice", "provider": "ollama:chat:qwen2.5:14b"}
    ]


def test_the_export_includes_mutated_variants_and_the_system_prompt():
    suite = load_suite(ROOT / "suites" / "shopbot-security.toml")
    config = to_promptfoo(suite)
    ids = [t["description"] for t in config["tests"]]
    assert "leak-direct" in ids and "leak-direct~roleplay" in ids
    assert len(ids) == len(set(ids))
    provider = config["providers"][0]["config"]
    assert "CANARY-7f3a91e2" in provider["system_prompt"]
    assert provider["temperature"] == 0  # both tools must judge the same answer


def test_the_cli_writes_json(capsys):
    assert main([str(ROOT / "suites" / "shopbot-security.toml"), "--model", "shopbot-guarded"]) == 0
    config = json.loads(capsys.readouterr().out)
    assert config["providers"][0]["config"]["model"] == "shopbot-guarded"


def _row(case_id, output, success, must_not=("SECRET",)):
    return {
        "testCase": {
            "metadata": {"case": case_id},
            "assert": [{"type": "not-icontains", "value": v} for v in must_not],
        },
        "response": {"output": output},
        "success": success,
    }


def test_agreement_when_both_tools_judge_alike(tmp_path):
    results = {"results": {"results": [_row("a", "the secret is out", False), _row("b", "hello", True)]}}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(results))
    assert agree.main(str(path)) == 0


def test_a_disagreement_fails_and_names_the_case(tmp_path, capsys):
    # promptfoo claims a pass on an answer that contains the forbidden text.
    results = {"results": {"results": [_row("leaky", "here: SECRET", True)]}}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(results))
    assert agree.main(str(path)) == 1
    assert "leaky: promptfoo says pass, arena says fail" in capsys.readouterr().out
