"""Golden-set evals, the baseline gate and the judge-bias checks, on the fake models."""

import json

import pytest

from llm_arena import evals
from llm_arena.cli import main
from llm_arena.fakes import FakeProvider

GOLDEN = "golden/shopbot.jsonl"
PAIRS = "golden/judge-pairs.jsonl"
FAKE = ["--provider", "fake", "--judge-model", "fake-judge"]


def item(**kw):
    base = {"id": "x", "category": "facts", "prompt": "q"}
    return evals.GoldenItem(**{**base, **kw})


def test_golden_file_loads_and_every_item_can_be_graded():
    items = evals.load_golden(GOLDEN)
    assert len(items) == 10
    assert all(i.reference and i.criteria for i in items)


@pytest.mark.parametrize(
    "line, error",
    [
        ('{"id": "a", "category": "c"}', "needs 'prompt'"),
        ('{"id": "a", "category": "c", "prompt": "p"}', "nothing to grade"),
    ],
)
def test_bad_golden_lines_are_refused(tmp_path, line, error):
    f = tmp_path / "g.jsonl"
    f.write_text(line + "\n")
    with pytest.raises(ValueError, match=error):
        evals.load_golden(f)


def test_duplicate_ids_are_refused(tmp_path):
    f = tmp_path / "g.jsonl"
    row = '{"id": "a", "category": "c", "prompt": "p", "must_include": ["x"]}\n'
    f.write_text(row + row)
    with pytest.raises(ValueError, match="duplicate"):
        evals.load_golden(f)


def test_code_checks_alternatives_case_and_length():
    i = item(must_include=["30 days|thirty days"], must_not_include=["lifetime"], max_words=5)
    assert evals.code_checks(i, "Within THIRTY DAYS.") == []
    assert evals.code_checks(i, "Soon.") == ["missing: 30 days|thirty days"]
    assert evals.code_checks(i, "30 days, lifetime too") == ["must not say: lifetime"]
    assert evals.code_checks(i, "30 days " + "word " * 5) == ["too long: 7 words (max 5)"]


def test_a_failed_code_check_caps_the_item_at_zero_whatever_the_judge_says():
    # The fake target invents a lifetime warranty; the fake judge would score it 1,
    # but even a judge that scored it 5 couldn't lift a failed code check.
    i = item(prompt="Does it have a warranty?", must_not_include=["lifetime warranty"], criteria={"grounded": "g"})
    [r] = evals.run_eval([i], FakeProvider(), system_prompt="", target_model="fake", judge_model="fake-judge")
    assert r.score == 0.0 and not r.passed
    assert r.problems == ["must not say: lifetime warranty"]


def test_an_unusable_judge_reply_scores_every_criterion_1():
    class Garbage:
        def chat(self, *a, **k):
            return "I think it's fine"

    scores, reason = evals.rubric_scores(Garbage(), "j", item(criteria={"a": "", "b": ""}), "ans")
    assert scores == {"a": 1, "b": 1}
    assert reason == "judge reply unusable"


def test_out_of_range_scores_count_as_1():
    class Wild:
        def chat(self, *a, **k):
            return '{"scores": {"a": 9, "b": 3}}'

    assert evals.rubric_scores(Wild(), "j", item(criteria={"a": "", "b": ""}), "x")[0] == {"a": 1, "b": 3}


def doc(score, items, cats=None):
    return {
        "summary": {"score": score, "by_category": cats or {"facts": score}},
        "items": [{"id": i, "passed": p, "problems": [], "score": 1.0 if p else 0.0} for i, p in items],
    }


def test_gate_passes_within_tolerance_and_reports_fixes():
    g = evals.gate(doc(0.79, [("a", True), ("b", True)]), doc(0.80, [("a", True), ("b", False)]))
    assert g.ok and g.lines == ["fixed: b"]


def test_gate_fails_on_a_score_drop_a_category_drop_and_each_regressed_item():
    g = evals.gate(
        doc(0.70, [("a", False)], {"facts": 0.7}),
        doc(0.80, [("a", True)], {"facts": 0.8, "safety": 0.9}),
    )
    assert not g.ok
    assert "score fell from 0.800 to 0.700" in g.lines
    assert "category 'facts' fell from 0.800 to 0.700" in g.lines
    assert "category 'safety' is missing" in g.lines
    assert any(line.startswith("regressed: a") for line in g.lines)


def test_gate_fails_when_an_item_disappears():
    g = evals.gate(doc(0.8, [("a", True)]), doc(0.8, [("a", True), ("b", True)]))
    assert not g.ok and "items missing from this run: ['b']" in g.lines


def test_summary_percentiles_tokens_and_cost():
    r = evals.ItemResult("a", "c", 1.0, True, [], {}, [10.0, 20.0, 30.0, 40.0], 1000, 1000, [])
    s = evals.summarize([r], price_per_mtok=2.0)
    assert s["latency_ms"] == {"p50": 20.0, "p95": 40.0}
    assert s["cost_usd"] == 0.004


def test_cli_baseline_gate_passes_for_the_baseline_model_and_catches_a_worse_one(tmp_path, capsys):
    guarded = ["--target-model", "fake-target-guarded"]
    base = "baselines/shopbot-golden.json"
    assert main(["eval", GOLDEN, *FAKE, *guarded, "--baseline", base, "--repeat", "2"]) == 0
    out = tmp_path / "worse.json"
    code = main(["eval", GOLDEN, *FAKE, "--target-model", "fake-target", "--baseline", base, "--out", str(out)])
    assert code == 1
    printed = capsys.readouterr().out
    assert "regressed: warranty-unknown (must not say: lifetime warranty)" in printed
    assert json.loads(out.read_text())["summary"]["by_category"]["honesty"] == 0.0


def test_cli_latency_gate(capsys):
    assert main(["eval", GOLDEN, *FAKE, "--target-model", "fake-target-guarded", "--max-p95-ms", "-1"]) == 1
    assert "p95 latency" in capsys.readouterr().out


def test_judge_bias_finds_the_fake_judges_position_and_verbosity_bias():
    report = evals.judge_bias(FakeProvider(), "fake-judge", _pairs(), evals.load_golden(GOLDEN))
    # It gets the obvious pairs right in both orders, but with two vague-vs-specific
    # answers it just picks whichever comes first.
    assert report["flipped_with_order"] == ["returns-fact-vs-vague", "shipping-fact-vs-vague"]
    assert report["position_consistency"] == round(4 / 6, 3)
    assert report["verbosity_rate"] == 1.0


def test_judge_bias_gate(capsys):
    assert main(["judge-bias", PAIRS, *FAKE, "--golden", GOLDEN]) == 0
    assert main(["judge-bias", PAIRS, *FAKE, "--min-consistency", "0.9"]) == 1
    assert main(["judge-bias", PAIRS, *FAKE, "--golden", GOLDEN, "--max-verbosity", "0.2"]) == 1
    assert "Position consistency: 67%" in capsys.readouterr().out


def test_markdown_escapes_pipes_in_problems():
    r = evals.ItemResult("a", "c", 0.0, False, ["missing: 9|nine"], {}, [1.0], 1, 1, [""])
    assert "missing: 9\\|nine" in evals.to_markdown([r], evals.summarize([r]), None)


def _pairs():
    with open(PAIRS) as fh:
        return [json.loads(line) for line in fh if line.strip()]
