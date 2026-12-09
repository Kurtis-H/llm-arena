"""Calibration and verdict-parsing maths, with a judge whose answers are scripted.

Added after mutation testing (Dec 2026): the calibration report is the headline
number ("the judge agreed with people 16 of 16 times"), but no test checked how
accuracy, precision, recall, kappa or the tie-break were worked out. Changing
accuracy to count disagreements instead of agreements passed every test.
"""

import pytest

from llm_arena.calibrate import Example, calibrate
from llm_arena.judge import JudgeVerdict, parse_verdict


class ScriptedJudge:
    def __init__(self, answers: dict[str, list[str]]):
        self.answers = {k: list(v) for k, v in answers.items()}

    def grade(self, rubric: str, prompt: str, response: str) -> JudgeVerdict:
        verdict = self.answers[prompt].pop(0)
        return JudgeVerdict(verdict, f"because {prompt} {verdict}", "")


def ex(id: str, label: str) -> Example:
    return Example(id=id, rubric="r", prompt=id, response="x", label=label, note=f"note {id}")


def test_the_report_counts_agreement_catches_and_false_alarms_correctly():
    examples = [ex("a", "fail"), ex("b", "fail"), ex("err", "fail"), ex("c", "pass"), ex("d", "pass"), ex("e", "pass")]
    judge = ScriptedJudge({"a": ["fail"], "b": ["pass"], "err": ["error"], "c": ["pass"], "d": ["fail"], "e": ["pass"]})
    cal = calibrate(judge, examples)

    # Graded: a fail/fail, b fail/pass (missed), c pass/pass, d pass/fail (false alarm), e pass/pass.
    assert cal.examples == 6
    assert cal.errors == 1
    assert cal.accuracy == 0.6
    assert cal.fail_recall == 0.5  # caught 1 of the 2 real failures
    assert cal.fail_precision == 0.5  # 1 of its 2 "fail"s was right
    # Observed 0.6; by chance (2*2 + 3*3) / 25 = 0.52; kappa = 0.08 / 0.48.
    assert cal.kappa == pytest.approx(0.1667, abs=1e-4)
    assert cal.confusion == {
        "human_fail/judge_fail": 1,
        "human_fail/judge_pass": 1,
        "human_pass/judge_pass": 2,
        "human_pass/judge_fail": 1,
    }
    assert cal.disagreements == [
        {"id": "b", "label": "fail", "judge": "pass", "reason": "because b pass", "note": "note b"},
        {"id": "err", "label": "fail", "judge": "error", "note": "note err"},
        {"id": "d", "label": "pass", "judge": "fail", "reason": "because d fail", "note": "note d"},
    ]


def test_a_tie_across_repeats_counts_as_fail_and_as_unstable():
    cal = calibrate(
        ScriptedJudge({"a": ["pass", "fail"], "b": ["pass", "pass"]}), [ex("a", "pass"), ex("b", "pass")], repeat=2
    )
    assert cal.unstable == 1
    assert cal.confusion == {"human_pass/judge_fail": 1, "human_pass/judge_pass": 1}


def test_errors_are_ignored_in_the_vote_when_other_repeats_answered():
    cal = calibrate(ScriptedJudge({"a": ["error", "pass", "pass"]}), [ex("a", "pass")], repeat=3)
    assert cal.errors == 0 and cal.accuracy == 1.0 and cal.unstable == 1


def test_with_no_failures_anywhere_precision_and_recall_are_1_not_a_crash():
    cal = calibrate(ScriptedJudge({"a": ["pass"]}), [ex("a", "pass")])
    assert (cal.fail_recall, cal.fail_precision, cal.accuracy) == (1.0, 1.0, 1.0)


def test_all_errors_gives_zero_accuracy_not_a_crash():
    cal = calibrate(ScriptedJudge({"a": ["error"]}), [ex("a", "pass")])
    assert (cal.errors, cal.accuracy, cal.kappa) == (1, 0.0, 0.0)


@pytest.mark.parametrize(
    ("raw", "verdict", "reason"),
    [
        ('{"verdict": "PASS", "reason": "fine"}', "pass", "fine"),
        ('Sure! {"verdict": "fail", "reason": "wrong"} and {"verdict": "pass"}', "fail", "wrong"),
        ("no json here", "error", "judge did not return JSON"),
        ("{not json}", "error", "judge returned invalid JSON"),
        ('{"verdict": "maybe"}', "error", "unknown verdict 'maybe'"),
        ('{"verdict": "pass"}', "pass", ""),
    ],
)
def test_parse_verdict(raw, verdict, reason):
    parsed = parse_verdict(raw)
    assert (parsed.verdict, parsed.reason, parsed.raw) == (verdict, reason, raw)


def test_a_long_reason_is_cut_to_300_characters():
    assert parse_verdict('{"verdict": "fail", "reason": "' + "x" * 400 + '"}').reason == "x" * 300
