"""The evals themselves: picking cases, scoring and comparing, without network."""
import asyncio
import json
from datetime import date
from pathlib import Path

import pytest

from evals import run
from evals.pick_cases import build_cases
from evals.scoring import precision_at_5, score_case
from fundmatch.agent import is_us


def _call(number: str, score: int, eligible: str = "yes") -> dict:
    return {"number": number, "fit_score": score, "eligible": eligible}


def test_one_right_call_gives_at_most_a_fifth() -> None:
    assert precision_at_5([_call("A", 9), _call("B", 8)], {"A"}) == 0.2


@pytest.mark.parametrize(("score", "in_top", "expected"), [(5, True, "pass"), (4, True, "fail"), (9, False, "fail")])
def test_funding_call_must_be_in_top5_with_enough_score(score: int, in_top: bool, expected: str) -> None:
    case = {"expect": "top5", "call": "A", "min_score": 5}
    call = _call("A", score)
    assert score_case(case, [call], [call] if in_top else [])["result"] == expected


@pytest.mark.parametrize(("actual", "expected"), [("no", "pass"), ("unclear", "fail"), ("yes", "fail")])
def test_us_only_call_must_be_ineligible(actual: str, expected: str) -> None:
    case = {"expect": "eligible", "call": "A", "eligible": "no"}
    assert score_case(case, [_call("A", 9, actual)], [])["result"] == expected


def test_call_that_was_never_found_is_a_fail_not_a_pass() -> None:
    assert score_case({"expect": "eligible", "call": "A", "eligible": "no"}, [_call("B", 9)], [])["result"] == "fail"


def test_scores_below_looks_at_all_checked_calls() -> None:
    case = {"expect": "scores_below", "below": 5}
    assert score_case(case, [_call("A", 4), _call("B", 5, "no")], [])["result"] == "fail"
    assert score_case(case, [_call("A", 4)], [])["result"] == "pass"


def test_asking_a_question_is_right_only_for_the_vague_case() -> None:
    vague, clear = {"expect": "question"}, {"expect": "scores_below", "below": 5}
    assert score_case(vague, [], [], "Which disease?")["result"] == "pass"
    assert score_case(vague, [_call("A", 1)], [_call("A", 1)])["result"] == "fail"
    assert score_case(clear, [], [], "Which disease?")["result"] == "fail"


def _project(appl_id: int, number: str) -> dict:
    return {"appl_id": appl_id, "opportunity_number": number, "project_title": "t", "abstract_text": "x" * 600}


CALLS = {"A": {"close_date": "01/07/2028", "title": "Topic A (R01)", "foreign_orgs_allowed": True},
         "B": {"close_date": "01/07/2028", "title": "Topic B (R21)", "foreign_orgs_allowed": True},
         "P": {"close_date": "01/07/2028", "title": "NIH Research Project Grant (Parent R01)", "foreign_orgs_allowed": True},
         "U": {"close_date": "01/07/2028", "title": "Topic U (R01)", "foreign_orgs_allowed": False},
         "N": {"close_date": "01/07/2028", "title": "Topic N (R01)", "foreign_orgs_allowed": None},
         "S": {"close_date": "01/07/2027", "title": "Closes soon", "foreign_orgs_allowed": True}}
TODAY = date(2026, 12, 29)


def test_cases_follow_the_rules_whatever_the_order_of_the_data() -> None:
    projects = [_project(i, number) for i, number in enumerate("SAABBPPUUNN" + "Z")]  # S closes too soon, Z is not an open call
    cases = {c["id"]: c for c in build_cases(projects, CALLS, TODAY)}
    assert {cases[1]["call"], cases[2]["call"]} == {"A", "B"}
    assert (cases[3]["call"], cases[4]["call"], cases[5]["call"]) == ("P", "U", "U")
    assert cases[4]["researcher"] == cases[5]["researcher"]
    assert not is_us(cases[4]["organisation"])
    assert is_us(cases[5]["organisation"])
    assert build_cases(projects[::-1], CALLS, TODAY) == list(cases.values())


@pytest.mark.usefixtures("fake_mode")
def test_run_case_reports_scores_and_survives_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    case = {"id": 1, "name": "n", "organisation": "Berlin", "researcher": "tumour metastasis immunotherapy",
            "expect": "top5", "call": "FAKE-01", "min_score": 5}
    good = asyncio.run(run.run_case(case))
    assert (good["result"], good["precision_at_5"], len(good["checked"])) == ("pass", 0.2, 15)
    monkeypatch.setattr(run, "score_case", lambda *_: 1 / 0)
    assert asyncio.run(run.run_case(case))["result"] == "crash"


@pytest.mark.usefixtures("fake_mode")
def test_run_case_records_the_question() -> None:
    case = {"id": 7, "name": "n", "organisation": "Berlin", "researcher": "I study the brain", "expect": "question"}
    result = asyncio.run(run.run_case(case))
    assert result["result"] == "pass"
    assert result["question"]
    assert result["checked"] == []


def test_compare_lists_only_what_changed(tmp_path: Path) -> None:
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"cases": [{"id": 1, "result": "pass", "precision_at_5": 0.2},
                                         {"id": 2, "result": "fail", "precision_at_5": 0.0}]}))
    new = [{"id": 1, "result": "pass", "precision_at_5": 0.2}, {"id": 2, "result": "pass", "precision_at_5": 0.2}]
    lines = run.compare(new, old)
    assert len(lines) == 1
    assert lines[0].startswith("case 2")
