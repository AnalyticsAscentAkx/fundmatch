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
from fundmatch.config import settings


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


FOLLOWUPS = json.loads((Path(__file__).parent.parent / "evals" / "followups.json").read_text(encoding="utf-8"))


@pytest.mark.usefixtures("fake_mode")
def test_the_three_followup_cases_pass_with_the_fake_model() -> None:
    from evals.run_followups import run_followups
    researcher = "tumour metastasis, immunotherapy, cardiac stroke, dementia in ageing neurons, malaria"
    results = asyncio.run(run_followups(researcher, "Berlin", FOLLOWUPS))
    assert [(r["id"], r["result"], r["model_calls"]) for r in results] == [("F1", "pass", 0), ("F2", "pass", 1),
                                                                             ("F3", "pass", 1)]


def test_a_followup_with_the_wrong_route_or_an_invented_answer_fails() -> None:
    from evals.scoring import score_followup
    budget = FOLLOWUPS[2]
    assert score_followup(budget, "explain", 1, "Not in the data: the saved details of call 3 ...")["result"] == "pass"
    assert score_followup(budget, "explain", 1, "The budget is large.")["result"] == "fail"
    invented = "The budget is $500,000.\nFrom the saved call: “Awards support imaging of tumour cells.”"
    assert score_followup(budget, "explain", 1, invented)["result"] == "fail"  # the amount is not in the quote
    quoted = "Up to $250,000.\nFrom the saved call: “Budgets are limited to $250,000 per year.”"
    assert score_followup(budget, "explain", 1, quoted)["result"] == "pass"
    assert score_followup(FOLLOWUPS[0], "explain", 1, "Call 1, X: open, closes 2027-06-30.")["result"] == "fail"


def test_followup_eval_is_a_dry_run_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    from evals import run_followups
    monkeypatch.setattr(run_followups, "LEDGER", tmp_path / "spend.json")
    monkeypatch.setenv("MIN_FIT", "0")
    monkeypatch.setattr("sys.argv", ["run_followups"])
    run_followups.main()
    out = capsys.readouterr().out
    assert f"About {1 + settings.top_k + 2} model requests" in out and "Dry run: nothing was sent" in out
    assert not (tmp_path / "spend.json").exists()


def test_the_spend_ceiling_stops_the_request_that_would_pass_it(tmp_path: Path) -> None:
    from evals.run_followups import Ledger, SpendLimit
    ledger = Ledger(tmp_path / "spend.json", ceiling=0.005)
    ledger.charge(0.002)
    ledger.charge(0.002)
    with pytest.raises(SpendLimit):
        ledger.charge(0.002)
    assert Ledger(tmp_path / "spend.json", ceiling=1).spent() == 0.004  # kept on disk for the next run


def test_followup_eval_refuses_to_spend_without_min_fit_0(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    from evals import run_followups
    monkeypatch.setattr(run_followups, "LEDGER", tmp_path / "spend.json")
    monkeypatch.setattr("sys.argv", ["run_followups", "--allow-spend", "1"])  # MIN_FIT is 5 by default
    run_followups.main()
    assert "Run again with MIN_FIT=0" in capsys.readouterr().out
    assert not (tmp_path / "spend.json").exists()
