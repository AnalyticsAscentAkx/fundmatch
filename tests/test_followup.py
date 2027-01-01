"""Follow-up questions after the top 5: the right route, model requests only when needed, answers only from saved data."""
import asyncio
import json
import logging
from datetime import date

import pytest
from fastapi.testclient import TestClient

from fundmatch import agent, api, fakes, followup

RESEARCHER = "Our lab studies tumour metastasis, immunotherapy, cardiac stroke, dementia in ageing neurons, malaria"
pytestmark = pytest.mark.usefixtures("fake_mode")


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Every (form, prompt) the model receives, in the agent and in the follow-ups."""
    seen = []

    class RecordingLLM(fakes.FakeLLM):
        async def fill_form(self, form, prompt):
            seen.append((form.__name__, prompt))
            return await super().fill_form(form, prompt)

    monkeypatch.setattr(agent, "make_llm", RecordingLLM)
    monkeypatch.setattr(followup, "make_llm", RecordingLLM)
    return seen


def events(response) -> list[tuple[str, dict]]:
    assert response.status_code == 200
    blocks = [b.split("\n") for b in response.text.strip().split("\n\n") if not b.startswith(":")]
    return [(event.removeprefix("event: "), json.loads(data.removeprefix("data: "))) for event, data in blocks]


def search(client: TestClient) -> tuple[str, list[dict]]:
    """Run a search and return its thread_id and final top 5."""
    found = events(client.post("/v1/match", json={"researcher": RESEARCHER}))
    top = [data for name, data in found if name == "top5"][-1]["calls"]
    return dict(found)["done"]["thread_id"], top


def ask(client: TestClient, thread_id: str, question: str, **copy: object) -> list[tuple[str, dict]]:
    return events(client.post("/v1/followup", json={"thread_id": thread_id, "question": question} | copy))


def asked_after(model: list[tuple[str, str]], start: int) -> list[str]:
    return [form for form, _ in model[start:]]


# ---------- the three golden follow-ups ----------
def test_is_call_1_open_is_answered_by_python_without_the_model(model):
    with TestClient(api.app) as client:
        thread_id, top = search(client)
        start = len(model)
        answer = dict(ask(client, thread_id, "Is call 1 open?"))
    assert answer["route"] == {"route": "filter", "calls": [1]}
    assert answer["answer"]["model_calls"] == 0
    assert asked_after(model, start) == []
    assert answer["answer"]["text"].startswith(f"Call 1, {top[0]['number']}: ")
    assert top[0]["close_date"] in answer["answer"]["text"]


def test_why_call_2_is_relevant_is_answered_from_call_2_only(model):
    with TestClient(api.app) as client:
        thread_id, top = search(client)
        start = len(model)
        answer = dict(ask(client, thread_id, "Why is call 2 relevant?"))
    assert answer["route"] == {"route": "explain", "calls": [2]}
    assert answer["answer"]["model_calls"] == 1
    assert asked_after(model, start) == ["FollowupAnswer"]
    prompt = model[-1][1]
    assert f"Call 2: {top[1]['number']}" in prompt
    assert "Call 1:" not in prompt and "Call 3:" not in prompt  # only the call the question is about
    assert "Synopsis: " + top[1]["title"].removeprefix("Sample call: ") in prompt  # the saved synopsis, not the page
    assert top[1]["fit_reason"] in answer["answer"]["text"]


def test_budget_of_call_3_is_not_in_the_data(model):
    with TestClient(api.app) as client:
        thread_id, _ = search(client)
        answer = dict(ask(client, thread_id, "What is the budget of call 3?"))
    assert answer["route"]["route"] == "explain"
    assert answer["answer"]["text"].startswith("Not in the data: the saved details of call 3")
    assert answer["answer"]["model_calls"] == 1


# ---------- grounding and cost ----------
SAVED_CALL = {"number": "N-3", "title": "Imaging the tumour microenvironment (R01)", "fit_score": 8,
              "fit_reason": "It studies how metastasis responds to treatment.", "eligible": "yes",
              "eligibility_quote": "Non-domestic (non-U.S.) Entities (Foreign Organizations) are eligible to apply.",
              "close_date": "2027-06-30"}
SYNOPSIS = "Awards support imaging of tumour cells in living tissue. Budgets are limited to $250,000 per year."


def reply(answer: str, quote: str, in_data: bool = True) -> followup.FollowupAnswer:
    return followup.FollowupAnswer(in_data=in_data, answer=answer, quote=quote)


def check(answer: str, quote: str, in_data: bool = True) -> bool:
    texts = followup.call_texts(SAVED_CALL, SYNOPSIS)
    return followup.grounded(reply(answer, quote, in_data), texts, [SAVED_CALL["close_date"]],
                             [SAVED_CALL["fit_score"]])


def test_a_quoted_answer_from_the_saved_call_is_accepted() -> None:
    assert check("It studies metastasis.", "it  studies how METASTASIS responds to treatment.")
    assert check("Up to $250,000 a year.", "Budgets are limited to $250,000 per year.")
    assert check("Up to $250,000 a year, until 2027-06-30.", "Budgets are limited to $250,000 per year.")
    # the real Gemini answer to "Why is call 2 relevant?" named the call's own fit score
    assert check("Call 3 has a fit score of 8/10 because it studies metastasis.",
                 "It studies how metastasis responds to treatment.")


@pytest.mark.parametrize(("answer", "quote", "in_data"), [
    ("The budget is $500,000 per year for 5 years.", "Call 3", True),  # quote too short
    ("Yes, and the budget is $500,000.", "yes", True),  # a single field value
    ("It closes soon.", "Fit score: 8/10 May apply: yes", True),  # labels, not a saved text
    ("The budget is $500,000 per year.", "Budgets are limited to $250,000 per year.", True),  # invented amount
    ("It runs for 5 years.", "Awards support imaging of tumour cells in living tissue.", True),  # invented number
    ("The budget is $10 million.", "Budgets are limited to $250,000 per year.", True),  # "10" only in "8/10"
    ("Call 3 gives 8 awards.", "Awards support imaging of tumour cells in living tissue.", True),  # fit score, call
    ("It has a fit score of 9/10.", "It studies how metastasis responds to treatment.", True),  # not its score (8)
    ("It studies metastasis.", "It studies how metastasis responds to treatment.", False),  # the model said no
    ("It studies metastasis.", "", True)])
def test_an_invented_or_unproven_answer_is_not_accepted(answer: str, quote: str, in_data: bool) -> None:
    assert not check(answer, quote, in_data)


def test_the_model_sees_only_the_last_6_messages_and_a_short_memory(model):
    with TestClient(api.app) as client:
        thread_id, _ = search(client)
        for n in range(1, 5):
            ask(client, thread_id, f"Is call {n} open? (question {n})")
        ask(client, thread_id, "Why is call 2 relevant?")
    prompt = model[-1][1]
    recent = prompt.split("Last messages:\n")[1].split("\n\nSaved call details:")[0].splitlines()
    assert len(recent) == 6
    assert recent[0] == "researcher: Is call 2 open? (question 2)"
    assert "Earlier questions: Is call 1 open? (question 1)" in prompt
    memory = prompt.split("Earlier questions: ")[1].split("\n")[0]
    assert len(memory) <= followup.MEMORY_CHARS


def test_questions_and_answers_are_saved_in_the_search_thread(model):
    with TestClient(api.app) as client:
        thread_id, _ = search(client)
        ask(client, thread_id, "Is call 1 open?")
        ask(client, thread_id, "Why is it relevant?")
    messages = asyncio.run(agent.saved_search(thread_id))["messages"]
    assert [(m["role"], m["route"], m["calls"]) for m in messages] == [
        ("researcher", "filter", [1]), ("fundmatch", "filter", [1]),
        ("researcher", "explain", [1]), ("fundmatch", "explain", [1])]  # "it" is the call of the last question


def test_a_forgotten_search_is_answered_from_the_page_copy_and_saved_again(model):
    with TestClient(api.app) as client:
        thread_id, top = search(client)
        agent.checkpointer.delete_thread(thread_id)  # as after a restart, or on another copy of the server
        history = [{"role": "researcher", "text": "Is call 1 open?", "route": "filter", "calls": [1]}]
        answer = dict(ask(client, thread_id, "Is call 2 open?", calls=top, messages=history, researcher=RESEARCHER))
    assert answer["answer"]["text"].startswith(f"Call 2, {top[1]['number']}")
    saved = asyncio.run(agent.saved_search(thread_id))
    assert saved["top"] == top
    assert len(saved["messages"]) == 3


def test_a_call_past_the_end_is_named_without_the_model(model):
    with TestClient(api.app) as client:
        thread_id, top = search(client)
        start = len(model)
        answer = dict(ask(client, thread_id, f"Why is call {len(top) + 1} relevant?"))
    assert answer["answer"]["text"] == f"Your results show {len(top)} calls, so there is no call {len(top) + 1}."
    assert asked_after(model, start) == []


def test_no_saved_search_and_no_page_copy_asks_for_a_search(model):
    with TestClient(api.app) as client:
        answer = dict(ask(client, "unknown", "Is call 1 open?"))
    assert answer["answer"]["text"] == followup.NO_SEARCH
    assert model == []


def test_new_details_start_a_new_search_that_keeps_the_messages(model):
    with TestClient(api.app) as client:
        thread_id, _ = search(client)
        ask(client, thread_id, "Is call 1 open?")
        found = ask(client, thread_id, "I also work on dementia and ageing neurons")
    names = [name for name, _ in found]
    assert names == ["route", "profile", "found", *["progress", "top5"] * 15, "done"]
    assert dict(found)["route"]["route"] == "search"
    profile_prompt = [prompt for form, prompt in model if form == "Profile"][-1]
    assert profile_prompt.endswith(f"{RESEARCHER}\nI also work on dementia and ageing neurons")
    new_thread = dict(found)["done"]["thread_id"]
    assert new_thread != thread_id
    messages = asyncio.run(agent.saved_search(new_thread))["messages"]
    assert [m["route"] for m in messages] == ["filter", "filter", "search", "search"]


def test_an_unclear_question_asks_the_researcher_without_the_model(model):
    with TestClient(api.app) as client:
        thread_id, _ = search(client)
        start = len(model)
        answer = dict(ask(client, thread_id, "hmm?"))
    assert answer["answer"]["text"] == followup.CLARIFY
    assert answer["answer"]["route"] == "clarify"
    assert asked_after(model, start) == []


def test_a_search_command_without_details_asks_for_them(model):
    with TestClient(api.app) as client:
        thread_id, _ = search(client)
        start = len(model)
        answer = dict(ask(client, thread_id, "search again"))
    assert answer["answer"]["text"] == followup.NEED_DETAILS
    assert asked_after(model, start) == []


def test_the_server_keeps_at_most_40_messages_in_one_checkpoint(model, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(agent, "MAX_MESSAGES", 6)
    monkeypatch.setattr(followup, "MAX_MESSAGES", 6)
    with TestClient(api.app) as client:
        thread_id, _ = search(client)
        for n in range(1, 6):
            ask(client, thread_id, f"Is call 1 open? ({n})")
    messages = asyncio.run(agent.saved_search(thread_id))["messages"]
    assert [m["n"] for m in messages] == [5, 6, 7, 8, 9, 10]
    assert len(list(agent.checkpointer.list(agent._config(thread_id)))) == 1


def test_the_newer_message_list_wins() -> None:
    server = [{"n": 1, "text": "a"}, {"n": 2, "text": "b"}]
    page = server + [{"n": 3, "text": "c"}, {"n": 4, "text": "d"}]  # another copy of the server answered these
    assert followup.newest(server, page) == page
    assert followup.newest(page, server) == page
    assert followup.newest(server, []) == server


def test_a_search_in_use_is_not_the_next_one_forgotten(monkeypatch: pytest.MonkeyPatch):
    agent._finished.clear()
    monkeypatch.setattr(agent, "MAX_FINISHED", 2)
    with TestClient(api.app) as client:
        first, _ = search(client)
        second, _ = search(client)
        ask(client, first, "Is call 1 open?")  # used again, so now the most recent
        search(client)
    assert asyncio.run(agent.saved_search(first))
    assert not asyncio.run(agent.saved_search(second))


def test_logs_never_contain_the_question(caplog: pytest.LogCaptureFixture):
    logger = logging.getLogger("fundmatch")
    logger.addHandler(caplog.handler)
    try:
        with TestClient(api.app) as client:
            thread_id, _ = search(client)
            ask(client, thread_id, "Is call 1 open for the zebrafish people?")
            ask(client, thread_id, "Why is call 2 relevant to zebrafish?")
    finally:
        logger.removeHandler(caplog.handler)
    assert '"step": "followup_filter"' in caplog.text
    assert '"step": "followup_explain"' in caplog.text
    assert "zebrafish" not in caplog.text


def test_a_followup_needs_the_demo_code_too(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEMO_CODE", "right")
    with TestClient(api.app) as client:
        response = client.post("/v1/followup", json={"thread_id": "x", "question": "Is call 1 open?", "code": "no"})
    assert response.status_code == 403


# ---------- the rules ----------
@pytest.mark.parametrize(("question", "route"), [
    ("Is call 1 open?", "filter"), ("Which calls close soonest?", "filter"), ("Sort by fit", "filter"),
    ("Show only the calls I may apply for", "filter"), ("Is call 4 open to foreign organisations?", "filter"),
    ("Why is call 2 relevant?", "explain"), ("What is the budget of call 3?", "explain"),
    ("Is call 2 still relevant?", "explain"), ("I also use mouse models", "search"),
    ("Search again for kidney grants", "search"), ("Find me other calls on kidney transplants", "search"),
    ("hmm?", "clarify"),
    # asks for a search without new research details: ask for them, no paid search
    ("search again", "clarify"), ("new search", "clarify"), ("start over", "clarify"),
    ("find me other calls", "clarify"), ("update my profile", "clarify"), ("can you search for call 3?", "clarify"),
    # Python can answer these
    ("tell me the deadlines", "filter"), ("how many calls are open?", "filter"), ("tell me who can apply", "filter"),
    ("what do I need in order to apply?", "explain"),
    # phrases that once started a paid new search or the wrong route
    ("why call 2 instead of call 3?", "explain"), ("can we also apply to call 3?", "filter"),
    ("what should I look for in call 2?", "explain"), ("I also wonder why call 1 fits", "explain"),
    ("hide the ones I can't apply to", "filter"), ("which call is the best fit for a young investigator?", "explain"),
    ("what is the deadline and budget of call 3?", "explain"), ("remove call 3", "filter"), ("hide call 2", "filter"),
    ("We also study zebrafish", "search"), ("Is call 1 open? I also work on kidneys", "filter")])
def test_rule_route(question: str, route: str) -> None:
    assert followup.rule_route(question) == route


CALLS = [{"number": f"N-{i}", "title": f"T{i}", "fit_score": 10 - i, "eligible": e, "eligibility_quote": q,
          "close_date": d}
         for i, (e, q, d) in enumerate([("yes", "Foreign organisations may apply.", "2027-03-01"),
                                        ("unclear", "", "2026-12-01"), ("no", "US only.", ""),
                                        ("yes", "Non-US entities are eligible.", "2027-02-01")], start=1)]
TODAY = date(2027, 1, 1)


def test_calls_named_in_the_question() -> None:
    assert followup.referenced("Why is call 2 relevant?", CALLS, []) == [2]
    assert followup.referenced("Compare the second call with N-4", CALLS, []) == [2, 4]
    assert followup.referenced("Is the last one open?", CALLS, []) == [4]
    assert followup.referenced("Which call closes first?", CALLS, []) == []  # "first" here is not a call
    assert followup.referenced("Is call 9 open?", CALLS, []) == [9]  # past the end: answered as such


def test_filter_answers_deadlines_eligibility_and_order() -> None:
    assert followup.filter_answer("Is call 1 open?", CALLS, [1], TODAY) == "Call 1, N-1: open, closes 2027-03-01 (59 days left)."
    assert "closed on 2026-12-01" in followup.filter_answer("Is call 2 still open?", CALLS, [2], TODAY)
    assert "no deadline in the saved data" in followup.filter_answer("When does call 3 close?", CALLS, [3], TODAY)
    soonest = followup.filter_answer("Which open calls close soonest? Only open ones", CALLS, [], TODAY).splitlines()
    assert [line.split(",")[0] for line in soonest] == ["Call 4", "Call 1", "Call 3"]
    eligible = followup.filter_answer("Show only calls we may apply for", CALLS, [], TODAY)
    assert "Call 2" not in eligible and "“Non-US entities are eligible.”" in eligible
    assert followup.filter_answer("Sort by lowest fit", CALLS, [], TODAY).splitlines()[0].startswith("Call 4")


def test_hide_and_remove_leave_calls_out() -> None:
    def places(question: str, named: list[int]) -> list[str]:
        return [line.split(",")[0] for line in followup.filter_answer(question, CALLS, named, TODAY).splitlines()]
    assert places("remove call 3", [3]) == ["Call 1", "Call 2", "Call 4"]
    assert places("hide call 2", [2]) == ["Call 1", "Call 3", "Call 4"]
    assert places("hide the ones I can't apply to", []) == ["Call 1", "Call 2", "Call 4"]
    assert places("hide the closed ones, which are open?", []) == ["Call 1", "Call 3", "Call 4"]


def test_page_has_a_followup_box_under_the_results():
    with TestClient(api.app) as client:
        page = client.get("/").text
    assert page.index('id="results"') < page.index('id="followup"')
    assert '<textarea id="followup-question"' in page
