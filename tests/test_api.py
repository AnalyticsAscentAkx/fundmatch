"""The streaming API in fake mode: are the right events sent, in the right order?"""
import asyncio
import json
import logging

import flask
import pytest
from fastapi.testclient import TestClient

from fundmatch import agent, api, fakes

BODY = {"researcher": "Our lab studies how tumour metastasis responds to immunotherapy"}
pytestmark = pytest.mark.usefixtures("fake_mode")


def match(body: dict = BODY) -> tuple[list[tuple[str, dict]], str]:
    """Call /v1/match and return its events and the raw text."""
    with TestClient(api.app) as client:
        response = client.post("/v1/match", json=body)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.strip().split("\n\n"):
        if not block.startswith(":"):
            event, data = block.split("\n")
            events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events, response.text


def test_events_arrive_in_order():
    events, _ = match()
    assert [name for name, _ in events] == ["profile", "found", *["progress", "top5"] * 15, "done"]
    assert dict(events)["found"] == {"count": 15}
    progress = [data for name, data in events if name == "progress"]
    assert [(p["scored"], p["total"]) for p in progress] == [(n, 15) for n in range(1, 16)]


def test_final_top5_has_at_most_five_eligible_calls_best_first():
    events, _ = match()
    rankings = [data for name, data in events if name == "top5"]
    assert [r["final"] for r in rankings] == [False] * 14 + [True]
    assert all(len(r["calls"]) <= 5 for r in rankings)
    final = rankings[-1]["calls"]
    assert final[0]["fit_score"] >= 8
    assert "no" not in [c["eligible"] for c in final]
    assert [c["fit_score"] for c in final] == sorted((c["fit_score"] for c in final), reverse=True)


def test_no_top5_is_sent_without_a_new_score():
    events, _ = match()
    names = [name for name, _ in events]
    assert all(names[i - 1] == "progress" for i, name in enumerate(names) if name == "top5")


def test_fake_scores_follow_the_topics_and_are_spread_out():
    events, _ = match()
    scores = {data["call"]["number"]: data["call"]["fit_score"] for name, data in events if name == "progress"}
    assert scores["FAKE-01"] >= 8  # tumour metastasis immunotherapy
    assert scores["FAKE-09"] <= 4  # diabetes insulin obesity
    assert len(set(scores.values())) >= 6
    assert any(5 <= score <= 7 for score in scores.values())


def test_progress_is_sent_while_other_calls_are_still_being_scored(monkeypatch: pytest.MonkeyPatch):
    finished = []

    class CountingLLM(fakes.FakeLLM):
        async def fill_form(self, form, prompt):
            answer = await super().fill_form(form, prompt)
            finished.append(form.__name__)
            return answer

    async def scored_at_first_progress() -> int:
        async for event, _ in agent.stream_matches(BODY["researcher"]):
            if event == "progress":
                return finished.count("Check")
        raise AssertionError("no progress event")

    monkeypatch.setattr(agent, "make_llm", CountingLLM)
    monkeypatch.setattr(fakes, "DELAY_SECONDS", (0.0, 0.3))
    assert asyncio.run(scored_at_first_progress()) < 15


def test_heartbeat_is_sent_while_waiting(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api, "HEARTBEAT_SECONDS", 0.02)
    monkeypatch.setattr(fakes, "DELAY_SECONDS", (0.1, 0.1))
    _, text = match()
    assert ": heartbeat\n\n" in text


def test_nothing_found_still_ends_with_an_empty_top5(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fakes, "SAMPLES", [])
    events, _ = match()
    assert [name for name, _ in events] == ["profile", "found", "top5", "done"]
    assert events[2][1] == {"calls": [], "final": True}


def test_vague_text_is_asked_for_detail_and_nothing_is_scored():
    events, _ = match({"researcher": "I study the brain"})
    assert [name for name, _ in events] == ["profile", "need_detail"]
    assert "specific topic" in events[1][1]["message"]
    answer = asyncio.run(agent.find_matches("I study the brain"))
    assert (answer["top5"], answer["checked"]) == ([], 0)


def test_a_failure_ends_with_an_error_event_without_details(monkeypatch: pytest.MonkeyPatch):
    def broken_search() -> None:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(agent, "make_search", broken_search)
    events, text = match()
    assert [name for name, _ in events] == ["profile", "error"]
    assert "secret detail" not in text


def test_wrong_demo_code_is_refused(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEMO_CODE", "right")
    with TestClient(api.app) as client:
        assert client.post("/v1/match", json=BODY | {"code": "wrong"}).status_code == 403


def test_health_shows_the_version(monkeypatch: pytest.MonkeyPatch):
    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"status": "ok", "version": "dev"}
        monkeypatch.setenv("APP_VERSION", "abc123")
        assert client.get("/health").json() == {"status": "ok", "version": "abc123"}


def test_page_is_served():
    with TestClient(api.app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "<title>FundMatch</title>" in response.text


def test_each_step_is_logged_once_with_the_same_request_id():
    lines = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(json.loads(record.getMessage()))

    handler = Collect()
    logging.getLogger("fundmatch").addHandler(handler)
    try:
        match()
    finally:
        logging.getLogger("fundmatch").removeHandler(handler)
    assert [line["step"] for line in lines] == ["profile", "retrieve", *["check"] * 15, "rank"]
    assert len({line["request_id"] for line in lines}) == 1
    assert lines[0]["request_id"] != "-"
    assert all(line["duration_ms"] >= 0 for line in lines)


def test_the_cloud_function_still_answers_in_one_go(agent_function):
    with flask.Flask("test").test_request_context(method="POST", json=BODY):
        answer = agent_function.match(flask.request)
    assert set(answer) == {"profile", "top5", "checked", "dropped_not_eligible"}
    assert answer["checked"] == 15
    assert answer["top5"][0]["fit_score"] >= 8
