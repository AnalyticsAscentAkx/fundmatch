"""A text that is too vague: ask once, continue with the answer, and mark the results as weak if it is still vague."""
import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient

from fundmatch import agent, api, fakes

VAGUE = "I study the brain"
CLEAR_ANSWER = "Dementia, ageing neurons, imaging"
VAGUE_ANSWER = "not sure"
pytestmark = pytest.mark.usefixtures("fake_mode")


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every profile prompt the model receives."""
    seen = []

    class RecordingLLM(fakes.FakeLLM):
        async def fill_form(self, form, prompt):
            if form.__name__ == "Profile":
                seen.append(prompt)
            return await super().fill_form(form, prompt)

    monkeypatch.setattr(agent, "make_llm", RecordingLLM)
    return seen


def send(client: TestClient, **body: str) -> list[tuple[str, dict]]:
    response = client.post("/v1/match", json={"researcher": VAGUE} | body)
    assert response.status_code == 200
    blocks = [b.split("\n") for b in response.text.strip().split("\n\n") if not b.startswith(":")]
    return [(event.removeprefix("event: "), json.loads(data.removeprefix("data: "))) for event, data in blocks]


def names(events: list[tuple[str, dict]]) -> list[str]:
    return [name for name, _ in events]


def final_calls(events: list[tuple[str, dict]]) -> list[dict]:
    return [data for name, data in events if name == "top5"][-1]["calls"]


def test_vague_text_gets_a_question_and_no_scores():
    with TestClient(api.app) as client:
        events = send(client)
    assert names(events) == ["profile", "question"]
    assert events[1][1]["question"].endswith("?")
    assert events[1][1]["thread_id"]


def test_the_answer_resumes_the_same_search(prompts: list[str]):
    with TestClient(api.app) as client:
        thread_id = send(client)[1][1]["thread_id"]
        # A different text here proves that the paused search is resumed, not started again.
        events = send(client, researcher="something else", thread_id=thread_id, answer=CLEAR_ANSWER)
    assert names(events) == ["profile", "found", *["progress", "top5"] * 15, "done"]
    assert prompts[1].endswith(f"{VAGUE}\n{CLEAR_ANSWER}")
    assert not any(call.get("weak") for call in final_calls(events))


def test_asks_only_once_and_then_marks_the_results_as_weak(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MIN_FIT", "0")  # without this, low scores would be marked as weak anyway
    with TestClient(api.app) as client:
        thread_id = send(client)[1][1]["thread_id"]
        events = send(client, thread_id=thread_id, answer=VAGUE_ANSWER)
    assert "question" not in names(events)
    assert names(events)[-1] == "done"
    assert all(call["weak"] for name, data in events if name == "top5" for call in data["calls"])
    assert len(final_calls(events)) == 5


def test_an_answer_still_works_when_the_server_forgot_the_search(prompts: list[str]):
    with TestClient(api.app) as client:
        events = send(client, thread_id="unknown", answer=CLEAR_ANSWER)
        assert names(events)[-1] == "done"
        assert "question" not in names(send(client, thread_id="unknown", answer=VAGUE_ANSWER))
    assert prompts[0].endswith(f"{VAGUE}\n{CLEAR_ANSWER}")
    assert len(prompts) == 2  # one per request: no extra model request


def test_two_paused_searches_do_not_mix(prompts: list[str]):
    with TestClient(api.app) as client:
        first = send(client)[1][1]["thread_id"]
        second = send(client, researcher="I study the heart")[1][1]["thread_id"]
        assert first != second
        send(client, thread_id=first, answer=CLEAR_ANSWER)
    assert prompts[-1].endswith(f"{VAGUE}\n{CLEAR_ANSWER}")


def test_memory_keeps_only_the_newest_paused_searches(monkeypatch: pytest.MonkeyPatch):
    agent._waiting.clear()
    agent._finished.clear()
    agent.checkpointer.storage.clear()
    monkeypatch.setattr(agent, "MAX_WAITING", 2)
    with TestClient(api.app) as client:
        ids = [send(client)[1][1]["thread_id"] for _ in range(3)]
        assert set(agent.checkpointer.storage) == set(ids[1:])
        for thread_id in ids[1:]:
            send(client, thread_id=thread_id, answer=CLEAR_ANSWER)
    assert set(agent.checkpointer.storage) == set(ids[1:])  # finished searches are kept for follow-up questions
    assert not agent._waiting
    assert list(agent._finished) == ids[1:]


def test_an_answer_needs_the_demo_code_too(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEMO_CODE", "right")
    body = {"researcher": VAGUE, "thread_id": "x", "answer": CLEAR_ANSWER, "code": "wrong"}
    with TestClient(api.app) as client:
        assert client.post("/v1/match", json=body).status_code == 403


def test_one_go_cannot_ask_so_the_results_are_weak(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MIN_FIT", "0")
    result = asyncio.run(agent.find_matches(VAGUE))
    assert result["checked"] == 15
    assert all(call["weak"] for call in result["top5"])


def test_logs_never_contain_the_text_or_the_answer(caplog: pytest.LogCaptureFixture):
    logger = logging.getLogger("fundmatch")
    logger.addHandler(caplog.handler)
    try:
        with TestClient(api.app) as client:
            thread_id = send(client)[1][1]["thread_id"]
            send(client, thread_id=thread_id, answer=CLEAR_ANSWER)
    finally:
        logger.removeHandler(caplog.handler)
    assert '"step": "ask"' in caplog.text
    assert "brain" not in caplog.text
    assert "Dementia" not in caplog.text


def test_the_profile_prompt_forbids_inventing(prompts: list[str]):
    asyncio.run(agent.find_matches(VAGUE))
    assert "Use only what the researcher wrote" in prompts[0]
    assert "Never invent" in prompts[0]


def test_page_has_the_question_and_an_answer_box():
    with TestClient(api.app) as client:
        page = client.get("/").text
    assert 'id="question-text"' in page
    assert '<textarea id="answer"' in page
