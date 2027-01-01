"""Web API that shows the agent's progress live.

POST /v1/match streams server-sent events: profile, found, progress and top5 (for every scored call), done.
If the text is too vague, "question" follows profile and ends the stream. Send the same request again with the
question's thread_id and the researcher's answer to continue. "done" carries the thread_id of the finished search.
POST /v1/followup answers a question about that search: "route", then "answer" (or a new search's events).
If something breaks midway, the last event is "error".
Try it without Google Cloud: SEARCH=fake LLM_BACKEND=fake uvicorn fundmatch.api:app --port 8000
"""
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from fundmatch.agent import DEFAULT_ORGANISATION, stream_matches
from fundmatch.config import settings
from fundmatch.followup import MAX_MESSAGES, answer_followup
from fundmatch.logs import log_failure, new_request_id, setup_logging
from fundmatch.search import make_search

HEARTBEAT_SECONDS = 3.0
HEARTBEAT = ": heartbeat\n\n"  # a line starting with ":" is a comment; browsers ignore it
PAGE = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")


class MatchRequest(BaseModel):
    researcher: str = Field(min_length=1, description="What the researcher works on")
    organisation: str = DEFAULT_ORGANISATION
    thread_id: str = Field(default="", description="From the question event, only when sending an answer")
    answer: str | None = Field(default=None, description="The researcher's answer to the question")
    code: str = Field(default="", description="Demo code, only needed when DEMO_CODE is set")


class FollowupRequest(BaseModel):
    thread_id: str = Field(default="", description="From the done event of the search")
    question: str = Field(min_length=1, description="The researcher's follow-up question")
    code: str = Field(default="", description="Demo code, only needed when DEMO_CODE is set")
    # The page's copy, used only if this server forgot the search (it restarted, or another copy ran it).
    researcher: str = ""
    organisation: str = DEFAULT_ORGANISATION
    calls: list[dict] = Field(default=[], max_length=5)
    messages: list[dict] = Field(default=[], max_length=MAX_MESSAGES)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    make_search()  # a wrong or missing setting should stop the start-up, not the first search
    yield


app = FastAPI(title="FundMatch", lifespan=lifespan)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _events(body: MatchRequest | FollowupRequest) -> AsyncIterator[tuple[str, dict]]:
    if isinstance(body, FollowupRequest):
        return answer_followup(body.thread_id, body.question, body.calls, body.messages, body.researcher,
                               body.organisation)
    return stream_matches(body.researcher, body.organisation, body.thread_id, body.answer)


async def _send_matches(queue: asyncio.Queue[str | None], body: MatchRequest | FollowupRequest) -> None:
    """Put every agent event in the queue, then None to say it is finished."""
    try:
        async for event, data in _events(body):
            await queue.put(_sse(event, data))
    except Exception:  # noqa: BLE001 - the response has started, so the only way to report it is an event
        log_failure()
        await queue.put(_sse("error", {"message": "Something went wrong. Please try again."}))
    await queue.put(None)


async def _send_heartbeats(queue: asyncio.Queue[str | None]) -> None:
    while True:
        await asyncio.sleep(HEARTBEAT_SECONDS)
        await queue.put(HEARTBEAT)


async def _event_stream(body: MatchRequest | FollowupRequest) -> AsyncIterator[str]:
    """Pass on whatever arrives first: an agent event or a heartbeat. Stops all work if the reader leaves."""
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    tasks = [asyncio.create_task(_send_matches(queue, body)), asyncio.create_task(_send_heartbeats(queue))]
    try:
        while (message := await queue.get()) is not None:
            yield message
    finally:
        for task in tasks:
            task.cancel()


@app.get("/", response_class=HTMLResponse)
async def page() -> str:
    return PAGE


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": settings.app_version}


def _stream(body: MatchRequest | FollowupRequest) -> StreamingResponse:
    if settings.demo_code and body.code != settings.demo_code:
        raise HTTPException(403, "wrong demo code")
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": new_request_id()}
    return StreamingResponse(_event_stream(body), media_type="text/event-stream", headers=headers)


@app.post("/v1/match")
async def match(body: MatchRequest) -> StreamingResponse:
    return _stream(body)


@app.post("/v1/followup")
async def followup(body: FollowupRequest) -> StreamingResponse:
    return _stream(body)
