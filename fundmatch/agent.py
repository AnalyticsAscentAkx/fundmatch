"""The FundMatch agent: researcher description -> top 5 NIH calls with fit and eligibility proof.

LangGraph flow:  profile -> too vague? -- no --> retrieve -> (check x N, in parallel) -> rank
                              |-- yes -> ask -> profile (at most once)
The ask step pauses the graph with interrupt(); the researcher's answer resumes it with Command(resume=...).
Run it in one go with find_matches(), or step by step with stream_matches().
A finished search stays saved under its thread_id, so follow-up questions (fundmatch/followup.py) can use it.
"""
import asyncio
import operator
import re
import uuid
from collections import deque
from collections.abc import AsyncIterator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from fundmatch.config import settings
from fundmatch.llm import make_llm
from fundmatch.logs import log_step
from fundmatch.models import FundingCall
from fundmatch.search import make_search

DEFAULT_ORGANISATION = "Charite Berlin, Germany (non-US)"
MAX_TEXT = 5000  # characters of the researcher's text that are used
MAX_WAITING = 1000  # paused searches kept in memory; the oldest is dropped first
MAX_FINISHED = 300  # finished searches kept in memory for follow-up questions; the least recently used goes first
MAX_MESSAGES = 40  # follow-up messages kept per search, newest
DEFAULT_QUESTION = ("Could you tell us a bit more: which disease or biological topic, which region or cell type, "
                    "and which methods do you work with?")


# ---------- structured outputs (the forms Gemini must fill in) ----------
class Profile(BaseModel):
    specific: bool = Field(description="True if the text names at least one concrete topic, such as a disease, molecule, "
                                       "organism, cell type, technology or method. False if it only names a broad "
                                       "field or organ, e.g. 'I do cancer research'")
    summary: str = Field(description="1-3 sentences describing the research, in plain scientific English, "
                                     "with only what the text says. One short sentence if the text is short")
    keywords: list[str] = Field(description="Up to 10 specific technical terms from the text, lowercase, e.g. "
                                            "'metastasis'. Fewer, or none, if the text has fewer")
    question: str = Field(default="", description="Only if specific is false: one short, friendly question asking for "
                                                  "the 1-3 most useful missing details together, e.g. region or cell "
                                                  "type, method, disease. Otherwise empty")


class Check(BaseModel):
    fit_score: int = Field(ge=0, le=10, description="How well the call's science matches the researcher, 0-10")
    fit_reason: str = Field(description="One sentence: why it fits or not")


# ---------- shared state (the notebook passed between nodes) ----------
def _last_messages(old: list[dict], new: list[dict]) -> list[dict]:
    return (old + new)[-MAX_MESSAGES:]


class State(TypedDict, total=False):
    researcher: str          # free-text description or abstract(s)
    organisation: str        # e.g. "Charite Berlin, Germany"
    asked: bool              # the one question was used up (or cannot be asked)
    profile: dict
    candidates: list[FundingCall]
    checks: Annotated[list[dict], operator.add]   # filled in parallel, merged by adding lists
    top: list[dict]
    messages: Annotated[list[dict], _last_messages]  # follow-up questions and answers, oldest first


# ---------- nodes ----------
async def profile(state: State) -> dict:
    with log_step("profile"):
        p = await make_llm().fill_form(
            Profile,
            "Summarise this researcher's scientific focus for matching to funding calls. "
            "Use only what the researcher wrote. Never invent, guess or add topics, methods, diseases or goals "
            "that the text does not mention, even if they are likely.\n\n" + state["researcher"])
    return {"profile": p.model_dump()}


def is_vague(state: State) -> bool:
    return not state["profile"]["specific"]


def too_vague(state: State) -> str:
    """Ask the researcher when the text is too vague, but only once."""
    return "ask" if is_vague(state) and not state.get("asked") else "retrieve"


def _with_answer(researcher: str, answer: str) -> str:
    return f"{researcher}\n{answer[:MAX_TEXT]}"


async def ask(state: State) -> dict:
    """Pause until the researcher answers. LangGraph runs this step again from the top when the answer arrives.

    The pause itself is logged with the status "GraphInterrupt".
    """
    with log_step("ask"):
        answer = interrupt(state["profile"]["question"] or DEFAULT_QUESTION)
    return {"researcher": _with_answer(state["researcher"], answer), "asked": True}


async def retrieve(state: State) -> dict:
    """Hybrid search: meaning (embeddings) + exact keywords, then keep the TOP_K best.

    The search itself is not async, so it runs in a thread and does not hold up other requests.
    """
    p = state["profile"]
    with log_step("retrieve"):
        calls = await asyncio.to_thread(make_search().search, p["summary"], settings.top_k, p["keywords"])
    return {"candidates": calls}


def fan_out(state: State) -> list[Send] | str:
    """One 'check' task per candidate; LangGraph runs them in parallel. Nothing found: go straight to rank."""
    if not state["candidates"]:
        return "rank"
    return [Send("check", {"call": c, "profile": state["profile"], "organisation": state["organisation"]})
            for c in state["candidates"]]


def is_us(organisation: str) -> bool:
    o = organisation.lower()
    return "non-us" not in o and bool(re.search(r"\b(usa|u\.s\.|united states)\b", o))


def eligibility(call: FundingCall, organisation: str) -> str:
    """Eligibility from the nightly pre-computed rules (step 6), no model call needed."""
    return {True: "yes", False: "no", None: "unclear"}[call.is_eligible(is_us(organisation))]


async def check(task: dict) -> dict:
    """Gemini judges scientific fit only; eligibility and its proof quote come from the rules table."""
    c, p = task["call"], task["profile"]
    with log_step("check"):
        r = await make_llm().fill_form(
            Check, f"Researcher: {p['summary']}\n\nFunding call:\nTitle: {c.title}\nSynopsis: {c.synopsis}\n\n"
            "Judge how well the call's science fits this researcher.")
    out = r.model_dump() | {"id": c.id, "number": c.number, "title": c.title, "distance": c.distance}
    out["close_date"] = str(c.close_date or "")
    out["eligible"] = eligibility(c, task["organisation"])
    out["eligibility_quote"] = c.quote
    out["quote_verified"] = c.quote_verified
    return {"checks": [out]}


def best_calls(checks: list[dict]) -> list[dict]:
    """The best 5 of the calls checked so far."""
    min_fit = settings.min_fit  # hide weak matches instead of padding the top 5
    ok = [c for c in checks if c["eligible"] != "no"]
    ok.sort(key=lambda c: (c["fit_score"], c["eligible"] == "yes", -c["distance"]), reverse=True)
    keep = [c for c in ok if c["fit_score"] >= min_fit]
    if not keep:  # nothing strong: show the 3 closest, marked as weak, instead of an empty page
        keep = [dict(c, weak=True) for c in ok[:3]]
    return keep[:5]


def rank(state: State) -> dict:
    with log_step("rank"):
        return {"top": best_calls(state["checks"])}


# ---------- the graph ----------
graph = StateGraph(State)
graph.add_node("profile", profile)
graph.add_node("ask", ask)
graph.add_node("retrieve", retrieve)
graph.add_node("check", check)
graph.add_node("rank", rank)
graph.add_edge(START, "profile")
graph.add_conditional_edges("profile", too_vague, ["ask", "retrieve"])
graph.add_edge("ask", "profile")
graph.add_conditional_edges("retrieve", fan_out, ["check", "rank"])
graph.add_edge("check", "rank")
graph.add_edge("rank", END)
checkpointer = InMemorySaver()  # remembers paused searches, in this server's memory only
app = graph.compile(checkpointer=checkpointer)
_waiting: deque[str] = deque()  # thread ids of searches waiting for an answer, oldest first
_finished: deque[str] = deque()  # thread ids of finished searches, kept for follow-up questions, oldest first


def _inputs(researcher: str, organisation: str, asked: bool = False) -> State:
    return {"researcher": researcher[:MAX_TEXT], "organisation": organisation, "asked": asked}


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _keep_waiting(thread_id: str) -> None:
    """Remember a paused search. Forget the oldest ones, so unanswered questions cannot fill the memory."""
    _waiting.append(thread_id)
    while len(_waiting) > MAX_WAITING:
        checkpointer.delete_thread(_waiting.popleft())


def _keep_finished(thread_id: str) -> None:
    """Remember a finished search for follow-up questions, as the most recently used one.

    Forget the least recently used ones, so they cannot fill the memory.
    """
    if thread_id in _finished:
        _finished.remove(thread_id)
    _finished.append(thread_id)
    while len(_finished) > MAX_FINISHED:
        checkpointer.delete_thread(_finished.popleft())


async def saved_search(thread_id: str) -> State:
    """The saved state of a finished search, or {} if this server does not know it (restart, other copy)."""
    if not thread_id:
        return {}
    snapshot = await app.aget_state(_config(thread_id))
    return snapshot.values if "top" in snapshot.values and not snapshot.interrupts else {}


async def save_followup(thread_id: str, values: State) -> None:
    """Save the thread again with these values; "messages" is the whole new list, not an addition.

    The thread is stored as one checkpoint, so its memory does not grow with every follow-up question.
    """
    config = _config(thread_id)
    state = (await app.aget_state(config)).values | values
    checkpointer.delete_thread(thread_id)
    await app.aupdate_state(config, state, as_node="rank")
    _keep_finished(thread_id)


async def _resume(researcher: str, organisation: str, thread_id: str, answer: str) -> Command | State:
    """What continues a paused search.

    If this server does not know the search (it restarted, or another copy of it asked the question), start again
    with the text and the answer together. That gives the same result and needs no extra model request.
    """
    if (await app.aget_state(_config(thread_id))).interrupts:
        return Command(resume=answer)
    inputs = _inputs(researcher, organisation, asked=True)
    return inputs | {"researcher": _with_answer(inputs["researcher"], answer)}


def dropped_calls(checks: list[dict]) -> list[str]:
    return [c["number"] for c in checks if c["eligible"] == "no"]


def _shown(calls: list[dict], vague: bool) -> list[dict]:
    """The top calls; all marked as weak if the text stayed too vague to trust the scores."""
    return [c | {"weak": True} for c in calls] if vague else calls


async def find_matches(researcher: str, organisation: str = DEFAULT_ORGANISATION) -> dict:
    """Run the whole agent and return one answer at the end. It cannot ask, so a vague text gives weak results."""
    thread_id = uuid.uuid4().hex
    try:
        result = await app.ainvoke(_inputs(researcher, organisation, asked=True), _config(thread_id))
    finally:
        checkpointer.delete_thread(thread_id)
    checks = result.get("checks", [])
    return {"profile": result["profile"], "top5": _shown(result["top"], is_vague(result)),
            "checked": len(checks), "dropped_not_eligible": dropped_calls(checks)}


async def stream_matches(researcher: str, organisation: str = DEFAULT_ORGANISATION, thread_id: str = "",
                         answer: str | None = None) -> AsyncIterator[tuple[str, dict]]:
    """Run the agent and yield (event, data) as soon as each step finishes.

    A vague text ends with a "question" event. To continue, call this again with its thread_id and the answer.
    """
    thread_id = thread_id if thread_id and answer is not None else uuid.uuid4().hex
    start = (_inputs(researcher, organisation) if answer is None
             else await _resume(researcher, organisation, thread_id, answer))
    checks: list[dict] = []
    total, vague, paused, finished = 0, False, False, False
    if thread_id in _waiting:
        _waiting.remove(thread_id)
    try:
        async for update in app.astream(start, _config(thread_id), stream_mode="updates"):
            for step, output in update.items():
                if step == "profile":
                    vague = is_vague(output)
                    yield "profile", output["profile"]
                elif step == "__interrupt__":
                    paused = True
                    _keep_waiting(thread_id)
                    yield "question", {"question": output[0].value, "thread_id": thread_id}
                elif step == "retrieve":
                    total = len(output["candidates"])
                    yield "found", {"count": total}
                elif step == "check":
                    checks += output["checks"]
                    yield "progress", {"scored": len(checks), "total": total, "call": output["checks"][0]}
                    if len(checks) < total:  # after the last score, the rank step sends the final top 5
                        yield "top5", {"calls": _shown(best_calls(checks), vague), "final": False}
                elif step == "rank":
                    yield "top5", {"calls": _shown(output["top"], vague), "final": True}
        finished = not paused
    finally:
        if finished:
            _keep_finished(thread_id)
        elif not paused:  # it broke or the reader left: nothing to follow up on
            checkpointer.delete_thread(thread_id)
    if finished:
        yield "done", {"checked": len(checks), "dropped_not_eligible": dropped_calls(checks), "thread_id": thread_id}
