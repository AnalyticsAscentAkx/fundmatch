"""The FundMatch agent: researcher description -> top 5 NIH calls with fit and eligibility proof.

LangGraph flow:  profile -> retrieve -> (check x N, in parallel) -> rank
A text that is too vague stops after profile: the researcher is asked for more detail instead.
Run it in one go with find_matches(), or step by step with stream_matches().
"""
import asyncio
import operator
import re
from collections.abc import AsyncIterator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from fundmatch.config import settings
from fundmatch.llm import make_llm
from fundmatch.logs import log_step
from fundmatch.models import FundingCall
from fundmatch.search import make_search

DEFAULT_ORGANISATION = "Charite Berlin, Germany (non-US)"
MAX_TEXT = 5000  # characters of the researcher's text that are used
NEED_DETAIL = ("Please tell us a bit more. Add your specific topic, for example a disease, a molecule, "
               "a cell type or a method, so we can find calls that really fit.")


# ---------- structured outputs (the forms Gemini must fill in) ----------
class Profile(BaseModel):
    specific: bool = Field(description="True if the researcher's own text names at least one concrete topic, such as a "
                                       "disease, molecule, organism, cell type, technology or method. False if it only "
                                       "names a broad field or organ, e.g. 'I do cancer research'")
    summary: str = Field(description="2-3 sentences describing the research, in plain scientific English")
    keywords: list[str] = Field(description="5-10 specific technical terms, lowercase, e.g. 'metastasis'")


class Check(BaseModel):
    fit_score: int = Field(ge=0, le=10, description="How well the call's science matches the researcher, 0-10")
    fit_reason: str = Field(description="One sentence: why it fits or not")


# ---------- shared state (the notebook passed between nodes) ----------
class State(TypedDict, total=False):
    researcher: str          # free-text description or abstract(s)
    organisation: str        # e.g. "Charite Berlin, Germany"
    profile: dict
    candidates: list[FundingCall]
    checks: Annotated[list[dict], operator.add]   # filled in parallel, merged by adding lists
    top: list[dict]


# ---------- nodes ----------
async def profile(state: State) -> dict:
    with log_step("profile"):
        p = await make_llm().fill_form(
            Profile,
            "Summarise this researcher's scientific focus for matching to funding calls. "
            "Use only what the text says; do not add topics, methods or diseases it does not mention.\n\n"
            + state["researcher"])
    return {"profile": p.model_dump()}


async def retrieve(state: State) -> dict:
    """Hybrid search: meaning (embeddings) + exact keywords, then keep the TOP_K best.

    The search itself is not async, so it runs in a thread and does not hold up other requests.
    """
    p = state["profile"]
    with log_step("retrieve"):
        calls = await asyncio.to_thread(make_search().search, p["summary"], settings.top_k, p["keywords"])
    return {"candidates": calls}


def enough_detail(state: State) -> str:
    """Without a concrete topic every score would be a guess, so stop here."""
    return "retrieve" if state["profile"]["specific"] else END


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
graph.add_node("retrieve", retrieve)
graph.add_node("check", check)
graph.add_node("rank", rank)
graph.add_edge(START, "profile")
graph.add_conditional_edges("profile", enough_detail, ["retrieve", END])
graph.add_conditional_edges("retrieve", fan_out, ["check", "rank"])
graph.add_edge("check", "rank")
graph.add_edge("rank", END)
app = graph.compile()


def _inputs(researcher: str, organisation: str) -> State:
    return {"researcher": researcher[:MAX_TEXT], "organisation": organisation}


def dropped_calls(checks: list[dict]) -> list[str]:
    return [c["number"] for c in checks if c["eligible"] == "no"]


async def find_matches(researcher: str, organisation: str = DEFAULT_ORGANISATION) -> dict:
    """Run the whole agent and return one answer at the end. No calls are checked if the text is too vague."""
    result = await app.ainvoke(_inputs(researcher, organisation))
    checks = result.get("checks", [])
    return {"profile": result["profile"], "top5": result.get("top", []),
            "checked": len(checks), "dropped_not_eligible": dropped_calls(checks)}


async def stream_matches(researcher: str,
                         organisation: str = DEFAULT_ORGANISATION) -> AsyncIterator[tuple[str, dict]]:
    """Run the agent and yield (event, data) as soon as each step finishes."""
    checks: list[dict] = []
    total = 0
    async for update in app.astream(_inputs(researcher, organisation), stream_mode="updates"):
        for step, output in update.items():
            if step == "profile":
                yield "profile", output["profile"]
                if not output["profile"]["specific"]:
                    yield "need_detail", {"message": NEED_DETAIL}
                    return
            elif step == "retrieve":
                total = len(output["candidates"])
                yield "found", {"count": total}
            elif step == "check":
                checks += output["checks"]
                yield "progress", {"scored": len(checks), "total": total, "call": output["checks"][0]}
                if len(checks) < total:  # after the last score, the rank step sends the final top 5
                    yield "top5", {"calls": best_calls(checks), "final": False}
            elif step == "rank":
                yield "top5", {"calls": output["top"], "final": True}
    yield "done", {"checked": len(checks), "dropped_not_eligible": dropped_calls(checks)}
