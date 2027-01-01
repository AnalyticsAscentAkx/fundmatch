"""Follow-up questions about a finished search, answered from the saved top 5 and its message history.

Three routes, picked by plain rules. When the rules are unsure they take the cheap path: explain, or ask the
researcher to say more. Only a question that clearly adds research details starts a new search.
  filter  - deadlines, open or closed, who may apply, sorting, hiding: plain Python, no model request
  explain - why a call fits, what it says: one model request that sees only the calls the question is about,
            the last 6 messages and a short memory of older ones. It may answer only from that saved data
  search  - the researcher adds details: a new search with the old text plus the new details
If this server does not know the search (it restarted, or another copy ran it), the page sends its own copy
of the top 5 and the messages, and the search is saved again under the same thread_id.
"""
import re
import uuid
from collections.abc import AsyncIterator
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from fundmatch import agent
from fundmatch.agent import DEFAULT_ORGANISATION, MAX_MESSAGES, MAX_TEXT, State
from fundmatch.llm import make_llm
from fundmatch.logs import log_step

RECENT = 6  # messages sent to the model word for word
MEMORY_CHARS = 300  # the short memory of all older messages
MIN_QUOTE_WORDS = 5  # a shorter quote ("yes", "Call 3") proves nothing
NOT_IN_DATA = "Not in the data: the saved details of {calls} do not say this. Check the full call on Grants.gov."
NO_SEARCH = "There are no saved results to ask about. Please run a search first."
NO_SUCH_CALL = "Your results show {count} calls, so there is no call {place}."
CLARIFY = ("Sorry, I am not sure what you would like to know. You can ask about deadlines or who may apply "
           "(\"Is call 1 open?\"), why a call fits (\"Why is call 2 relevant?\"), or add details about your work "
           "to search again (\"We also work on mouse models\").")
NEED_DETAILS = ("To search again, tell me what to add about your research, e.g. \"We also work on mouse models\" "
                "or \"Search for calls on kidney transplants\".")
ELIGIBLE = {"yes": "you may apply", "no": "you may not apply", "unclear": "unclear whether you may apply"}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "last": -1}  # -1: the last one shown

# A new search costs about 16 model requests, so only clear new research details start one.
SEARCH_WORDS = re.compile(r"\b((i|we) also (work|study|research|use|focus)|(my|our) (lab|group|research|work) (also|now)"
                          r"|(search( again)?|find (me )?(other |more |new )?(calls|grants|funding)) (for|on|about) "
                          r"(?!(it|them|this|that|call)\b)\w+)")
# Asks for a new search but says nothing new about the research: ask for the details instead of searching.
SEARCH_COMMANDS = re.compile(r"\b(new search|search again|start over|update my profile|add (this|that) to my profile"
                             r"|find (me )?(other|more|new|different) (calls|grants|funding))\b")
WHY_WORDS = re.compile(r"\b(why|explain|how come|reason|relevant)\b")
ELIGIBLE_WORDS = re.compile(r"\b(eligib\w*|(may|can) (i|we) (also )?apply|(i|we) (also )?(may|can|cannot|can['’]t"
                            r"|can not|may not) apply|open to|foreign|international|non-us|who (can|may) apply)\b")
DEADLINE_WORDS = re.compile(r"\b(open|closed?|closes|closing|deadlines?|due|expir\w*|soonest|earliest|latest)\b")
SORT_WORDS = re.compile(r"\b(sort|(order|rank)(ed)? by|ranking|highest|lowest)\b")  # not "in order to"
KEEP_WORDS = re.compile(r"\b(only|just)\b")
DROP_WORDS = re.compile(r"\b(hide|remove|without|except|exclude|drop)\b")
# Asks for more than the saved fields hold: the model answers the whole question from the saved details.
MORE_WORDS = re.compile(r"\b(budget|amount|money|cost|requirements?|describe|how much|aims?|topics?)\b")
EXPLAIN_WORDS = re.compile(r"\b(what|which|tell me|more about|describe|details?|budget|amount|money|cost|requirements?"
                           r"|fit|fits|about|how much|how many|who|when|does|is)\b")

Route = Literal["filter", "explain", "search", "clarify"]


# ---------- structured output ----------
class FollowupAnswer(BaseModel):
    in_data: bool = Field(description="True only if the saved call details below contain the answer")
    answer: str = Field(description="1-3 plain sentences, using only the saved call details. Empty if in_data is "
                                    "false")
    quote: str = Field(description="Words copied exactly from the saved call details that support the answer. "
                                   "Empty if in_data is false")


# ---------- which route, which calls ----------
def _filter_words(q: str) -> bool:
    return any(words.search(q) for words in (ELIGIBLE_WORDS, DEADLINE_WORDS, SORT_WORDS, KEEP_WORDS, DROP_WORDS))


def rule_route(question: str) -> Route:
    """The route from the words of the question. Unsure: the cheaper route, or "clarify" (no model request)."""
    q = question.lower()
    if WHY_WORDS.search(q):
        return "explain"
    if _filter_words(q):
        return "explain" if MORE_WORDS.search(q) else "filter"
    if SEARCH_WORDS.search(q):
        return "search"
    if EXPLAIN_WORDS.search(q):
        return "explain"
    return "clarify"


def referenced(question: str, calls: list[dict], messages: list[dict]) -> list[int]:
    """Places of the calls the question names: 'call 2', '#2', 'second', or a call number. May be past the end.

    'it' or 'that call' means the calls of the last question. Nothing named: [] (all calls).
    """
    q = question.lower()
    places = {int(n) for n in re.findall(r"(?:\bcall|#)\s*#?([1-9])\b", q)}
    places |= {n if n > 0 else len(calls) for word, n in ORDINALS.items() if re.search(rf"\b{word} (call|one)\b", q)}
    places |= {i for i, c in enumerate(calls, start=1) if c["number"].lower() in q}
    if not places and re.search(r"\b(it|this call|that call|that one|this one)\b", q):
        places = set(next((m["calls"] for m in reversed(messages) if m.get("calls")), []))
    return sorted(places)


# ---------- filter: plain Python ----------
def _close(call: dict) -> date | None:
    try:
        return date.fromisoformat(str(call.get("close_date") or "")[:10])
    except ValueError:
        return None


def deadline_text(call: dict, today: date) -> str:
    closes = _close(call)
    if closes is None:
        return "no deadline in the saved data"
    if closes < today:
        return f"closed on {closes}"
    return f"open, closes {closes} ({(closes - today).days} days left)"


def eligibility_text(call: dict) -> str:
    text = ELIGIBLE[call["eligible"]]
    return f"{text}: “{call['eligibility_quote']}”" if call.get("eligibility_quote") else text


def _line(place: int, call: dict, detail: str) -> str:
    return f"Call {place}, {call['number']}: {detail}."


def _summary(call: dict, today: date) -> str:
    return f"fit {call['fit_score']}/10, {ELIGIBLE[call['eligible']]}, {deadline_text(call, today)}"


def filter_answer(question: str, calls: list[dict], places: list[int], today: date) -> str:
    """Answer deadline, eligibility, sorting and hiding questions from the saved fields, without a model.

    "only"/"just" keep what matches; "hide"/"remove"/"without" leave out the named calls, or what does not match.
    """
    q = question.lower()
    keep, drop = bool(KEEP_WORDS.search(q)), bool(DROP_WORDS.search(q))
    rows = list(enumerate(calls, start=1))
    if places:
        rows = [(p, c) for p, c in rows if (p in places) != drop]
    if ELIGIBLE_WORDS.search(q):
        if keep:
            rows = [(p, c) for p, c in rows if c["eligible"] == "yes"]
        elif drop and not places:
            rows = [(p, c) for p, c in rows if c["eligible"] != "no"]
        lines = [_line(p, c, eligibility_text(c)) for p, c in rows]
    elif SORT_WORDS.search(q) and not DEADLINE_WORDS.search(q):
        rows.sort(key=lambda r: r[1]["fit_score"], reverse="lowest" not in q)
        lines = [_line(p, c, f"fit {c['fit_score']}/10, {c['title']}") for p, c in rows]
    elif DEADLINE_WORDS.search(q):
        if keep or (drop and not places):
            rows = [(p, c) for p, c in rows if _close(c) is None or _close(c) >= today]
        if re.search(r"\b(soonest|earliest|latest|first|sort|order by)\b", q):
            rows.sort(key=lambda r: _close(r[1]) or date.max, reverse="latest" in q)
        lines = [_line(p, c, deadline_text(c, today)) for p, c in rows]
    else:
        lines = [_line(p, c, _summary(c, today)) for p, c in rows]
    return "\n".join(lines) or "None of the saved calls match."


# ---------- explain: one model request, only saved data ----------
def memory(messages: list[dict]) -> str:
    """A very short memory of the messages older than the last RECENT: the earlier questions, cut short."""
    older = [m["text"][:60] for m in messages[:-RECENT] if m["role"] == "researcher"]
    return ("Earlier questions: " + "; ".join(older))[:MEMORY_CHARS] if older else ""


def call_details(place: int, call: dict, synopsis: str) -> str:
    return "\n".join([f"Call {place}: {call['number']}", f"Title: {call['title']}",
                      f"Synopsis: {synopsis or 'not saved'}", f"Fit score: {call['fit_score']}/10",
                      f"Fit reason: {call['fit_reason']}", f"Deadline: {call.get('close_date') or 'not saved'}",
                      f"May apply: {call['eligible']}", f"Eligibility quote: {call.get('eligibility_quote') or ''}"])


def explain_prompt(question: str, details: list[str], messages: list[dict]) -> str:
    recent = "\n".join(f"{m['role']}: {' '.join(m['text'].split())}" for m in messages[-RECENT:])
    return ("You answer a researcher's follow-up question about funding calls that FundMatch already found for them.\n"
            "Use only the saved call details below. Do not use anything you know from elsewhere. "
            "If the details do not contain the answer, set in_data to false and leave answer and quote empty. "
            "Never guess or invent amounts, dates, rules or requirements.\n\n"
            f"{memory(messages)}\nLast messages:\n{recent or '(none)'}\n\n"
            "Saved call details:\n" + "\n\n".join(details) + f"\n\nQuestion: {question}")


def _plain(text: str) -> str:
    return " ".join(text.lower().split())


def call_texts(call: dict, synopsis: str) -> list[str]:
    """The saved texts a quote may come from. Labels and single values ("yes", "8/10") are not among them."""
    texts = [call["title"], synopsis, call.get("eligibility_quote") or "", call["fit_reason"]]
    return [t for t in texts if t]


def _numbers(text: str) -> set[str]:
    """Whole numbers, amounts and date parts, without "$" or a closing full stop: "$250,000." -> "250,000"."""
    return {n.rstrip(".,") for n in re.findall(r"\d[\d,.]*", text)}


def _without_scores(answer: str, scores: list[int]) -> str:
    """The answer without what it may name that is not a fact to check: the calls' own fit scores ("2/10")
    and their places ("call 2")."""
    answer = re.sub(r"\bcalls? #?\d\b", " ", answer, flags=re.IGNORECASE)
    for score in scores:
        answer = re.sub(rf"\b{score}\s*/\s*10\b", " ", answer)
    return answer


def grounded(reply: FollowupAnswer, texts: list[str], dates: list[str], scores: list[int] = ()) -> bool:
    """Trust the answer only if the model says the data has it, the quote is at least MIN_QUOTE_WORDS words found
    word for word in one saved text, and every number in the answer is in those texts or the saved deadlines.
    The calls' own fit scores may be named as "N/10"; other labels and call numbers do not count, so "10" from
    "8/10" cannot prove "$10 million"."""
    quote = _plain(reply.quote)
    numbers = _numbers(_without_scores(reply.answer, list(scores)))
    return (reply.in_data and len(quote.split()) >= MIN_QUOTE_WORDS
            and any(quote in _plain(text) for text in texts)
            and numbers <= _numbers("\n".join(texts + dates)))


def _names(places: list[int]) -> str:
    return "call " + ", ".join(map(str, places)) if len(places) == 1 else "calls " + ", ".join(map(str, places))


async def explain_answer(question: str, calls: list[dict], places: list[int], synopses: dict[str, str],
                         messages: list[dict]) -> str:
    places = places or list(range(1, len(calls) + 1))
    chosen = [(p, calls[p - 1], synopses.get(calls[p - 1]["number"], "")) for p in places]
    details = [call_details(p, c, synopsis) for p, c, synopsis in chosen]
    texts = [text for _, c, synopsis in chosen for text in call_texts(c, synopsis)]
    with log_step("followup_explain"):
        reply = await make_llm().fill_form(FollowupAnswer, explain_prompt(question, details, messages))
    dates = [str(c.get("close_date") or "") for _, c, _ in chosen]
    if not grounded(reply, texts, dates, [c["fit_score"] for _, c, _ in chosen]):
        return NOT_IN_DATA.format(calls=_names(places))
    return f"{reply.answer}\nFrom the saved call: “{reply.quote.strip()}”"


# ---------- the whole follow-up ----------
def _message(n: int, role: str, text: str, route: Route | None = None, places: list[int] | None = None) -> dict:
    """One message; n counts all messages of the search, so the newer of two copies can be told apart."""
    return {"n": n, "role": role, "text": text, "route": route, "calls": places or []}


def _last_n(messages: list[dict]) -> int:
    return messages[-1].get("n", 0) if messages else 0


def newest(saved: list[dict], page: list[dict]) -> list[dict]:
    """The newer of the server's and the page's message lists (another copy of the server may have answered)."""
    return page[-MAX_MESSAGES:] if _last_n(page) > _last_n(saved) else saved


def _from_page(calls: list[dict], messages: list[dict], researcher: str, organisation: str) -> State:
    """The state rebuilt from the page's copy, for a search this server does not know."""
    if not calls:
        return {}
    return {"top": calls[:5], "messages": messages[-MAX_MESSAGES:], "researcher": researcher[:MAX_TEXT],
            "organisation": organisation}


def _pick_route(question: str) -> Route:
    with log_step("followup_route"):
        return rule_route(question)


async def _new_search(state: State, question: str, history: list[dict]) -> AsyncIterator[tuple[str, dict]]:
    """Search again with the old text plus the new details, and carry the messages over to the new thread."""
    researcher = agent._with_answer(state.get("researcher", ""), question)
    async for event, data in agent.stream_matches(researcher, state.get("organisation") or DEFAULT_ORGANISATION):
        if event == "done":
            await agent.save_followup(data["thread_id"], {"messages": history[-MAX_MESSAGES:]})
        yield event, data


async def answer_followup(thread_id: str, question: str, calls: list[dict] | None = None,
                          messages: list[dict] | None = None, researcher: str = "",
                          organisation: str = DEFAULT_ORGANISATION,
                          today: date | None = None) -> AsyncIterator[tuple[str, dict]]:
    """Yield ("route", ...) and then ("answer", ...), or the events of a new search.

    calls, messages and researcher are the page's copy; they are used only if this server forgot the search.
    """
    question = question[:MAX_TEXT]
    state = await agent.saved_search(thread_id)
    saved = bool(state)
    thread_id = thread_id if saved or thread_id else uuid.uuid4().hex
    state = state or _from_page(calls or [], messages or [], researcher, organisation)
    if not state:
        yield "answer", {"text": NO_SEARCH, "route": None, "model_calls": 0, "thread_id": thread_id}
        return
    top, history = state["top"], newest(state.get("messages", []), messages or [])
    route, model_calls = _pick_route(question), 0
    places = referenced(question, top, history)
    n = _last_n(history)
    asked = _message(n + 1, "researcher", question, route, places)
    missing = [p for p in places if p > len(top)]
    if missing and route != "search":
        route = "filter"  # answered without the model
    if route == "search":
        reply = _message(n + 2, "fundmatch", "Started a new search with the details you added.", route)
        yield "route", {"route": route, "calls": places, "messages": [asked, reply]}
        async for event in _new_search(state, question, history + [asked, reply]):
            yield event
        return
    yield "route", {"route": route, "calls": places}
    if missing:
        text = NO_SUCH_CALL.format(count=len(top), place=missing[0])
    elif route == "clarify":
        text = NEED_DETAILS if SEARCH_COMMANDS.search(question.lower()) else CLARIFY
    elif route == "filter":
        with log_step("followup_filter"):
            text = filter_answer(question, top, places, today or date.today())
    else:
        synopses = {c.number: c.synopsis or "" for c in state.get("candidates", [])}
        text = await explain_answer(question, top, places, synopses, history)
        model_calls += 1
    new = [asked, _message(n + 2, "fundmatch", text, route, places)]
    await agent.save_followup(thread_id, (state | {"messages": (history + new)[-MAX_MESSAGES:]}) if not saved
                              else {"messages": (history + new)[-MAX_MESSAGES:]})
    yield "answer", {"text": text, "route": route, "calls": places, "model_calls": model_calls, "thread_id": thread_id,
                     "messages": new}
