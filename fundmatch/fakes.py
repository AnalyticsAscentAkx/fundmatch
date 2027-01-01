"""Stand-ins for BigQuery and Gemini, for demos and tests: SEARCH=fake and LLM_BACKEND=fake.

No network, no cost. The calls are invented. Scores depend on shared words, plus a fixed variation per call.
"""
import asyncio
import random
import re
import zlib
from collections.abc import Callable, Sequence
from typing import TypeVar

from pydantic import BaseModel

from fundmatch.models import FundingCall

Form = TypeVar("Form", bound=BaseModel)
DELAY_SECONDS = (0.5, 2.0)  # shortest and longest pretend thinking time
COMMON_WORDS = {"about", "their", "these", "study", "studies", "research", "using", "which", "between", "sample"}

# topics, foreign organisations allowed (None = the call does not say)
SAMPLES: list[tuple[str, bool | None]] = [
    ("tumour metastasis immunotherapy", True),
    ("tumour microenvironment imaging", True),
    ("cancer screening prevention", None),
    ("metastasis genomics", False),
    ("cardiac stroke hypertension", True),
    ("heart failure regeneration", None),
    ("dementia neurons ageing", True),
    ("stroke rehabilitation", False),
    ("diabetes insulin obesity", True),
    ("malaria vaccine antibodies", True),
    ("antibiotic resistance bacteria", None),
    ("childhood asthma pollution", False),
    ("depression sleep adolescents", True),
    ("genomics machine learning", None),
    ("kidney transplant immunology", True),
]
QUOTES = {True: "Foreign organisations may apply.", False: "Foreign organisations may not apply.", None: ""}


def _sample_call(i: int, topics: str, foreign_orgs_allowed: bool | None) -> FundingCall:
    quote = QUOTES[foreign_orgs_allowed]
    return FundingCall(number=f"FAKE-{i:02}", title=f"Sample call: {topics}", synopsis=topics,
                       foreign_orgs_allowed=foreign_orgs_allowed, quote=quote, quote_verified=bool(quote),
                       close_date="2027-06-30", distance=round(0.2 + i / 100, 3))


class FakeSearch:
    """Always finds the same sample calls."""

    def search(self, text: str, k: int, keywords: Sequence[str] = ()) -> list[FundingCall]:
        return [_sample_call(i, *sample) for i, sample in enumerate(SAMPLES, start=1)][:k]


def _long_words(text: str) -> list[str]:
    """Words of 5+ letters without the common ones, each once, in order."""
    return [w for w in dict.fromkeys(re.findall(r"[a-z]{5,}", text.lower())) if w not in COMMON_WORDS]


def _profile_answer(prompt: str) -> dict:
    text = prompt.split("\n\n", 1)[-1]
    words = _long_words(text)
    specific = len(words) > 1
    question = "" if specific else "Which disease, which cell type and which methods do you work with?"
    return {"specific": specific, "summary": text[:300], "keywords": words[:10], "question": question}


def _score(shared: int, synopsis: str) -> int:
    """0-4 without shared topics, 5-7 with one, 8-10 with more. The same call always gets the same score."""
    lowest, steps = {0: (0, 5), 1: (5, 3)}.get(shared, (8, 3))
    return lowest + zlib.crc32(synopsis.encode()) % steps


def _check_answer(prompt: str) -> dict:
    researcher, _, call = prompt.partition("Funding call:")
    synopsis = call.partition("Synopsis:")[2].split("\n")[0]  # only that line, not the instructions after it
    shared = [w for w in _long_words(synopsis) if w in _long_words(researcher)]
    reason = f"Shared topics with the researcher: {', '.join(shared)}." if shared else "No shared topics."
    return {"fit_score": _score(len(shared), synopsis), "fit_reason": f"(fake) {reason}"}


def _followup_answer(prompt: str) -> dict:
    """Answers only 'why does it fit' questions, with the first saved fit reason. Anything else: not in the data."""
    question = prompt.rpartition("Question:")[2].lower()
    reason = re.search(r"^Fit reason: (.+)$", prompt, re.MULTILINE)
    if reason and re.search(r"\b(why|relevant|fit)\b", question):
        return {"in_data": True, "answer": f"(fake) {reason[1]}", "quote": reason[1]}
    return {"in_data": False, "answer": "", "quote": ""}


def _answer(fields: dict, prompt: str) -> dict:
    if "fit_score" in fields:
        return _check_answer(prompt)
    if "in_data" in fields:
        return _followup_answer(prompt)
    return _profile_answer(prompt)


class FakeLLM:
    """Fills in the agent's forms after a short random wait."""

    async def fill_form(self, form: type[Form], prompt: str) -> Form:
        await asyncio.sleep(random.uniform(*DELAY_SECONDS))
        return form(**_answer(form.model_fields, prompt))

    def json_asker(self) -> Callable[[str], tuple[str, int, int]]:
        return lambda prompt: ('{"foreign_orgs_allowed": null, "quotes": []}', 0, 0)
