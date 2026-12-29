"""Five research texts through the whole agent, with a fake search and a fake model.

This checks our own steps (search -> check -> rank), not the quality of Gemini or BigQuery.
"""
import asyncio
from collections.abc import Sequence

import pytest
from pydantic import BaseModel

from fundmatch import agent
from fundmatch.models import FundingCall

BERLIN = "Charite Berlin, Germany (non-US)"
BOSTON = "Boston University, USA"


def make_call(number: str, topics: str, foreign_orgs_allowed: bool | None, distance: float) -> FundingCall:
    return FundingCall(number=number, title=number, synopsis=topics, foreign_orgs_allowed=foreign_orgs_allowed,
                       quote="", quote_verified=False, id=number, distance=distance)


CALLS = [
    make_call("CANCER-OPEN", "tumour metastasis immunotherapy", True, 0.10),
    make_call("CANCER-US-ONLY", "tumour metastasis", False, 0.05),
    make_call("CANCER-UNCLEAR", "tumour screening", None, 0.20),
    make_call("HEART-OPEN", "cardiac stroke hypertension", True, 0.12),
    make_call("BRAIN-OPEN", "dementia neurons alzheimer", True, 0.15),
    make_call("BRAIN-UNCLEAR", "stroke neurons", None, 0.08),
    make_call("DIABETES-OPEN", "diabetes insulin obesity", True, 0.18),
    make_call("VACCINE-US-ONLY", "malaria vaccine antibodies", False, 0.11),
    make_call("VACCINE-OPEN", "vaccine antibodies", True, 0.22),
]
TOPICS = {word for call in CALLS for word in call.synopsis.split()}


def topics_in(text: str) -> set[str]:
    return TOPICS & set(text.lower().split())


class FakeSearch:
    """Returns the calls that share a keyword, closest first."""

    def search(self, text: str, k: int, keywords: Sequence[str] = ()) -> list[FundingCall]:
        hits = [c for c in CALLS if topics_in(c.synopsis) & set(keywords)]
        return sorted(hits, key=lambda c: c.distance)[:k]


class FakeLLM:
    """Fills in the agent's two forms with simple word counting: 4 points per shared topic, at most 10."""

    async def fill_form(self, form: type[BaseModel], prompt: str) -> BaseModel:
        if form.__name__ == "Profile":
            text = prompt.split("\n\n", 1)[1]
            return form(specific=True, summary=text, keywords=sorted(topics_in(text)))
        researcher, call = prompt.split("Funding call:")
        shared = topics_in(researcher) & topics_in(call)
        return form(fit_score=min(10, 4 * len(shared)), fit_reason="shared topics")


@pytest.mark.parametrize(("research", "organisation", "expected"), [
    pytest.param("We study how tumour metastasis responds to immunotherapy", BERLIN,
                 ["CANCER-OPEN"], id="cancer-berlin-drops-us-only"),
    pytest.param("We study why tumour cells cause metastasis", BOSTON,
                 ["CANCER-US-ONLY", "CANCER-OPEN"], id="cancer-boston-keeps-us-only"),
    pytest.param("We study how stroke damages neurons in dementia", BERLIN,
                 ["BRAIN-OPEN", "BRAIN-UNCLEAR"], id="brain-unclear-comes-second"),
    pytest.param("We develop a malaria vaccine that triggers antibodies", BERLIN,
                 ["VACCINE-OPEN"], id="vaccine-berlin-drops-best-fit"),
    pytest.param("We build insulin pumps for teenagers", BERLIN,
                 ["DIABETES-OPEN"], id="diabetes-weak-match-still-shown"),
])
def test_agent_returns_the_expected_top_calls(monkeypatch: pytest.MonkeyPatch, research: str,
                                              organisation: str, expected: list[str]):
    monkeypatch.setattr(agent, "make_search", FakeSearch)
    monkeypatch.setattr(agent, "make_llm", FakeLLM)
    result = asyncio.run(agent.find_matches(research, organisation))
    assert [c["number"] for c in result["top5"]] == expected
