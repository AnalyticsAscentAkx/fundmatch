"""The rank step: which checked calls are shown, and in what order."""
from types import ModuleType


def checked(number: str, fit: int, eligible: str = "yes", distance: float = 0.1) -> dict:
    return {"number": number, "fit_score": fit, "eligible": eligible, "distance": distance}


def ranked(agent: ModuleType, *checks: dict) -> list[str]:
    return [c["number"] for c in agent.rank({"checks": list(checks)})["top"]]


def test_drops_ineligible_calls_but_keeps_unclear_ones(agent: ModuleType):
    assert ranked(agent, checked("NO", 10, "no"), checked("YES", 9), checked("UNCLEAR", 8, "unclear")) == [
        "YES", "UNCLEAR"]


def test_sorts_by_fit_best_first(agent: ModuleType):
    assert ranked(agent, checked("LOW", 6), checked("HIGH", 10), checked("MIDDLE", 8)) == ["HIGH", "MIDDLE", "LOW"]


def test_equal_fit_prefers_eligible_then_closest(agent: ModuleType):
    assert ranked(agent, checked("UNCLEAR", 8, "unclear", 0.1), checked("FAR", 8, "yes", 0.3),
                  checked("NEAR", 8, "yes", 0.2)) == ["NEAR", "FAR", "UNCLEAR"]


def test_returns_at_most_five(agent: ModuleType):
    seven = [checked(f"C{fit}", fit) for fit in (5, 6, 7, 8, 9, 10)] + [checked("EXTRA", 5, distance=0.9)]
    assert ranked(agent, *seven) == ["C10", "C9", "C8", "C7", "C6"]


def test_shows_three_closest_as_weak_when_nothing_fits_well(agent: ModuleType):
    top = agent.rank({"checks": [checked(f"C{fit}", fit) for fit in (1, 2, 3, 4)]})["top"]
    assert [c["number"] for c in top] == ["C4", "C3", "C2"]
    assert all(c["weak"] for c in top)
