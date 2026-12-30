"""Pass or fail for one golden case, and precision@5. No network, no model."""


def precision_at_5(top: list[dict], relevant: set[str]) -> float:
    """Which part of the 5 places holds a call known to be right. One right call gives at most 0.2."""
    return sum(call["number"] in relevant for call in top[:5]) / 5


def _find(calls: list[dict], number: str) -> dict | None:
    return next((call for call in calls if call["number"] == number), None)


def _expect_top5(case: dict, checks: list[dict], top: list[dict]) -> tuple[bool, str]:
    number, minimum = case["call"], case.get("min_score", 0)
    checked = _find(checks, number)
    if checked is None:
        return False, f"{number} was not among the {len(checks)} calls the search found"
    place = next((i for i, call in enumerate(top, start=1) if call["number"] == number), None)
    where = f"place {place}" if place else "not in the top 5"
    score = checked["fit_score"]
    return place is not None and score >= minimum, f"{number}: {where}, score {score}, eligible {checked['eligible']}"


def _expect_eligible(case: dict, checks: list[dict], top: list[dict]) -> tuple[bool, str]:
    checked = _find(checks, case["call"])
    if checked is None:
        return False, f"{case['call']} was not among the {len(checks)} calls the search found"
    return checked["eligible"] == case["eligible"], (
        f"{case['call']}: eligible {checked['eligible']}, expected {case['eligible']}")


def _expect_scores_below(case: dict, checks: list[dict], top: list[dict]) -> tuple[bool, str]:
    if not checks:
        return True, "the search found no calls"
    best = max(checks, key=lambda call: call["fit_score"])
    return best["fit_score"] < case["below"], (
        f"highest score {best['fit_score']} ({best['number']}), must be below {case['below']}")


EXPECTATIONS = {"top5": _expect_top5, "eligible": _expect_eligible, "scores_below": _expect_scores_below}


def score_case(case: dict, checks: list[dict], top: list[dict], question: str | None = None) -> dict:
    """Result of one case. Asking a question is right only for a case with expect "question"."""
    if case["expect"] == "question":
        passed = question is not None and not checks
        why = f"asked: {question}" if question else "scored the calls without asking"
        return {"result": "pass" if passed else "fail", "why": why, "precision_at_5": None}
    if question is not None:
        return {"result": "fail", "why": f"asked instead of searching: {question}", "precision_at_5": None}
    passed, why = EXPECTATIONS[case["expect"]](case, checks, top)
    in_top5 = case["expect"] == "top5" or case.get("eligible") == "yes"
    return {"result": "pass" if passed else "fail", "why": why,
            "precision_at_5": precision_at_5(top, {case["call"]}) if in_top5 else None}
