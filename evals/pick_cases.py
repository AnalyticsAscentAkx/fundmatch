"""Pick the golden cases by fixed rules, before any score is known, and write golden.json.

  python -m evals.pick_cases projects.ndjson golden.json

Cases 1-5 come from NIH-funded projects whose funding call is still open. The order is a fixed shuffle
(a hash of the project number), so the same data always gives the same cases.
"""
import hashlib
import json
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

GERMANY = "Charite Berlin, Germany (non-US)"
USA = "University of Minnesota, USA"
MIN_ABSTRACT = 500  # characters; shorter ones say too little about the science
MIN_DAYS_OPEN = 180  # a closed call leaves the database, and then its case can never pass again

LIPOXYGENASE = ("I study the enzymology of human and bacterial lipoxygenases: their catalytic mechanism, "
                "substrate specificity, kinetics and structure.")
SCA1 = ("I study spinocerebellar ataxia type 1 (SCA1), an inherited neurodegenerative disease caused by a CAG repeat "
        "expansion in ATXN1. I use single-cell and single-nucleus RNA sequencing to find out how cerebellar cell "
        "types, such as Purkinje cells and glia, change as the disease progresses.")


def _shuffled(projects: list[dict]) -> list[dict]:
    return sorted(projects, key=lambda p: hashlib.sha256(str(p["appl_id"]).encode()).hexdigest())


def _is_parent(call: dict) -> bool:
    return bool(re.search(r"\bparent\b", call["title"], re.IGNORECASE))


def _is_parent_r01(call: dict) -> bool:
    return _is_parent(call) and "R01" in call["title"]


def _stays_open(call: dict, today: date) -> bool:
    closes = call["close_date"]
    if not closes:
        return False  # unknown, so do not count on it
    if isinstance(closes, str):
        closes = datetime.strptime(closes, "%m/%d/%Y" if "/" in closes else "%Y-%m-%d").date()
    return closes >= today + timedelta(days=MIN_DAYS_OPEN)


def choose(projects: list[dict], calls: dict[str, dict], today: date) -> dict[int, dict]:
    """Case number -> project, for cases 1-4. calls: number -> title, close_date and foreign_orgs_allowed."""
    calls = {number: call for number, call in calls.items() if _stays_open(call, today)}
    usable = [p for p in _shuffled(projects)
              if p["opportunity_number"] in calls and len(p["abstract_text"]) >= MIN_ABSTRACT]

    def first(rule, taken: str = "") -> dict:
        for project in usable:
            if project["opportunity_number"] != taken and rule(calls[project["opportunity_number"]]):
                return project
        raise SystemExit("No project fits one of the cases.")

    def open_topic(call: dict) -> bool:
        return not _is_parent(call) and call["foreign_orgs_allowed"] is True

    one = first(open_topic)
    return {1: one,
            2: first(open_topic, taken=one["opportunity_number"]),
            3: first(lambda c: _is_parent_r01(c) and c["foreign_orgs_allowed"] is not False),
            4: first(lambda c: not _is_parent(c) and c["foreign_orgs_allowed"] is False)}


def build_cases(projects: list[dict], calls: dict[str, dict], today: date) -> list[dict]:
    chosen = choose(projects, calls, today)

    def funded(number: int, project: int, name: str, organisation: str, **expected: object) -> dict:
        p = chosen[project]
        call = calls[p["opportunity_number"]]
        return {"id": number, "name": name, "organisation": organisation, "call": p["opportunity_number"], **expected,
                "call_title": call["title"], "call_closes": str(call["close_date"]), "call_quote": call.get("quote"), "project": p["appl_id"],
                "project_title": p["project_title"], "researcher": p["abstract_text"]}

    return [
        funded(1, 1, "funded abstract A, Germany", GERMANY, expect="top5", min_score=5),
        funded(2, 2, "funded abstract B, Germany", GERMANY, expect="top5", min_score=5),
        funded(3, 3, "broad parent R01, Germany", GERMANY, expect="top5"),
        funded(4, 4, "US-only call, Germany", GERMANY, expect="eligible", eligible="no"),
        funded(5, 4, "US-only call, USA", USA, expect="eligible", eligible="yes"),
        {"id": 6, "name": "lipoxygenase enzymology: no match", "organisation": GERMANY, "expect": "scores_below",
         "below": 5, "researcher": LIPOXYGENASE},
        {"id": 7, "name": "vague: I study the brain", "organisation": GERMANY, "expect": "scores_below",
         "below": 9, "vague": True, "researcher": "I study the brain"},
        {"id": 8, "name": "SCA1 single-cell", "organisation": GERMANY, "expect": "grade", "researcher": SCA1},
    ]


def _open_calls() -> dict[str, dict]:
    """The calls and rules the live agent uses, from BigQuery."""
    from google.cloud import bigquery

    from fundmatch.config import settings
    sql = f"""SELECT c.number, c.title, c.close_date, r.foreign_orgs_allowed, r.quote
              FROM `{settings.dataset}.calls` c
              LEFT JOIN `{settings.dataset}.rules` r ON CAST(r.id AS STRING) = CAST(c.id AS STRING)"""
    return {row["number"]: dict(row) for row in bigquery.Client(project=settings.project).query(sql).result()}


def main() -> None:
    source, target = map(Path, sys.argv[1:3])
    projects = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    calls = _open_calls()
    cases = build_cases(projects, calls, date.today())
    target.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(projects)} projects, {len(calls)} open calls")
    for case in cases:
        print(f"{case['id']}. {case['name']}: {case.get('call', '-')} {case.get('call_title', '')}")


if __name__ == "__main__":
    main()
