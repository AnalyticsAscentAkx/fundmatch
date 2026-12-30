"""Run the golden cases through the real agent and write a results file.

  python -m evals.run [--cases FILE] [--out FOLDER] [--compare evals/results/OLDER.json]

Uses the same settings as the app (PROJECT, GEMINI_MODEL, ...); evals/cloud_shell.sh fills them in.
Every run asks the model again: about 16 model requests per case.
"""
import argparse
import asyncio
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from evals.scoring import score_case
from fundmatch.agent import stream_matches
from fundmatch.config import settings

HERE = Path(__file__).parent
TOP_FIELDS = ("number", "title", "fit_score", "eligible", "fit_reason", "distance")


def _pick(call: dict, fields: tuple[str, ...]) -> dict:
    return {field: call[field] for field in fields}


async def run_case(case: dict) -> dict:
    checks, top, profile, question, started = [], [], {}, None, time.monotonic()
    try:
        async for event, data in stream_matches(case["researcher"], case["organisation"]):
            if event == "profile":
                profile = data
            elif event == "progress":
                checks.append(data["call"])
            elif event == "top5":
                top = data["calls"]
            elif event == "question":
                question = data["question"]
        outcome = score_case(case, checks, top, question)
    except Exception as error:  # noqa: BLE001 - a crash is a result too, and must not stop the other cases
        outcome = {"result": "crash", "why": f"{type(error).__name__}: {error}"[:300], "precision_at_5": None}
    scores = sorted(checks, key=lambda call: -call["fit_score"])
    return {"id": case["id"], "name": case["name"], **outcome, "seconds": round(time.monotonic() - started, 1),
            "profile": profile, "question": question, "top5": [_pick(call, TOP_FIELDS) for call in top],
            "checked": [_pick(call, ("number", "fit_score", "eligible")) for call in scores]}


async def run_all(cases: list[dict]) -> list[dict]:
    results = []
    for case in cases:  # one after the other, so the model is not flooded
        r = await run_case(case)
        results.append(r)
        print(f"{r['id']}. {r['result'].upper():8} P@5={r['precision_at_5']}  {r['name']} | {r['why']}", flush=True)
    return results


def compare(new: list[dict], old_file: Path) -> list[str]:
    """One line for every case whose result or precision changed."""
    old = {r["id"]: r for r in json.loads(old_file.read_text(encoding="utf-8"))["cases"]}
    keys = ("result", "precision_at_5")
    return [f"case {r['id']}: {_pick(old[r['id']], keys)} -> {_pick(r, keys)}"
            for r in new if r["id"] in old and _pick(r, keys) != _pick(old[r["id"]], keys)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=HERE / "golden.json")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results = asyncio.run(run_all(cases))
    day = datetime.now(UTC).strftime("%Y-%m-%d_%H%M")
    report = {"date": day, "commit": os.environ.get("APP_VERSION"), "backend": settings.llm_backend,
              "model": os.environ.get("GEMINI_MODEL"), "search": settings.search_backend,
              "top_k": settings.top_k, "min_fit": settings.min_fit, "cases": results}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{day}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {path}")
    if args.compare:
        print(f"Compared with {args.compare.name}:", *(compare(results, args.compare) or ["no differences"]), sep="\n  ")


if __name__ == "__main__":
    main()
