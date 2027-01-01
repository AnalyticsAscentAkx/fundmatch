"""Run the 3 follow-up cases (evals/followups.json) after one real search, and write a results file.

  python -m evals.run_followups                      dry run: prints the plan and the cost estimate, no requests
  MIN_FIT=0 python -m evals.run_followups --allow-spend 0.10   real run, stops before passing the ceiling

MIN_FIT=0 keeps 5 calls in the top 5, also weak ones, so "call 2" and "call 3" exist (as evals/cloud_shell.sh does).

The ceiling is in US dollars for the month, checked before every model request against a ledger in
~/.cache/fundmatch/spend.json. The cost of a request is an estimate (USD_PER_REQUEST), not a bill.
Uses the same settings as the app (PROJECT, GEMINI_MODEL, ...); evals/cloud_shell.sh shows how to fill them in.
"""
import argparse
import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from evals.scoring import score_followup
from fundmatch import agent, followup, llm
from fundmatch.config import settings

HERE = Path(__file__).parent
LEDGER = Path.home() / ".cache" / "fundmatch" / "spend.json"
# Assumed upper bound per request: about 2,000 input and 300 output tokens at Gemini Flash list prices.
# Check it against the price of the model in GEMINI_MODEL before trusting the estimate.
USD_PER_REQUEST = 0.002


class SpendLimit(RuntimeError):
    pass


class Ledger:
    """Model spend per month, kept on disk so the ceiling holds across runs."""

    def __init__(self, path: Path, ceiling: float) -> None:
        self.path, self.ceiling = path, ceiling
        self.month = datetime.now(UTC).strftime("%Y-%m")

    def _read(self) -> dict[str, float]:
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def spent(self) -> float:
        return self._read().get(self.month, 0.0)

    def charge(self, usd: float) -> None:
        """Book one request, or raise SpendLimit if it would pass the ceiling."""
        if self.spent() + usd > self.ceiling:
            raise SpendLimit(f"next request would pass the ceiling: {self.spent():.3f} + {usd} > {self.ceiling} USD")
        books = self._read() | {self.month: round(self.spent() + usd, 6)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(books, indent=2) + "\n", encoding="utf-8")


class GuardedLLM:
    """The real model, but every request is booked in the ledger first."""

    def __init__(self, ledger: Ledger) -> None:
        self._ledger, self._inner = ledger, llm.make_llm()

    async def fill_form(self, form: type[llm.Form], prompt: str) -> llm.Form:
        self._ledger.charge(USD_PER_REQUEST)
        return await self._inner.fill_form(form, prompt)


def guarded(ledger: Ledger) -> Callable[[], GuardedLLM]:
    """A stand-in for make_llm() that books every request."""
    return lambda: GuardedLLM(ledger)


def plan(cases: list[dict]) -> int:
    """Model requests of a run: profile + one check per candidate, then the follow-ups that use the model."""
    return 1 + settings.top_k + sum(case["model_calls"] for case in cases)


async def run_followups(researcher: str, organisation: str, cases: list[dict]) -> list[dict]:
    thread_id = ""
    async for event, data in agent.stream_matches(researcher, organisation):
        if event == "done":
            thread_id = data["thread_id"]
    results = []
    for case in cases:  # one after the other: each question sees the ones before it, as on the page
        route, answer = None, {"text": "", "model_calls": 0}
        async for event, data in followup.answer_followup(thread_id, case["question"]):
            route, answer = (data["route"], answer) if event == "route" else (route, data)
        results.append({"id": case["id"], "name": case["name"], "question": case["question"],
                        **score_followup(case, route, answer["model_calls"], answer["text"]),
                        "route": route, "model_calls": answer["model_calls"], "answer": answer["text"]})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=HERE / "followups.json")
    parser.add_argument("--golden", type=int, default=1, help="id of the golden case whose researcher is used")
    parser.add_argument("--allow-spend", type=float, help="monthly ceiling in USD; without it, a dry run")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    golden = next(c for c in json.loads((HERE / "golden.json").read_text(encoding="utf-8")) if c["id"] == args.golden)
    requests = plan(cases)
    print(f"Plan: 1 search for golden case {golden['id']} ({golden['name']}), then {len(cases)} follow-ups.")
    print(f"About {requests} model requests, estimated {requests * USD_PER_REQUEST:.3f} USD "
          f"at an assumed {USD_PER_REQUEST} USD per request.")
    if settings.min_fit != 0:
        print(f"MIN_FIT is {settings.min_fit}: the top 5 may hold fewer than 3 calls. Run again with MIN_FIT=0.")
        return
    if args.allow_spend is None:
        print("Dry run: nothing was sent. Add --allow-spend USD to run.")
        return
    ledger = Ledger(LEDGER, args.allow_spend)
    agent.make_llm = followup.make_llm = guarded(ledger)
    results = asyncio.run(run_followups(golden["researcher"], golden["organisation"], cases))
    for r in results:
        print(f"{r['id']}. {r['result'].upper():5} {r['name']} | {r['why']}")
    day = datetime.now(UTC).strftime("%Y-%m-%d_%H%M")
    report = {"date": day, "backend": settings.llm_backend, "search": settings.search_backend,
              "golden_case": golden["id"], "spent_this_month_usd": ledger.spent(), "cases": results}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"followups_{day}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
