# FundMatch

A researcher describes their work; FundMatch returns the 5 best-fitting open NIH funding calls.
Each result has a fit score, whether the organisation may apply, and a quote from the call as proof.
Nightly jobs download calls and extract eligibility rules; the agent searches and scores them (Google Cloud, Gemini).

## Folder layout

- `fundmatch/` - shared package
  - `config.py` - all settings (environment variables)
  - `models.py` - `FundingCall` and the eligibility rule
  - `agent.py` - the LangGraph agent (async): `find_matches()`, `stream_matches()`; asks one question if the text is too vague
  - `api.py`, `page.html` - FastAPI app that streams progress, and its page (packed by `Dockerfile`)
  - `search.py` - `CallSearch` interface, `BigQuerySearch`, `make_search()`
  - `llm.py` - `LLM` interface, Gemini and Claude, `make_llm()`
  - `fakes.py` - fake search and model (`SEARCH=fake`, `LLM_BACKEND=fake`)
  - `logs.py` - one JSON log line per step
- `functions/download/` - nightly: Grants.gov to Cloud Storage
- `functions/extract/` - nightly: a model reads the eligibility rules of new calls
- `functions/agent/` - the first version of the demo, as a function; replaced by `api.py` once the pipeline deploys
- `scripts/` - deploy, health check and one-time Google Cloud setup, used by `.github/workflows/tests.yml`
- `evals/` - 7 golden cases for answer quality, with the real model (costs money; run only when asked)
- `tests/` - pytest tests, no network
- `sql/nightly_refresh.sql` - nightly: load into BigQuery and embed new calls

## Coding rules

- Write small functions that do one thing.
- Put type hints on every new or changed function.
- Read settings only through `fundmatch/config.py`; never use `os.environ` elsewhere.
- Keep secrets out of the code and out of git.
- Every LLM call goes through `make_llm()`.
- Every search goes through `make_search()`.
- Agent steps are async: await model calls, and run blocking code with `asyncio.to_thread`.
- Wrap each agent step in `log_step()`; never log the researcher's text.
- Run `ruff check .` and `pytest` before committing. Tests must not use the network.
- A merge into `main` deploys to staging, then to production after approval.
- Deploy the nightly functions only when asked. Copy `fundmatch/` into the function folder first (see README).

## Anti-patterns to avoid

- Copy-pasted code: put shared code in `fundmatch/`.
- Hardcoded project IDs or keys: use a setting.
- LLM calls without structured output: use `fill_form()` with a Pydantic model, or `json_asker()` for JSON.
