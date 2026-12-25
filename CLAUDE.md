# FundMatch

A researcher describes their work; FundMatch returns the 5 best-fitting open NIH funding calls.
Each result has a fit score, whether the organisation may apply, and a quote from the call as proof.
Nightly jobs download calls and extract eligibility rules; the agent searches and scores them (Google Cloud, Gemini).

## Folder layout

- `fundmatch/` - shared package
  - `config.py` - all settings (environment variables)
  - `models.py` - `FundingCall` and the eligibility rule
  - `search.py` - `CallSearch` interface, `BigQuerySearch`, `make_search()`
  - `llm.py` - `LLM` interface, Gemini and Claude, `make_llm()`
- `functions/download/` - nightly: Grants.gov to Cloud Storage
- `functions/extract/` - nightly: a model reads the eligibility rules of new calls
- `functions/agent/` - demo page and `POST /match` (LangGraph)
- `tests/` - pytest tests, no network
- `sql/nightly_refresh.sql` - nightly: load into BigQuery and embed new calls

## Coding rules

- Write small functions that do one thing.
- Put type hints on every new or changed function.
- Read settings only through `fundmatch/config.py`; never use `os.environ` elsewhere.
- Keep secrets out of the code and out of git.
- Every LLM call goes through `make_llm()`.
- Every search goes through `make_search()`.
- Run `ruff check .` and `pytest` before committing. Tests must not use the network.
- Deploy only when asked. Copy `fundmatch/` into the function folder first (see README).

## Anti-patterns to avoid

- Copy-pasted code: put shared code in `fundmatch/`.
- Hardcoded project IDs or keys: use a setting.
- LLM calls without structured output: use `fill_form()` with a Pydantic model, or `json_asker()` for JSON.
