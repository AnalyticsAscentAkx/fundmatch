# FundMatch

A researcher describes their work. FundMatch returns the 5 best-fitting open NIH funding calls, each with a fit score (0–10), whether the researcher's organisation may apply, and a sentence from the call as proof.

Live demo: https://fundmatch-agent-484132802693.europe-west4.run.app (access code on request)

## Architecture

```
                 NIGHTLY (Cloud Scheduler)                                  PER SEARCH
02:00  functions/download   Grants.gov API -> all open NIH calls (~620) -> Cloud Storage
03:00  functions/extract    Gemini reads each NEW call -> eligibility rules + verified quote -> Cloud Storage
04:00  sql/nightly_refresh  load calls + rules into BigQuery, embed new calls (gemini-embedding-001)

       functions/agent      demo page + POST /match  (LangGraph agent)
                            profile -> (too vague? ask once) -> retrieve -> check x15 (parallel) -> rank -> top 5
```

All on Google Cloud: Cloud Run functions, Cloud Scheduler, Cloud Storage, BigQuery, Vertex AI (Gemini).

## How the agent works (fundmatch/agent.py)

| Node | What it does | Tech |
| --- | --- | --- |
| profile | Turns the researcher's free text into a clean research summary, using only what they wrote | LangChain `ChatVertexAI`, structured output (Pydantic) |
| ask (only if the text is too vague) | Pauses and asks one question; the answer goes back through profile. Still too vague: continues, results marked as weak | LangGraph `interrupt()` + `Command(resume)`, in-memory checkpointer, one `thread_id` per search |
| retrieve | Hybrid search: vector similarity (`VECTOR_SEARCH`, cosine) + keyword boost, top 15 | BigQuery ML embeddings — the RAG retrieval step |
| check (x15, in parallel) | Gemini scores scientific fit only; eligibility is a lookup in the precomputed `rules` table | LangGraph `Send` fan-out |
| rank | Drops ineligible calls, sorts by fit, returns top 5 | Plain Python |

Design choices:
- **RAG**: Gemini only judges calls the search actually found, so it cannot invent funding calls.
- **Eligibility precomputed nightly**, not per search: consistent answers, ~2x faster searches, lower cost.
- **Proof quotes are verified** by checking they appear verbatim in the call text.
- **LLM gateway** (`make_llm` in `fundmatch/llm.py`, used by agent and extract): one switch between Gemini and Claude on Vertex.
- **Swappable search** (`make_search` in `fundmatch/search.py`): the agent does not know it is talking to BigQuery.
- **Incremental pipeline**: only new calls are read by the LLM and embedded each night.

## Evaluation

Ground truth: 398 real NIH-funded projects (NIH RePORTER) linked to 157 of the open calls. For each project, its abstract is the query; a hit means the call that actually funded it is retrieved.

| Retrieval | Hit@10, topic-specific calls | Hit@10, generic calls | Overall |
| --- | --- | --- | --- |
| text-embedding-005 | 65.8% | 31.6% | 55.8% |
| gemini-embedding-001 (live) | **74.4%** | 38.5% | 63.8% |

Random baseline: 1.6%. Generic calls (e.g. parent R01/R03 announcements) have no specific topic and are the known weak spot.

### Golden cases

`evals/` runs 7 fixed cases through the real agent: pass or fail per case, plus precision@5. In Cloud Shell:

```
evals/cloud_shell.sh run
```

It compares itself with the newest file in `evals/results/`. Keep each new results file there. The model is not perfectly steady: scores can move by a point between runs.
For cases 1, 2, 3 and 5 only one right call is known, so their precision@5 is at most 0.2. Case 7 ("I study the brain") passes if FundMatch asks a question instead of scoring.

## Cost

A few cents per search (Gemini on Vertex AI). The full build stayed under €10.

## Known limits / next steps

- NIH only; add EU (Horizon Europe, ERC) calls.
- Generic calls: enrich with descriptions of past funded projects.
- 66% of eligibility quotes verified; tighten the extraction prompt.
- Follow-ups are kept in server memory only (see Follow-up questions); a page reload loses them.
- Follow-ups, still to do:
  - The page's copy of the calls and messages is trusted without checking its fields or their size.
  - The `route` event can say "explain" when a call past the end turns the answer into a plain one.
  - "calls 2 and 3" and "call 10" are not read as call numbers.
  - The number check in explain answers reads digits only; numbers written as words ("ten projects") are not checked.
  - The quote may come from the fit reason, which the model wrote in the check step, not from the call itself.
  - The explain prompt has no date for today, so "how many days left" is left to the model.
  - Saved searches hold `FundingCall` objects; LangGraph warns it will stop reading unregistered types from a checkpoint, which would drop the synopsis from explain answers.
  - Two follow-ups on the same search at the same moment can overwrite each other's messages.
  - A statement such as "our research is on stroke, not kidneys" goes to explain (one model request), and the answer does not say how to search again.
  - If the new search of a follow-up is still too vague, answering its question clears the chat on the page, and those messages are not saved.

## Live progress (streaming API)

`fundmatch/api.py` runs the same agent but shows each step as it happens. The deploy pipeline puts it on Cloud Run (see Deploying).

Try it on your own machine, with invented calls and no Google Cloud:

```
pip install -r requirements-api.txt
SEARCH=fake LLM_BACKEND=fake MIN_FIT=0 uvicorn fundmatch.api:app --port 8000
```

Then open http://localhost:8000. `POST /v1/match` takes `researcher`, optional `organisation` and `code` (plus `thread_id` and `answer` to answer a question), and streams server-sent events:

| Event | Data |
| --- | --- |
| `profile` | `specific`, `summary`, `keywords`, `question` |
| `question` (after `profile`, ends the stream, when the text is too vague) | `question`, `thread_id` |
| `found` | `count` |
| `progress` (once per call) | `scored`, `total`, `call` (with its fit score) |
| `top5` (after each score; the last one has `final: true`) | `calls`, `final` |
| `done` | `checked`, `dropped_not_eligible`, `thread_id` (for follow-up questions) |
| `error` (instead of the rest) | `message` |

To answer a question, send the same request again with its `thread_id` and an `answer`. Paused searches are kept in the server's memory. If the answer reaches a server that does not know the search, it starts again with the text and the answer together, at no extra cost.

### Follow-up questions (fundmatch/followup.py)

Under the top 5, the page has a box for follow-up questions. `POST /v1/followup` takes `thread_id` (from `done`), `question` and `code`, and streams `route`, then `answer` (`text`, `route`, `calls`, `model_calls`, `thread_id`, `messages`). Plain rules pick the route, without a model. When they are unsure they take the cheap path: explain, or ask the researcher to say more (no model request). Only a question that clearly adds research details ("We also study zebrafish", "Search for calls on kidney transplants") starts a new search; "search again" on its own asks what to add.

| Route | Example | How it is answered |
| --- | --- | --- |
| filter | "Is call 1 open?", "Only calls we may apply for", "Sort by fit" | Plain Python on the saved top 5, no model request |
| explain | "Why is call 2 relevant?", "What is the budget of call 3?" | One model request with only the calls asked about, the last 6 messages and a short memory of older ones. The answer is shown only if it quotes at least 5 words word for word from the call's saved title, synopsis, eligibility quote or fit reason, and every number in it is in the saved details. Otherwise it says "Not in the data" |
| search | "I also work on mouse models" | A new search with the old text plus the new details; the messages move to the new `thread_id` |

Finished searches and their messages are kept in the same in-memory checkpointer as paused ones, under their `thread_id` (the 300 most recently used, each as one checkpoint with its last 40 messages). A restart, scaling to zero or another copy of the server loses them, so the page also sends its own copy (`researcher`, `organisation`, `calls`, `messages`). If the server does not know the search, it answers from that copy and saves it again. Messages are numbered, so when both copies exist the newer list wins. A search route whose new text is still too vague asks its question as usual; that new search does not carry the old messages.

Eval of the 3 follow-up cases: `MIN_FIT=0 python -m evals.run_followups` prints the plan and cost estimate; `--allow-spend USD` runs it against a monthly ceiling. Without `MIN_FIT=0` it refuses to spend, because the top 5 may then hold fewer than 3 calls.

A `: heartbeat` comment every 3 seconds keeps the connection open. Each step writes one JSON log line with `request_id`, `step`, `status` and `duration_ms`.

`GET /health` answers with the status and `APP_VERSION`.

## Docker

The `Dockerfile` packs the streaming API into an image. To try it in fake mode:

```
docker build --build-arg APP_VERSION=local -t fundmatch .
docker run --rm -p 8080:8080 -e SEARCH=fake -e LLM_BACKEND=fake -e MIN_FIT=0 fundmatch
```

Then open http://localhost:8080. GitHub also builds the image after the tests pass.

## Deploying

Every merge into `main` runs `.github/workflows/tests.yml`:

```
tests -> build and check the image -> store it -> staging + /health -> wait for approval -> production + /health
```

- The same image goes to staging (`fundmatch-staging`) and production (`fundmatch-agent`). Only the image changes; each service keeps its own settings.
- `/health` shows the commit that is running. An old run cannot be approved once staging has a newer version.
- GitHub logs in without a key (Workload Identity Federation), only from the `main` branch of this repo.
- To go back: Cloud Run > `fundmatch-agent` > Revisions > Manage traffic > 100% to the older revision. Send traffic back to "latest" before the next deploy, or the new version gets no visitors.

One-time setup, in Google Cloud Shell: `bash scripts/setup_deploy.sh`. Then, on GitHub, add the variables `GCP_PROJECT` and `GCP_WIF_PROVIDER` it prints, and an environment `production` with a required reviewer.

The nightly functions are not part of this and are still deployed by hand.

## Shared package

The functions share the `fundmatch/` package. Install it for local work with `pip install -e .`.

Cloud Run only uploads the function's own folder, so copy the package in before deploying, or the function will not start:

```
rm -rf functions/agent/fundmatch && cp -r fundmatch functions/agent/   # same for extract and download
```

## Tests

```
pip install -r requirements-dev.txt
pytest
```

The tests use a fake search and a fake model, so they need no Google Cloud account and cost nothing.

GitHub runs ruff and the tests on every pull request (`.github/workflows/tests.yml`).

## Nightly SQL

`sql/nightly_refresh.sql` is a template. This prints it with your own project and bucket filled in, ready to paste into the BigQuery scheduled query:

```
PROJECT=your-project BUCKET=your-bucket
sed -e "s/\${PROJECT}/$PROJECT/g" -e "s/\${BUCKET}/$BUCKET/g" sql/nightly_refresh.sql
```

## Configuration (environment variables)

All of them are read in `fundmatch/config.py`.

| Function | Variables |
| --- | --- |
| download | `BUCKET`, `MAX_DETAILS` |
| extract | `BUCKET`, `PROJECT`, `GEMINI_MODEL`, `LLM_REGION`, `MAX_CALLS`, optional `LLM_BACKEND=claude` + `CLAUDE_MODEL` |
| streaming API | same as agent, plus `APP_VERSION` (shown by `/health`) |
| agent | `PROJECT`, `GEMINI_MODEL`, `LLM_REGION`, optional `LLM_BACKEND` (`gemini`, `claude` + `CLAUDE_MODEL`, or `fake`), `SEARCH` (`bigquery` or `fake`), `DEMO_CODE`, `TOP_K` (15), `MIN_FIT` (0 = always show top 5) |

Built with AI-assisted development (Claude).
