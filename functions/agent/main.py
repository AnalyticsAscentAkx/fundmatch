"""FundMatch agent: researcher description -> top 5 NIH calls with fit and eligibility proof.

LangGraph flow:  profile -> retrieve -> (check x N, in parallel) -> rank
LangChain parts: ChatVertexAI (Gemini) with structured output, BigQuery hybrid search as the retriever.
"""
import json
import operator
import os
import re
from typing import Annotated, TypedDict

import functions_framework
from google.cloud import bigquery
from langchain_google_vertexai import ChatVertexAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

PROJECT = os.environ["PROJECT"]
DATASET = f"{PROJECT}.fundmatch"
TOP_K = int(os.environ.get("TOP_K", "15"))


def llm():
    return ChatVertexAI(model=os.environ["GEMINI_MODEL"], project=PROJECT,
                        location=os.environ.get("LLM_REGION", "global"), temperature=0)


# ---------- structured outputs (the forms Gemini must fill in) ----------
class Profile(BaseModel):
    summary: str = Field(description="2-3 sentences describing the research, in plain scientific English")
    keywords: list[str] = Field(description="5-10 specific technical terms, lowercase, e.g. 'metastasis'")


class Check(BaseModel):
    fit_score: int = Field(ge=0, le=10, description="How well the call's science matches the researcher, 0-10")
    fit_reason: str = Field(description="One sentence: why it fits or not")


# ---------- shared state (the notebook passed between nodes) ----------
class State(TypedDict, total=False):
    researcher: str          # free-text description or abstract(s)
    organisation: str        # e.g. "Charite Berlin, Germany"
    profile: dict
    candidates: list[dict]
    checks: Annotated[list[dict], operator.add]   # filled in parallel, merged by adding lists
    top: list[dict]


# ---------- nodes ----------
def profile(state: State) -> dict:
    p = llm().with_structured_output(Profile).invoke(
        "Summarise this researcher's scientific focus for matching to funding calls.\n\n" + state["researcher"])
    return {"profile": p.model_dump()}


SEARCH_SQL = f"""
WITH vec AS (
  SELECT base.id, distance
  FROM VECTOR_SEARCH(
    (SELECT * FROM `{DATASET}.call_vectors2` WHERE status = ''), 'embedding',
    (SELECT ml_generate_embedding_result AS embedding
     FROM ML.GENERATE_EMBEDDING(MODEL `{DATASET}.embedder2`, (SELECT @query AS content),
          STRUCT(TRUE AS flatten_json_output, 'RETRIEVAL_QUERY' AS task_type))),
    top_k => 50, distance_type => 'COSINE'))
SELECT c.id, c.number, c.title, c.close_date, c.synopsis, c.eligibility, c.applicant_types,
       r.foreign_orgs_allowed, r.quote, r.quotes_verified,
       ROUND(v.distance, 3) AS distance,
       REGEXP_CONTAINS(LOWER(CONCAT(c.title, ' ', IFNULL(c.synopsis, ''))), @keywords) AS keyword_hit
FROM vec v JOIN `{DATASET}.calls` c USING (id)
LEFT JOIN `{DATASET}.rules` r ON CAST(r.id AS STRING) = CAST(c.id AS STRING)
ORDER BY keyword_hit DESC, distance
LIMIT @top_k
"""


def retrieve(state: State) -> dict:
    """Hybrid search: meaning (embeddings) + exact keywords, then keep the TOP_K best."""
    p = state["profile"]
    keywords = "|".join(re.escape(k.lower()) for k in p["keywords"]) or "a^"
    job = bigquery.Client(project=PROJECT).query(SEARCH_SQL, job_config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("query", "STRING", p["summary"]),
        bigquery.ScalarQueryParameter("keywords", "STRING", keywords),
        bigquery.ScalarQueryParameter("top_k", "INT64", TOP_K)]))
    return {"candidates": [dict(r) for r in job.result()]}


def fan_out(state: State):
    """One 'check' task per candidate; LangGraph runs them in parallel."""
    return [Send("check", {"call": c, "profile": state["profile"], "organisation": state["organisation"]})
            for c in state["candidates"]]


def is_us(organisation: str) -> bool:
    o = organisation.lower()
    return "non-us" not in o and bool(re.search(r"\b(usa|u\.s\.|united states)\b", o))


def eligibility(c: dict, organisation: str) -> str:
    """Eligibility from the nightly pre-computed rules (step 6), no model call needed."""
    if is_us(organisation):
        return "yes"
    allowed = c.get("foreign_orgs_allowed")
    return "unclear" if allowed is None else ("yes" if allowed else "no")


def check(task: dict) -> dict:
    """Gemini judges scientific fit only; eligibility and its proof quote come from the rules table."""
    c, p = task["call"], task["profile"]
    r = llm().with_structured_output(Check).invoke(
        f"Researcher: {p['summary']}\n\nFunding call:\nTitle: {c['title']}\nSynopsis: {c['synopsis']}\n\n"
        "Judge how well the call's science fits this researcher.")
    out = r.model_dump() | {k: c[k] for k in ("id", "number", "title", "distance")}
    out["close_date"] = str(c["close_date"] or "")
    out["eligible"] = eligibility(c, task["organisation"])
    out["eligibility_quote"] = c.get("quote") or ""
    out["quote_verified"] = bool(c.get("quotes_verified"))
    return {"checks": [out]}


def rank(state: State) -> dict:
    min_fit = int(os.environ.get("MIN_FIT", "5"))  # hide weak matches instead of padding the top 5
    ok = [c for c in state["checks"] if c["eligible"] != "no"]
    ok.sort(key=lambda c: (c["fit_score"], c["eligible"] == "yes", -c["distance"]), reverse=True)
    keep = [c for c in ok if c["fit_score"] >= min_fit]
    if not keep:  # nothing strong: show the 3 closest, marked as weak, instead of an empty page
        keep = [dict(c, weak=True) for c in ok[:3]]
    return {"top": keep[:5]}


# ---------- the graph ----------
graph = StateGraph(State)
graph.add_node("profile", profile)
graph.add_node("retrieve", retrieve)
graph.add_node("check", check)
graph.add_node("rank", rank)
graph.add_edge(START, "profile")
graph.add_edge("profile", "retrieve")
graph.add_conditional_edges("retrieve", fan_out, ["check"])
graph.add_edge("check", "rank")
graph.add_edge("rank", END)
app = graph.compile()


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>FundMatch</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:760px;margin:40px auto;padding:0 16px;color:#1f2328}
h1{font-size:26px;margin:0 0 4px}.sub{color:#59636e;margin:0 0 24px}
label{display:block;font-weight:600;margin:16px 0 6px}
textarea,input{width:100%;box-sizing:border-box;padding:10px;border:1px solid #d0d7de;border-radius:8px;font:inherit}
textarea{min-height:120px}button{margin-top:18px;padding:10px 20px;border:0;border-radius:8px;background:#1f6feb;color:#fff;
font:inherit;font-weight:600;cursor:pointer}button:disabled{background:#8c959f}
.card{border:1px solid #d0d7de;border-radius:10px;padding:14px 16px;margin:12px 0}
.top{display:flex;justify-content:space-between;gap:12px;align-items:baseline}.score{font-weight:700;white-space:nowrap}
.meta{color:#59636e;font-size:14px;margin:4px 0}.quote{border-left:3px solid #2da44e;padding:4px 10px;margin:8px 0;
color:#1f2328;font-size:14px}.bad{border-color:#cf222e}.err{color:#cf222e}.profile{background:#f6f8fa;border-radius:10px;
padding:12px 16px;font-size:14px}
</style></head><body>
<h1>FundMatch</h1><p class="sub">Describe your research. Get open NIH funding calls that fit, and proof that you may apply.</p>
<label for="r">Your research (2&ndash;5 sentences or an abstract)</label>
<textarea id="r" placeholder="e.g. Our lab studies how solid tumours spread: metastasis and the tumour microenvironment."></textarea>
<label for="o">Organisation and country</label><input id="o" value="Charite Berlin, Germany (non-US)">
<label for="c">Demo code</label><input id="c" type="password" autocomplete="off">
<button id="go">Find matching calls</button><p id="msg" class="meta"></p><div id="out"></div>
<script>
const $ = id => document.getElementById(id);
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text; return e; }
$("go").onclick = async () => {
  const researcher = $("r").value.trim();
  if (researcher.length < 30) { $("msg").textContent = "Please write at least one full sentence."; return; }
  $("go").disabled = true; $("out").replaceChildren(); const t0 = Date.now();
  $("msg").textContent = "Searching 600+ NIH calls and checking eligibility... about 30-60 seconds.";
  try {
    const r = await fetch(location.pathname, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({researcher, organisation: $("o").value, code: $("c").value})});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.status);
    $("msg").textContent = `Checked ${d.checked} calls in ${Math.round((Date.now() - t0) / 1000)} s. ` +
      `${d.dropped_not_eligible.length} dropped as not eligible.`;
    const p = el("div", "profile"); p.append(el("b", "", "How we read your research: "), d.profile.summary);
    $("out").append(p);
    $("out").append(el("p", "meta", "Fit score key: 8–10 Recommended · 5–7 Worth a look · 0–4 Below the mark"));
    if (!d.top5.length) $("out").append(el("p", "", "No eligible match right now. New calls arrive every night."));
    else if (d.top5[0].weak) $("out").append(el("p", "", "No strong match right now. Closest calls below; new calls arrive every night."));
    d.top5.forEach((m, i) => {
      const c = el("div", "card"), top = el("div", "top"), a = el("a", "", `${i + 1}. ${m.title}`);
      a.href = "https://www.grants.gov/search-results-detail/" + m.id; a.target = "_blank";
      top.append(a, el("span", "score", `fit ${m.fit_score}/10 · ${m.fit_score >= 8 ? "Recommended" : m.fit_score >= 5 ? "Worth a look" : "Below the mark"}`));
      c.append(top, el("div", "meta", `${m.number} · eligible: ${m.eligible}` +
        (m.close_date ? ` · deadline ${m.close_date}` : "")), el("div", "", m.fit_reason));
      if (m.eligibility_quote) {
        const q = el("div", "quote" + (m.quote_verified ? "" : " bad"), "“" + m.eligibility_quote + "”");
        c.append(q, el("div", "meta", m.quote_verified ? "Quote verified in the call text" : "Quote not found in the call text"));
      } else c.append(el("div", "meta", "No eligibility sentence in the call summary – check the full call."));
      $("out").append(c);
    });
  } catch (e) { $("msg").replaceChildren(el("span", "err", "Something went wrong: " + e.message)); }
  $("go").disabled = false;
};
</script></body></html>"""


@functions_framework.http
def match(request):
    if request.method == "GET":
        return PAGE, 200, {"Content-Type": "text/html; charset=utf-8"}
    body = request.get_json(silent=True) or {}
    code = os.environ.get("DEMO_CODE")
    if code and body.get("code") != code:
        return {"error": "wrong demo code"}, 403
    if not body.get("researcher"):
        return {"error": "send JSON with 'researcher' (description) and optional 'organisation'"}, 400
    result = app.invoke({"researcher": body["researcher"][:5000],
                         "organisation": body.get("organisation", "Charite Berlin, Germany (non-US)")})
    dropped = [c["number"] for c in result["checks"] if c["eligible"] == "no"]
    answer = {"profile": result["profile"], "top5": result["top"],
              "checked": len(result["checks"]), "dropped_not_eligible": dropped}
    print("RESULT " + json.dumps(answer, default=str))  # visible in Logs, so it can be tested from the GUI
    return answer
