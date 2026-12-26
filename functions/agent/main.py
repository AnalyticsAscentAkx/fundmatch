"""Cloud function for the live demo: the page (GET) and one answer at the end (POST).

The agent itself is in fundmatch/agent.py. The streaming version is in fundmatch/api.py.
"""
import asyncio
import json

import functions_framework

from fundmatch.agent import DEFAULT_ORGANISATION, find_matches
from fundmatch.config import settings
from fundmatch.logs import new_request_id, setup_logging
from fundmatch.search import make_search

setup_logging()
make_search()  # a wrong or missing setting should stop the start-up, not the first search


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
    code = settings.demo_code
    if code and body.get("code") != code:
        return {"error": "wrong demo code"}, 403
    if not body.get("researcher"):
        return {"error": "send JSON with 'researcher' (description) and optional 'organisation'"}, 400
    new_request_id()
    answer = asyncio.run(find_matches(body["researcher"], body.get("organisation", DEFAULT_ORGANISATION)))
    print("RESULT " + json.dumps(answer, default=str))  # visible in Logs, so it can be tested from the GUI
    return answer
