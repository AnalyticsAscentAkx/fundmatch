import html
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import functions_framework
import requests
from google.cloud import storage

from fundmatch.config import settings

API = "https://api.grants.gov/v1/api"
WORKERS = 8  # parallel downloads: ~8x faster, keeps a full run under the 5-minute default timeout
HEADERS = {"User-Agent": "Mozilla/5.0 (FundMatch research prototype)"}
FOLDERS = {"PA": "pa-files", "PAR": "pa-files", "PAS": "pa-files", "RFA": "rfa-files", "NOT": "notice-files"}


def search_nih():
    hits, start = [], 0
    while True:
        r = requests.post(f"{API}/search2", json={"agencies": "HHS-NIH11", "oppStatuses": "forecasted|posted",
                                                  "rows": 100, "startRecordNum": start}, timeout=60)
        r.raise_for_status()
        page = r.json()["data"]
        batch = page.get("oppHits", [])
        hits += batch
        start += 100
        print(f"search: {len(hits)} of {page.get('hitCount')}")
        if not batch or start >= page.get("hitCount", 0):
            return hits


def details(opp_id):
    r = requests.post(f"{API}/fetchOpportunity", json={"opportunityId": int(opp_id)}, timeout=60)
    r.raise_for_status()
    return r.json().get("data", {})


def clean(text):
    """Strip HTML tags and entities such as &rsquo; so the embedding sees plain words."""
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text or "", flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def nih_url(number):
    """NIH guide address built from the call number, e.g. PAR-25-336 -> .../pa-files/PAR-25-336.html."""
    folder = FOLDERS.get((number or "").split("-")[0])
    return f"https://grants.nih.gov/grants/guide/{folder}/{number}.html" if folder else ""


def full_text(url):
    """The full NIH announcement: keep Section I (the research objectives), cut menus and admin parts."""
    if not url:
        return ""
    try:
        r = requests.get(url, timeout=60, headers=HEADERS)
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"no full text {url}: {e}")
        return ""
    text = clean(r.text)
    # Older NIH notices use "Section I ... Section II"; the newer simplified format uses "Program Description".
    for first, last in (("Section I.", "Section II."), ("Program Description", "Eligibility")):
        start = text.find(first)
        end = text.find(last, start + 1)
        if start != -1 and end != -1:
            return text[start:end][:20000]
    return text[:20000]


def fetch(hit):
    d = details(hit["id"])
    syn = d.get("synopsis") or d.get("forecast") or {}
    url = nih_url(hit.get("number")) or syn.get("fundingDescLinkUrl")
    return {"list": hit, "detail": d, "full_text": full_text(url)}


def flatten(c):
    h, d = c["list"], c["detail"]
    # Posted calls keep their text in "synopsis"; forecasted calls keep it in "forecast".
    syn = d.get("synopsis") or d.get("forecast") or {}
    types = [t.get("description", "") for t in syn.get("applicantTypes") or []]
    return {"id": str(h.get("id")), "number": h.get("number"), "title": clean(h.get("title")),
            "status": h.get("oppStatus"), "open_date": h.get("openDate"), "close_date": h.get("closeDate"),
            "synopsis": clean(syn.get("synopsisDesc") or syn.get("forecastDesc")),
            "eligibility": clean(syn.get("applicantEligibilityDesc")),
            "applicant_types": "; ".join(types),
            "full_text": c.get("full_text", "")}


def safe_fetch(hit):
    try:
        return fetch(hit)
    except requests.RequestException as e:
        print(f"skip {hit.get('number')}: {e}")
        return None


REPORTER = "https://api.reporter.nih.gov/v2/projects/search"


def build_eval(bucket):
    """Evaluation set: recently funded NIH projects whose funding call is one of today's open calls.

    For each project we know the 'right answer' (the call that funded it), so we can test whether
    our search puts that call in its top 10 when given only the project's title and abstract.
    """
    b = storage.Client().bucket(bucket)
    latest = max(x.name for x in b.list_blobs(prefix="raw/") if x.name.endswith("nih_calls.ndjson"))
    numbers = sorted({json.loads(line)["number"] for line in b.blob(latest).download_as_text().splitlines()
                      if line.strip()})
    per_call, projects = {}, []
    for i in range(0, len(numbers), 50):  # 50 call numbers per request, about 1 request per second
        batch = numbers[i:i + 50]
        r = requests.post(REPORTER, timeout=120, json={
            "criteria": {"opportunity_numbers": batch, "fiscal_years": [2024, 2025, 2026]},
            "include_fields": ["ApplId", "ProjectTitle", "AbstractText", "OpportunityNumber", "Organization",
                               "FiscalYear"],
            "offset": 0, "limit": 500})
        r.raise_for_status()
        for p in r.json().get("results", []):
            num = p.get("opportunity_number")
            if num in batch and p.get("abstract_text") and per_call.get(num, 0) < 3:  # max 3 per call
                per_call[num] = per_call.get(num, 0) + 1
                projects.append({"appl_id": str(p.get("appl_id")), "opportunity_number": num,
                                 "project_title": clean(p.get("project_title")),
                                 "abstract_text": clean(p.get("abstract_text"))[:6000],
                                 "org_name": (p.get("organization") or {}).get("org_name"),
                                 "fiscal_year": p.get("fiscal_year")})
        time.sleep(1)
    b.blob("eval/projects.ndjson").upload_from_string("\n".join(json.dumps(p) for p in projects),
                                                      content_type="application/x-ndjson")
    msg = f"EVAL: saved {len(projects)} funded projects from {len(per_call)} of {len(numbers)} open calls"
    print(msg)
    return msg


@functions_framework.http
def download(request):
    bucket = settings.bucket
    if (request.get_json(silent=True) or {}).get("task") == "eval":
        return build_eval(bucket)
    max_details = settings.max_details
    hits = search_nih()[:max_details]
    with ThreadPoolExecutor(WORKERS) as pool:
        calls = [c for c in pool.map(safe_fetch, hits) if c]
    folder = f"raw/{datetime.now(UTC).date().isoformat()}"
    b = storage.Client().bucket(bucket)
    raw = [{"list": c["list"], "detail": c["detail"]} for c in calls]
    b.blob(f"{folder}/nih_calls.json").upload_from_string(json.dumps(raw), content_type="application/json")
    rows = "\n".join(json.dumps(flatten(c)) for c in calls)
    b.blob(f"{folder}/nih_calls.ndjson").upload_from_string(rows, content_type="application/x-ndjson")
    b.blob("latest/nih_calls.ndjson").upload_from_string(rows, content_type="application/x-ndjson")  # for BigQuery
    with_text = sum(1 for c in calls if c["full_text"])
    msg = (f"DONE: saved {len(calls)} calls ({with_text} with full announcement text) "
           f"to gs://{bucket}/{folder}/ (json + ndjson for BigQuery)")
    print(msg)
    return msg
