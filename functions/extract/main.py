import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import functions_framework
from google.cloud import storage

PROMPT = """You read one US NIH funding call and extract who is eligible to apply.
Return JSON only, no other text:
{"org_types": [], "career_stages": [], "foreign_orgs_allowed": null, "other_rules": [], "quotes": []}
- org_types: organisation types allowed (for example "higher education", "small business")
- career_stages: career stages allowed (for example "early-stage investigator", "postdoc"); [] if any
- foreign_orgs_allowed: true, false, or null if the text does not say
- other_rules: any other eligibility rule, in plain words
- quotes: the exact sentences from the text that state these rules, copied word for word

Funding call:
"""


def call_text(call):
    d = call.get("detail") or {}
    syn = d.get("synopsis") or {}
    parts = [call.get("list", {}).get("title", ""), syn.get("synopsisDesc", ""),
             syn.get("applicantEligibilityDesc", ""),
             ", ".join(t.get("description", "") for t in syn.get("applicantTypes") or [])]
    text = "\n".join(p for p in parts if p)
    return (text or json.dumps(d))[:15000]


def parse(text):
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def make_llm():
    """Tiny LLM gateway: one function, swappable provider. LLM_BACKEND = gemini (default) or claude."""
    project, region = os.environ["PROJECT"], os.environ.get("LLM_REGION", "global")
    if os.environ.get("LLM_BACKEND", "gemini") == "claude":
        from anthropic import AnthropicVertex
        client, model = AnthropicVertex(project_id=project, region=region), os.environ["CLAUDE_MODEL"]

        def ask(prompt):
            m = client.messages.create(model=model, max_tokens=800, temperature=0,
                                       messages=[{"role": "user", "content": prompt}])
            return m.content[0].text, m.usage.input_tokens, m.usage.output_tokens
        return ask

    from google import genai
    from google.genai import types
    client, model = genai.Client(vertexai=True, project=project, location=region), os.environ["GEMINI_MODEL"]
    config = types.GenerateContentConfig(temperature=0, max_output_tokens=2048,
                                         response_mime_type="application/json")

    def ask(prompt):
        r = client.models.generate_content(model=model, contents=prompt, config=config)
        u = r.usage_metadata
        return r.text or "", u.prompt_token_count or 0, u.candidates_token_count or 0
    return ask


def read_rules(call, ask):
    """Ask the model for one call's eligibility rules and return one flat row (None if it failed)."""
    text = call_text(call)
    try:
        answer, t_in, t_out = ask(PROMPT + text)
        rules = parse(answer)
    except Exception as e:  # noqa: BLE001 - one bad call must not stop the night's run; it is retried tomorrow
        print(f"skip {call.get('list', {}).get('number')}: {e}")
        return None
    quotes = [q for q in rules.get("quotes") or [] if isinstance(q, str)]
    h = call.get("list", {})
    return {"id": str(h.get("id")), "number": h.get("number"),
            "foreign_orgs_allowed": rules.get("foreign_orgs_allowed"),
            "org_types": "; ".join(map(str, rules.get("org_types") or [])),
            "career_stages": "; ".join(map(str, rules.get("career_stages") or [])),
            "other_rules": "; ".join(map(str, rules.get("other_rules") or [])),
            "quote": quotes[0] if quotes else "",
            "quotes_verified": bool(quotes) and all(q in text for q in quotes),  # catches made-up quotes
            "extracted_on": datetime.now(UTC).date().isoformat(),
            "tokens": t_in + t_out}


@functions_framework.http
def extract(request):
    """Nightly: read eligibility rules for NEW calls only; keep yesterday's rules for calls already read."""
    bucket = storage.Client().bucket(os.environ["BUCKET"])
    max_calls = int(os.environ.get("MAX_CALLS", "700"))
    ask = make_llm()

    latest = max(b.name for b in bucket.list_blobs(prefix="raw/") if b.name.endswith("nih_calls.json"))
    calls = json.loads(bucket.blob(latest).download_as_text())
    open_ids = {str(c.get("list", {}).get("id")) for c in calls}

    previous = {}
    old = bucket.blob("latest/rules.ndjson")
    if old.exists():
        for line in old.download_as_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["id"] in open_ids:  # drop calls that have closed
                    previous[row["id"]] = row
    new_calls = [c for c in calls if str(c.get("list", {}).get("id")) not in previous][:max_calls]

    with ThreadPoolExecutor(16) as pool:  # 16 at a time: a first full run of ~600 calls takes ~2 minutes
        new_rows = [r for r in pool.map(lambda c: read_rules(c, ask), new_calls) if r]

    rows = list(previous.values()) + new_rows
    data = "\n".join(json.dumps(r) for r in rows)
    day = datetime.now(UTC).date().isoformat()
    bucket.blob(f"rules/{day}/rules.ndjson").upload_from_string(data, content_type="application/x-ndjson")
    bucket.blob("latest/rules.ndjson").upload_from_string(data, content_type="application/x-ndjson")
    verified = sum(r["quotes_verified"] for r in new_rows)
    tokens = sum(r["tokens"] for r in new_rows)
    msg = (f"DONE: {len(rows)} calls have rules ({len(previous)} kept, {len(new_rows)} new, "
           f"quotes verified {verified}/{len(new_rows)}, {tokens} tokens) from {latest}")
    print(msg)
    return msg
