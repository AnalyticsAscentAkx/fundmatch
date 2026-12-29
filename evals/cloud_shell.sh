#!/usr/bin/env bash
# Run the evals in Google Cloud Shell, with production's model and search settings.
#   evals/cloud_shell.sh pick   choose the cases (no model requests)
#   evals/cloud_shell.sh run    run the cases in evals/golden.json (costs a few cents per case)
#   evals/cloud_shell.sh first  pick, then run those cases
# Only reads from the project. Files go to ~/fundmatch-evals.
set -euo pipefail
cd "$(dirname "$0")/.."
step="${1:-}"
[[ "$step" =~ ^(pick|run|first)$ ]] || { echo "Usage: $0 pick|run|first" >&2; exit 1; }
out="$HOME/fundmatch-evals"
venv="${EVAL_VENV:-/tmp/fundmatch-venv}"
mkdir -p "$out"

[[ -n "$(gcloud config get-value project 2>/dev/null)" ]] ||
  { echo "No project selected. Run: gcloud config set project YOUR_PROJECT_ID" >&2; exit 1; }

# Copy only these settings from production; the access code is not needed and not read into the evals.
service="$(gcloud run services describe fundmatch-agent --region europe-west4 --format json)"
settings="$(python3 -c '
import json, shlex, sys
wanted = {"PROJECT", "LLM_BACKEND", "LLM_REGION", "GEMINI_MODEL", "CLAUDE_MODEL", "SEARCH", "TOP_K"}
for e in json.load(sys.stdin)["spec"]["template"]["spec"]["containers"][0].get("env", []):
    if e["name"] in wanted and "value" in e:
        print("export", e["name"] + "=" + shlex.quote(e["value"]))
' <<< "$service")"
unset service
files=()
eval "$settings"
export MIN_FIT=0  # always list 5 calls, also weak ones; the cases check the scores themselves
APP_VERSION="$(git rev-parse HEAD)"
export APP_VERSION

if [[ ! -f "$venv/ready" ]]; then
  echo "Installing the libraries (1-3 minutes, only the first time) ..."
  python3 -m venv "$venv"
  "$venv/bin/pip" install --quiet -r functions/agent/requirements.txt
  touch "$venv/ready"
fi

cases="evals/golden.json"
if [[ "$step" != run ]]; then
  projects=""
  for bucket in $(gcloud storage ls); do
    if gcloud storage ls "${bucket}eval/projects.ndjson" >/dev/null 2>&1; then projects="${bucket}eval/projects.ndjson"; fi
  done
  [[ -n "$projects" ]] || { echo "No eval/projects.ndjson found in this project's buckets." >&2; exit 1; }
  gcloud storage cp "$projects" "$out/projects.ndjson" --quiet
  "$venv/bin/python" -m evals.pick_cases "$out/projects.ndjson" "$out/golden.json"
  cases="$out/golden.json"
  files=("$cases")
fi
if [[ "$step" != pick ]]; then
  options=(--cases "$cases" --out "$out")
  last="$(ls evals/results/*.json 2>/dev/null | tail -1 || true)"  # the names start with the date
  if [[ -n "$last" ]]; then options+=(--compare "$last"); fi
  "$venv/bin/python" -m evals.run "${options[@]}"
  files+=("$(ls -t "$out"/20*.json | head -1)")
fi
echo "Click Download for each file: ${files[*]}"
if command -v cloudshell >/dev/null; then for file in "${files[@]}"; do cloudshell download "$file"; done; fi
