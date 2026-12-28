#!/usr/bin/env bash
# Wait until <url>/health answers with the expected version. Fails after about a minute.
# Usage: check_health.sh <url> <version>
set -euo pipefail
url="$1" version="$2"
tries="${HEALTH_TRIES:-12}" wait_seconds="${HEALTH_WAIT:-5}"

for ((i = 1; i <= tries; i++)); do
  answer="$(curl --silent --show-error --fail --max-time 20 "$url/health" || true)"
  if [[ "$answer" == *'"status":"ok"'* && "$answer" == *"\"version\":\"$version\""* ]]; then
    echo "OK: $url runs version $version"
    exit 0
  fi
  echo "Try $i of $tries: not yet (answer: ${answer:-none})"
  ((i == tries)) || sleep "$wait_seconds"
done
echo "FAILED: $url/health does not show version $version" >&2
exit 1
