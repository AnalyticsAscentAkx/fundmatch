#!/usr/bin/env bash
# Put an image on an EXISTING Cloud Run service, then check its /health.
# Only the image changes: variables, access code, memory and access rules stay as they are.
# Usage: PROJECT=... REGION=... deploy.sh <service> <image> <version>
set -euo pipefail
service="$1" image="$2" version="$3"
here="$(cd "$(dirname "$0")" && pwd)"

# --clear-base-image: the service started as a Cloud Run function, where Google may swap the
# base image underneath. Our image is complete, so that must be off.
gcloud run deploy "$service" --image "$image" --clear-base-image \
  --project "$PROJECT" --region "$REGION" --quiet

url="$(gcloud run services describe "$service" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')"
"$here/check_health.sh" "$url" "$version"

if [[ -n "${GITHUB_OUTPUT:-}" ]]; then echo "url=$url" >> "$GITHUB_OUTPUT"; fi
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then echo "**$service** runs \`$version\`: $url" >> "$GITHUB_STEP_SUMMARY"; fi
