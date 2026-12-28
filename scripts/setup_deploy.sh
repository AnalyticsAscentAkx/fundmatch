#!/usr/bin/env bash
# One-time Google Cloud setup for automatic deploys. Run it in Cloud Shell, as project owner.
# Safe to run again: it skips what already exists. It does not change production's settings
# or the nightly jobs, creates no key files, and never prints the values of settings.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"

REPO="AnalyticsAscentAkx/fundmatch"
REPO_ID="1510631628"  # GitHub's fixed number for the repo; a name could be reused, this cannot
REGION="europe-west4"
IMAGES="fundmatch"
PRODUCTION="fundmatch-agent"
STAGING="fundmatch-staging"
POOL="github"
PROVIDER="fundmatch"

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
[[ -n "$PROJECT" ]] || { echo "No project selected. Run: gcloud config set project YOUR_PROJECT_ID" >&2; exit 1; }
export CLOUDSDK_CORE_PROJECT="$PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1
ROBOT="fundmatch-deployer@$PROJECT.iam.gserviceaccount.com"

work="$(mktemp -d)"  # holds production's settings for a moment; always removed at the end
trap 'rm -rf "$work"' EXIT

exists() { "$@" >/dev/null 2>&1; }

retry() {  # a new account or pool can take a little while to be known everywhere
  for _ in 1 2 3 4 5; do "$@" >/dev/null && return 0; sleep "${RETRY_WAIT:-10}"; done
  echo "FAILED: $*" >&2; return 1
}

echo "Reading $PRODUCTION in project $PROJECT ..."
gcloud run services describe "$PRODUCTION" --region "$REGION" --format json > "$work/production.json"
field() { python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print($1)" "$work/production.json"; }

if [[ "$(field 's["metadata"].get("labels", {}).get("goog-managed-by", "")')" == "cloudfunctions" ]]; then
  echo "STOP: $PRODUCTION is managed by Cloud Functions, so replacing its image needs another plan." >&2
  exit 1
fi
names="$(field '", ".join(e["name"] for e in s["spec"]["template"]["spec"]["containers"][0].get("env", []))')"
if [[ ", $names," != *", DEMO_CODE,"* ]]; then
  echo "STOP: $PRODUCTION has no DEMO_CODE, so staging would be open to everyone. Settings found: $names" >&2
  exit 1
fi
NUMBER="$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')"
RUNTIME="$(field 's["spec"]["template"]["spec"].get("serviceAccountName", "")')"
RUNTIME="${RUNTIME:-$NUMBER-compute@developer.gserviceaccount.com}"

cat <<PLAN

This will add to project $PROJECT:
  - an image store "$IMAGES" in $REGION
  - a service "$STAGING", copied from $PRODUCTION (settings: $names)
  - a robot account "fundmatch-deployer" that may only: store images there,
    update these two services, and let them run as $RUNTIME
  - keyless login for that robot, only from the main branch of $REPO
PLAN
read -r -p "Continue? Type yes: " answer
[[ "$answer" == "yes" ]] || { echo "Nothing was changed."; exit 1; }

echo "1/5 Switching on the needed Google services"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com iam.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com

echo "2/5 Image store"
exists gcloud artifacts repositories describe "$IMAGES" --location "$REGION" ||
  gcloud artifacts repositories create "$IMAGES" --location "$REGION" --repository-format docker

echo "3/5 Staging"
if ! exists gcloud run services describe "$STAGING" --region "$REGION"; then
  python3 "$here/staging_config.py" "$STAGING" < "$work/production.json" > "$work/staging.json"
  gcloud run services replace "$work/staging.json" --region "$REGION"
fi
# The page can be opened by anyone, like production; a search still needs the access code.
gcloud run services add-iam-policy-binding "$STAGING" --region "$REGION" \
  --member allUsers --role roles/run.invoker >/dev/null

echo "4/5 Robot account and its permissions"
exists gcloud iam service-accounts describe "$ROBOT" ||
  gcloud iam service-accounts create fundmatch-deployer --display-name "FundMatch deployer (GitHub Actions)"
retry gcloud artifacts repositories add-iam-policy-binding "$IMAGES" --location "$REGION" \
  --member "serviceAccount:$ROBOT" --role roles/artifactregistry.writer
for service in "$STAGING" "$PRODUCTION"; do
  retry gcloud run services add-iam-policy-binding "$service" --region "$REGION" \
    --member "serviceAccount:$ROBOT" --role roles/run.developer
done
retry gcloud iam service-accounts add-iam-policy-binding "$RUNTIME" \
  --member "serviceAccount:$ROBOT" --role roles/iam.serviceAccountUser

echo "5/5 Keyless login from GitHub"
exists gcloud iam workload-identity-pools describe "$POOL" --location global ||
  gcloud iam workload-identity-pools create "$POOL" --location global --display-name "GitHub"
exists gcloud iam workload-identity-pools providers describe "$PROVIDER" --location global \
  --workload-identity-pool "$POOL" ||
  retry gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --location global \
    --workload-identity-pool "$POOL" --issuer-uri "https://token.actions.githubusercontent.com" \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
    --attribute-condition "assertion.repository == '$REPO' && assertion.repository_id == '$REPO_ID' && assertion.ref == 'refs/heads/main'"
pool_path="projects/$NUMBER/locations/global/workloadIdentityPools/$POOL"
retry gcloud iam service-accounts add-iam-policy-binding "$ROBOT" --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/$pool_path/attribute.repository/$REPO"

cat <<DONE

Done. Add these two VARIABLES (not secrets) on GitHub:
  GCP_PROJECT       $PROJECT
  GCP_WIF_PROVIDER  $pool_path/providers/$PROVIDER
DONE
