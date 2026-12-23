#!/usr/bin/env bash
# Create what the pipeline needs in one Google Cloud project: APIs, a bucket, an image repository and
# one narrow service account per job. Idempotent: run it again after a failure. Creates nothing that
# runs by the hour, and grants nothing to the project's default service accounts.
set -euo pipefail

project=${1:?usage: gcp_setup.sh PROJECT REGION BUCKET}
region=${2:?usage: gcp_setup.sh PROJECT REGION BUCKET}
bucket=${3:?usage: gcp_setup.sh PROJECT REGION BUCKET}

step() { echo "== $*"; }

step "APIs"
gcloud services enable --project="$project" \
  compute.googleapis.com run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  storage.googleapis.com iam.googleapis.com aiplatform.googleapis.com secretmanager.googleapis.com

step "Bucket gs://$bucket"
gcloud storage buckets describe "gs://$bucket" --project="$project" > /dev/null 2>&1 \
  || gcloud storage buckets create "gs://$bucket" --project="$project" --location="$region" \
       --uniform-bucket-level-access --public-access-prevention

step "Artifact Registry repository"
gcloud artifacts repositories describe voiceify --location="$region" --project="$project" > /dev/null 2>&1 \
  || gcloud artifacts repositories create voiceify --repository-format=docker --location="$region" --project="$project"

create_account() {
  local account="$1@$project.iam.gserviceaccount.com"
  gcloud iam service-accounts describe "$account" --project="$project" > /dev/null 2>&1 \
    || gcloud iam service-accounts create "$1" --display-name="$2" --project="$project"
}

grant_project() {
  gcloud projects add-iam-policy-binding "$project" --member="serviceAccount:$1" --role="$2" \
    --condition=None --quiet > /dev/null
}

grant_bucket() {
  gcloud storage buckets add-iam-policy-binding "gs://$bucket" --member="serviceAccount:$1" --role="$2" > /dev/null
}

step "Service accounts: one per job"
create_account voiceify-trainer "Voiceify training VM"
create_account voiceify-build "Voiceify image builds"
create_account voiceify-model "Voiceify model service"
create_account voiceify-gateway "Voiceify gateway service"
create_account voiceify-caller "Voiceify API client"

account() { echo "$1@$project.iam.gserviceaccount.com"; }

step "Model and gateway: read the bucket"
grant_bucket "$(account voiceify-model)" roles/storage.objectViewer
grant_bucket "$(account voiceify-gateway)" roles/storage.objectViewer

step "Image builds: Cloud Build only"
grant_project "$(account voiceify-build)" roles/cloudbuild.builds.builder

step "Training VM: write to the bucket, delete VMs named voiceify-*"
grant_bucket "$(account voiceify-trainer)" roles/storage.objectUser
gcloud iam roles describe voiceifyVmDeleter --project="$project" > /dev/null 2>&1 \
  || gcloud iam roles create voiceifyVmDeleter --project="$project" --title="Voiceify VM deleter" \
       --permissions=compute.instances.delete --stage=GA
condition=$(mktemp)
trap 'rm -f "$condition"' EXIT
cat > "$condition" <<'JSON'
{
  "title": "voiceify-vms-only",
  "expression": "resource.type == 'compute.googleapis.com/Instance' && resource.name.extract('/instances/{name}').startsWith('voiceify-')"
}
JSON
gcloud projects add-iam-policy-binding "$project" --member="serviceAccount:$(account voiceify-trainer)" \
  --role="projects/$project/roles/voiceifyVmDeleter" --condition-from-file="$condition" --quiet > /dev/null

echo
echo "Done. Before training, check the project has GPU quota (GPUs-all-regions and an L4 in one region):"
echo "  https://console.cloud.google.com/iam-admin/quotas?project=$project"
