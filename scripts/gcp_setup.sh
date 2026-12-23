#!/usr/bin/env bash
# Create what the pipeline needs in one Google Cloud project: APIs, a bucket, an image repository and
# two service accounts. Idempotent: run it again after a failure. Creates nothing that runs by the hour.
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

step "Service accounts"
create_account voiceify-run "Voiceify gateway and model services"
create_account voiceify-caller "Voiceify API client"
runner="voiceify-run@$project.iam.gserviceaccount.com"
grant_bucket "$runner" roles/storage.objectViewer
grant_project "$runner" roles/aiplatform.user

step "Compute Engine default account: training VM outputs, self-deletion and image builds"
number=$(gcloud projects describe "$project" --format='value(projectNumber)')
compute="$number-compute@developer.gserviceaccount.com"
grant_bucket "$compute" roles/storage.objectAdmin
grant_project "$compute" roles/compute.instanceAdmin.v1
grant_project "$compute" roles/cloudbuild.builds.builder

echo
echo "Done. Before training, check the project has GPU quota (GPUs-all-regions and an L4 in one region):"
echo "  https://console.cloud.google.com/iam-admin/quotas?project=$project"
