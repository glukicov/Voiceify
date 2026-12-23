set shell := ["bash", "-euo", "pipefail", "-c"]
set dotenv-load := true

project := env("APP_GCP_PROJECT_ID", "")
region := env("APP_GCP_REGION", "us-central1")
bucket := env("APP_GCS_BUCKET", "")
model_region := env("MODEL_REGION", region)
model_service := "voiceify-model"
registry := region + "-docker.pkg.dev/" + project + "/voiceify"
gateway_image := registry + "/gateway:latest"
model_image := registry + "/model:latest"
model_sa := "voiceify-model@" + project + ".iam.gserviceaccount.com"
gateway_sa := "voiceify-gateway@" + project + ".iam.gserviceaccount.com"
build_sa := "projects/" + project + "/serviceAccounts/voiceify-build@" + project + ".iam.gserviceaccount.com"
caller := "voiceify-caller@" + project + ".iam.gserviceaccount.com"
weights_bucket := bucket
weights_prefix := ""
serving_dir := "serving"
serving_manifest_sha256 := ""
serve_temperature := "0.7"
source_editor := ""
source_editor_fallback := ""
serve_drafts := if source_editor == "" { "1" } else { "3" }
serve_occasions := "[]"
voice_pass := "true"
quoted_narration := "true"
promotion_claims := "true"
expressive_emoji := "false"

# List recipes
default:
    @just --list --unsorted

# Install the locked dependencies and the git hooks
setup:
    uv sync --locked
    uv run pre-commit install --install-hooks

[private]
cloud:
    @[[ -n "{{ project }}" && -n "{{ bucket }}" ]] || { echo "set APP_GCP_PROJECT_ID and APP_GCS_BUCKET in .env" >&2; exit 1; }

# One-off Google Cloud setup: APIs, bucket, image repository and service accounts
gcp-setup: cloud
    bash scripts/gcp_setup.sh {{ project }} {{ region }} {{ bucket }}

# Apply repository settings and the main-branch ruleset with the gh CLI (needs admin)
github-settings:
    bash scripts/github_settings.sh

# Run the tests; extra arguments go to pytest (`just test -k cli -x`)
test *args:
    uv run pytest {{ args }}

# Exactly what CI runs: every pre-commit hook (they fix what they can, then fail), then pytest with coverage
check:
    uv run pre-commit run --all-files --show-diff-on-failure
    uv run pytest --cov --cov-report=term-missing

# Run the CLI: `just run scrape --links data/scrape_links.json`
[positional-arguments]
run *args:
    uv run voiceify "$@"

# Stage 1: scrape the seed links into artifacts/documents.jsonl, skipping links already stored
scrape:
    uv run voiceify scrape

# Stage 2: clean and chunk the documents into artifacts/chunks.jsonl
features:
    uv run voiceify features

# Stage 3: embed the chunks into artifacts/index (downloads the embedding model on first run)
index:
    uv run voiceify index

# Find the passages of your writing closest to a query: `just search "slow database" -k 2`
[positional-arguments]
search *args:
    uv run voiceify search "$@"

# Stage 4: neutralise chunks with the Meta API into artifacts/pairs.jsonl (needs META_API_KEY; `--limit 3` to smoke test)
pairs *args:
    uv run voiceify pairs {{ args }}

# Open a marimo notebook for editing
nb notebook="notebooks/explore.py":
    uv run marimo edit {{ notebook }}

# Stage 5: chat-format train/test sets with retrieved style exemplars, into artifacts/datasets/
datasets:
    uv run voiceify datasets

# Stages 1-5 plus the bucket upload as one ZenML pipeline (pairs are resumable: only new chunks cost Meta calls)
pipeline:
    uv run voiceify pipeline

# Re-resolve the training VM's dependencies (jobs/requirements.in) into a hashed lock
lock-training:
    uv pip compile jobs/requirements.in -o jobs/requirements.txt --generate-hashes --python-version 3.12 --python-platform x86_64-manylinux_2_28 --custom-compile-command "just lock-training" --quiet

# Upload the datasets the GPU job trains on
upload-datasets: cloud
    gcloud storage cp artifacts/datasets/*.jsonl gs://{{ bucket }}/datasets/ --project={{ project }}

# Stage 6: boot a self-deleting L4 VM that fine-tunes MODEL (`just train google/gemma-4-E4B-it`; limit>0 = smoke run)
train model limit="0" epochs="1":
    uv run voiceify train --model {{ model }} --limit {{ limit }} --epochs {{ epochs }}

# Follow a training VM's progress (generations, eval loss, merge, errors) until it deletes itself
watch vm zone: cloud
    bash scripts/watch_vm.sh {{ vm }} {{ zone }} {{ project }}

# Download one run's generations and metrics into artifacts/runs/
pull model:
    uv run voiceify pull --model {{ model }}

# Stage 7a: Meta judge scores for every pulled run, with your originals as the control
judge:
    uv run voiceify judge

# Stage 7b: write the blind A/B/C test and its separate answer key
blind:
    uv run voiceify blind

# Stage 7c: vote in the blind test (opens a marimo app; reveal only after saving)
vote:
    uv run marimo run notebooks/blind_test.py

# Build the vLLM model image and the CPU gateway image with Cloud Build
build: cloud
    gcloud builds submit deploy/model --tag={{ registry }}/model:latest --region={{ region }} --project={{ project }} --machine-type=e2-highcpu-8 --disk-size=100 \
      --service-account={{ build_sa }} --default-buckets-behavior=regional-user-owned-bucket
    gcloud builds submit . --tag={{ registry }}/gateway:latest --region={{ region }} --project={{ project }} \
      --service-account={{ build_sa }} --default-buckets-behavior=regional-user-owned-bucket

# Upload the retrieval index and the editor's demonstrations, which the gateway reads (`just pipeline` does this too)
upload-index: cloud
    gcloud storage cp -r artifacts/index gs://{{ bucket }}/serving/ --project={{ project }}
    gcloud storage cp artifacts/datasets/*.jsonl gs://{{ bucket }}/serving/datasets/ --project={{ project }}

# Deploy a fine-tuned run from the bucket on one scale-to-zero L4 (set weights_prefix to serve another folder)
deploy-model run="gemma-4-e4b-it" quantization="": cloud
    gcloud run deploy {{ model_service }} --image={{ model_image }} --region={{ model_region }} --project={{ project }} \
      --service-account={{ model_sa }} --no-allow-unauthenticated --port=8000 \
      --gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy --cpu=8 --memory=32Gi --no-cpu-throttling \
      --min-instances=0 --max-instances=1 --concurrency=4 --timeout=900 \
      --add-volume=name=weights,type=cloud-storage,bucket={{ weights_bucket }},readonly=true \
      --add-volume-mount=volume=weights,mount-path=/gcs \
      --set-env-vars='MODEL_PATH=/gcs/{{ if weights_prefix == "" { "runs/" + run + "/merged" } else { weights_prefix } }},SERVED_MODEL_NAME={{ run }}-finetuned,QUANTIZATION={{ quantization }},HF_HUB_OFFLINE=1' \
      --args=--language-model-only,--enforce-eager,--max-num-seqs=4 \
      --startup-probe=httpGet.path=/health,httpGet.port=8000,initialDelaySeconds=60,periodSeconds=30,timeoutSeconds=10,failureThreshold=40 \
      --labels=app=voiceify --quiet

# Deploy the gateway (IAM-only: the caller account and yours). UPSTREAM=model for the GPU service, meta for the Meta stand-in
deploy-gateway upstream="model" tag="": cloud
    #!/usr/bin/env bash
    set -euo pipefail
    me=$(gcloud config get account)
    env_file=$(mktemp)
    trap 'rm -f "${env_file}"' EXIT
    traffic=()
    if [[ -n "{{ tag }}" ]]; then
      traffic=(--no-traffic --tag="{{ tag }}")
    fi
    if [[ "{{ upstream }}" == "meta" ]]; then
      model_url=https://api.meta.ai/v1; model_name=muse-ember-1.0
      secrets=(--set-secrets=APP_MODEL_API_KEY=voiceify-meta-key:latest)
    else
      service=$(gcloud run services describe {{ model_service }} --region={{ model_region }} --project={{ project }} --format=json)
      model_url=$(jq -er '.status.url' <<< "${service}")/v1
      model_name=$(jq -er '.spec.template.spec.containers[0].env[] | select(.name == "SERVED_MODEL_NAME") | .value' <<< "${service}")
      secrets=(--clear-secrets)
      gcloud run services add-iam-policy-binding {{ model_service }} --region={{ model_region }} --project={{ project }} \
        --member=serviceAccount:{{ gateway_sa }} --role=roles/run.invoker --quiet > /dev/null
    fi
    printf '%s\n' "APP_AUTH_MODE: iam" "APP_GCP_PROJECT_ID: {{ project }}" "APP_ALLOWED_CALLERS: '[\"{{ caller }}\", \"${me}\"]'" \
      "APP_ARTIFACTS_DIR: /data/{{ serving_dir }}" "APP_MODEL_URL: ${model_url}" "APP_MODEL_NAME: ${model_name}" > "${env_file}"
    printf '%s\n' 'APP_SERVE_TEMPERATURE: "{{ serve_temperature }}"' >> "${env_file}"
    if [[ "{{ upstream }}" == "model" && -n "{{ source_editor }}" ]]; then
      printf '%s\n' 'APP_SERVE_VOICE_PASS: "{{ voice_pass }}"' >> "${env_file}"
      printf "APP_SERVE_OCCASIONS: '%s'\n" '{{ serve_occasions }}' >> "${env_file}"
      printf '%s\n' 'APP_SERVE_DRAFTS: "{{ serve_drafts }}"' >> "${env_file}"
      printf '%s\n' 'APP_SERVE_QUOTED_NARRATION: "{{ quoted_narration }}"' >> "${env_file}"
      printf '%s\n' 'APP_SERVE_PROMOTION_CLAIMS: "{{ promotion_claims }}"' >> "${env_file}"
      printf '%s\n' 'APP_SERVE_EXPRESSIVE_EMOJI: "{{ expressive_emoji }}"' >> "${env_file}"
    fi
    if [[ -n "{{ serving_manifest_sha256 }}" ]]; then
      printf '%s\n' "APP_SERVING_MANIFEST_SHA256: {{ serving_manifest_sha256 }}" >> "${env_file}"
    fi
    if [[ "{{ upstream }}" == "model" && -n "{{ source_editor }}" ]]; then
      printf '%s\n' "APP_SOURCE_EDITOR_MODEL: {{ source_editor }}" >> "${env_file}"
      if [[ -n "{{ source_editor_fallback }}" ]]; then
        printf '%s\n' "APP_SOURCE_EDITOR_FALLBACK_MODEL: {{ source_editor_fallback }}" >> "${env_file}"
      fi
      printf '%s\n' 'APP_SOURCE_EDITOR_PRIMARY_TIMEOUT_SECONDS: "60"' 'APP_SERVE_WAKE_WRITER: "true"' >> "${env_file}"
    fi
    if [[ "{{ upstream }}" == "model" && -n "{{ source_editor }}" ]]; then
      gcloud projects add-iam-policy-binding {{ project }} --member=serviceAccount:{{ gateway_sa }} \
        --role=roles/aiplatform.user --condition=None --quiet > /dev/null
    fi
    gcloud run deploy voiceify --image={{ gateway_image }} --region={{ region }} --project={{ project }} \
      --service-account={{ gateway_sa }} --no-allow-unauthenticated --cpu=1 --memory=2Gi \
      --min-instances=0 --max-instances=1 --concurrency=16 --timeout=900 \
      --add-volume=name=data,type=cloud-storage,bucket={{ bucket }},readonly=true \
      --add-volume-mount=volume=data,mount-path=/data \
      --env-vars-file="${env_file}" "${secrets[@]}" ${traffic[@]+"${traffic[@]}"} --labels=app=voiceify --quiet
    gcloud run services add-iam-policy-binding voiceify --region={{ region }} --project={{ project }} \
      --member=serviceAccount:{{ caller }} --role=roles/run.invoker --quiet > /dev/null

# Create a key file for the caller service account (it can only invoke the gateway); keep it out of the repo
caller-key path="~/.config/voiceify/caller-sa.json": cloud
    #!/usr/bin/env bash
    set -euo pipefail
    target=$(eval echo "{{ path }}")
    mkdir -p "$(dirname "${target}")" && umask 077
    gcloud iam service-accounts keys create "${target}" --iam-account={{ caller }} --project={{ project }}
    echo "key written to ${target}; list or revoke with: gcloud iam service-accounts keys list --iam-account={{ caller }}"

# Rewrite TEXT through the deployed API as yourself (`just rewrite "Some neutral text."`)
[positional-arguments]
rewrite text: cloud
    #!/usr/bin/env bash
    set -euo pipefail
    url=$(gcloud run services describe voiceify --region={{ region }} --project={{ project }} --format='value(status.url)')
    jq -n --arg text "$1" '{text: $text}' | curl -sS --fail-with-body --max-time 900 "${url}/v1/rewrite" \
      -H "Authorization: Bearer $(gcloud auth print-identity-token)" -H "Content-Type: application/json" -d @- | jq -r .text

# Everything this project has that could bill: VMs, Cloud Run services, images, bucket size
billable: cloud
    -gcloud compute instances list --project={{ project }} --filter=labels.app=voiceify --format='table(name,zone.basename(),status)'
    -gcloud run services list --project={{ project }} --platform=managed --filter='metadata.labels.app=voiceify' --format='table(metadata.name,metadata.labels."cloud.googleapis.com/location",status.url)'
    -gcloud artifacts docker images list {{ registry }} --format='table(package.basename(),updateTime)'
    -gcloud storage du -s gs://{{ bucket }}
