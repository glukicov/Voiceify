#!/usr/bin/env bash
set -euo pipefail

meta() {
  curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/$1"
}

delete_self() {
  local project token
  project=$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/project/project-id)
  token=$(meta service-accounts/default/token | sed -E 's/.*"access_token" *: *"([^"]+)".*/\1/')
  curl -sS --fail-with-body --retry 5 --retry-all-errors -X DELETE -H @- \
    "https://compute.googleapis.com/compute/v1/projects/${project}/zones/${ZONE}/instances/${NAME}" <<< "Authorization: Bearer ${token}"
}

NAME=$(meta name)
ZONE=$(meta zone | awk -F/ '{print $NF}')
BUCKET=$(meta attributes/bucket)
JOB=$(meta attributes/job)
RUN=$(meta attributes/run)
DATASET=$(meta attributes/dataset)
TRAIN_ARGS=$(meta attributes/train-args)
PARENT_RUN=$(meta attributes/parent-run || true)
ENTRYPOINT=train.py
LOG=/var/log/voiceify-train.log

finish() {
  local status=$?
  if gcloud storage rsync -r /work/out "gs://${BUCKET}/${RUN}" --exclude='^DONE$'; then
    if [[ "$status" == 0 && -s /work/out/DONE ]]; then
      gcloud storage cp /work/out/DONE "gs://${BUCKET}/${RUN}/DONE" || true
    fi
  fi
  if [[ -f "${LOG}" ]]; then
    gcloud storage cp "${LOG}" "gs://${BUCKET}/${RUN}/train.log" || true
  fi
  delete_self
}
trap finish EXIT

mkdir -p /work/data /work/out
gcloud storage cp "gs://${BUCKET}/${DATASET}/*.jsonl" /work/data/
gcloud storage cp "gs://${BUCKET}/${JOB}/train.py" "gs://${BUCKET}/${JOB}/requirements.txt" /work/
if [[ -n "${PARENT_RUN}" ]]; then
  ENTRYPOINT=preference.py
  export PYTORCH_ALLOC_CONF=expandable_segments:True
  mkdir -p /work/parent
  printf '%s\n' "${PARENT_RUN}" > /work/parent/run.txt
  gcloud storage cp "gs://${BUCKET}/${PARENT_RUN}/adapter/adapter_config.json" "gs://${BUCKET}/${PARENT_RUN}/adapter/adapter_model.safetensors" /work/parent/
  gcloud storage cp "gs://${BUCKET}/${PARENT_RUN}/finetuned.jsonl" /work/out/base.jsonl
  gcloud storage cp "gs://${BUCKET}/${JOB}/preference.py" "gs://${BUCKET}/${JOB}/preferences.py" /work/
fi

until nvidia-smi > /dev/null 2>&1; do sleep 10; done
nvidia-smi

export HOME=/root UV_INSTALL_DIR=/usr/local/bin PYTHONUNBUFFERED=1
curl -LsSf https://astral.sh/uv/0.13.7/install.sh | sh
uv venv /work/venv --python 3.12
uv pip install --python /work/venv/bin/python -r /work/requirements.txt
/work/venv/bin/python "/work/${ENTRYPOINT}" --data=/work/data --out=/work/out ${TRAIN_ARGS} 2>&1 | tee "${LOG}"
