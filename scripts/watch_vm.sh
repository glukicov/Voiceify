#!/usr/bin/env bash
set -uo pipefail

name=${1:?usage: watch_vm.sh VM_NAME ZONE PROJECT}
zone=${2:?usage: watch_vm.sh VM_NAME ZONE PROJECT}
project=${3:?usage: watch_vm.sh VM_NAME ZONE PROJECT}
start=0
err=$(mktemp)

while true; do
  if ! gcloud compute instances describe "$name" --zone "$zone" --project "$project" --format="value(status)" > /dev/null 2>&1; then
    echo "VM $name is gone (deleted)"
    exit 0
  fi
  out=$(gcloud compute instances get-serial-port-output "$name" --zone "$zone" --project "$project" --start="$start" 2> "$err") || { sleep 30; continue; }
  next=$(grep -o "start=[0-9]*" "$err" | tail -1 | cut -d= -f2)
  [ -n "$next" ] && start=$next
  echo "$out" | grep "startup-script" | tr '\r' '\n' \
    | grep -oE "Generated [0-9]+/[0-9]+ in [0-9]+s|'eval_loss': '[0-9.]+'|'train_loss': '[0-9.]+'|Merged model written.*|Traceback.*|[A-Za-z]*Error.*|Killed|out of memory.*|failed with error.*" \
    | sort -u | cut -c1-250
  sleep 45
done
