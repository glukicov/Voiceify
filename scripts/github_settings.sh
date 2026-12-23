#!/usr/bin/env bash
# Apply this repository's GitHub settings with the gh CLI. Idempotent: run it again after editing.
#
# Needs `gh auth login` with admin rights on the repository. Steps for features GitHub gates by
# plan (secret scanning on private repos, for example) warn and carry on when they fail; every other
# step stops the script, so a missing ruleset is never reported as success.
set -euo pipefail

repo=$(gh repo view --json nameWithOwner --jq .nameWithOwner)
echo "Configuring $repo"

step() {
  local what=$1
  shift
  "$@" >/dev/null
  echo "  ok    $what"
}

optional() {
  local what=$1
  shift
  if "$@" >/dev/null; then echo "  ok    $what"; else echo "  skip  $what (see the error above; often plan-gated)" >&2; fi
}

step "merge settings: squash only, auto-merge, delete merged branches" \
  gh api -X PATCH "repos/$repo" \
    -F allow_squash_merge=true -F allow_merge_commit=false -F allow_rebase_merge=false \
    -F allow_auto_merge=true -F allow_update_branch=true -F delete_branch_on_merge=true \
    -f squash_merge_commit_title=PR_TITLE -f squash_merge_commit_message=PR_BODY \
    -F has_wiki=false -F has_projects=false

optional "secret scanning and push protection" \
  gh api -X PATCH "repos/$repo" --input - <<'JSON'
{"security_and_analysis": {"secret_scanning": {"status": "enabled"}, "secret_scanning_push_protection": {"status": "enabled"}}}
JSON

optional "Dependabot alerts" gh api -X PUT "repos/$repo/vulnerability-alerts"
optional "private vulnerability reporting" gh api -X PUT "repos/$repo/private-vulnerability-reporting"

step "Actions: read-only GITHUB_TOKEN, no PR approvals by workflows" \
  gh api -X PUT "repos/$repo/actions/permissions/workflow" \
    -f default_workflow_permissions=read -F can_approve_pull_request_reviews=false

ruleset_file="$(dirname "$0")/../.github/rulesets/main.json"
ruleset_id=$(gh api "repos/$repo/rulesets" --jq '.[] | select(.name == "main") | .id')
if [[ -n "$ruleset_id" ]]; then
  step "ruleset 'main' (updated)" gh api -X PUT "repos/$repo/rulesets/$ruleset_id" --input "$ruleset_file"
else
  step "ruleset 'main' (created)" gh api -X POST "repos/$repo/rulesets" --input "$ruleset_file"
fi

step "topics" gh repo edit "$repo" --add-topic python --add-topic uv --add-topic python314

echo "Done. Review at https://github.com/$repo/settings"
