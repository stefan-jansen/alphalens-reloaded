#!/usr/bin/env bash
set -euo pipefail

required=(changes docs)
skipped=()
if [[ "$GITHUB_EVENT_NAME" == schedule || "$GITHUB_EVENT_NAME" == workflow_dispatch ]]; then
    required+=(compatibility coverage)
    skipped+=(test)
elif [[ "$DOCS_ONLY" == true ]]; then
    skipped+=(test compatibility coverage)
elif [[ "$DOCS_ONLY" == false ]]; then
    required+=(test coverage)
    skipped+=(compatibility)
else
    echo "Missing or invalid classification: $DOCS_ONLY" >&2
    exit 1
fi

python3 .ecosystem/scripts/ci_policy.py gate --required "${required[@]}" --skipped "${skipped[@]}"
