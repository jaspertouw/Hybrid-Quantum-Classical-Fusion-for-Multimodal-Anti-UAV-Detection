#!/bin/bash
# Verify the bundle first, score one corruption per array task, then aggregate completed scores.
set -euo pipefail
readonly bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly output="${1:?Pass an absolute path to the new run directory}"
readonly cache="${2:-/projects/prjs2348/mm-uav-threat-detection/outputs/caches/v1/corrupted_validation_full}"
readonly job="$bundle/scripts/successor/box_selection_full.job"
[[ "$output" == /* && "$cache" == /* ]]
test -f "$bundle/PLAN.json"
test -f "$cache/FULL_VALIDATION_VERIFIED.json"
mkdir "$output"
mkdir "$output/logs"
readonly submission="$output/submission.txt"
readonly log_pattern="$output/logs/%x_%A_%a.out"
preflight="$(sbatch --parsable --time=00:05:00 --output="$log_pattern" "$job" preflight "$bundle" "$cache" "$output")"
printf 'preflight=%s\n' "$preflight" >> "$submission"
workers="$(sbatch --parsable --dependency="afterok:${preflight%%;*}" --array=0-29%4 \
  --output="$log_pattern" "$job" worker "$bundle" "$cache" "$output")"
printf 'workers=%s\n' "$workers" >> "$submission"
aggregate="$(sbatch --parsable --dependency="afterok:${workers%%;*}" --time=00:10:00 \
  --output="$log_pattern" "$job" aggregate "$bundle" "$cache" "$output")"
printf 'aggregate=%s\n' "$aggregate" >> "$submission"
cat "$submission"
