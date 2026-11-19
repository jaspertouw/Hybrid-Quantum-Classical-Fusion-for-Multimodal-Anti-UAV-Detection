#!/bin/bash
# Submit only after the user approves this aggregate workload and runtime budget.
set -euo pipefail
readonly mode="${1:?Pass the plan mode}"
case "$mode" in
  grid|seeds) count=20; concurrency=2 ;;
  ablations) count=30; concurrency=4 ;;
  *) printf 'Unsupported fusion array mode: %s\n' "$mode" >&2; exit 2 ;;
esac
readonly SOURCE_ROOT="${THESIS_SOURCE_ROOT:?Set the reviewed isolated source snapshot}"
readonly WORK_ROOT="${THESIS_WORK_ROOT:?Set the reviewed immutable run plan}"
readonly JOB="${SOURCE_ROOT}/scripts/successor/fusion_${mode}.job"
test -f "${JOB}"
test -f "${WORK_ROOT}/PLAN.json"
test ! -e "${WORK_ROOT}/submission.txt"
python3 - "$WORK_ROOT/PLAN.json" "$mode" "$count" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as handle:
    plan = json.load(handle)["plan"]
if plan["mode"] != sys.argv[2] or len(plan["cases"]) != int(sys.argv[3]):
    raise SystemExit("Plan mode or case count does not match the requested fusion array")
PYTHON
prepare=$(sbatch --parsable --time=00:10:00 --export=ALL,FUSION_STAGE=prepare "${JOB}")
printf 'prepare=%s\n' "${prepare}" >> "${WORK_ROOT}/submission.txt"
workers=$(sbatch --parsable --dependency="afterok:${prepare}" --array="0-$((count - 1))%$concurrency" --export=ALL,FUSION_STAGE=worker "${JOB}")
printf 'workers=%s\n' "${workers}" >> "${WORK_ROOT}/submission.txt"
aggregate=$(sbatch --parsable --time=00:10:00 --dependency="afterok:${workers}" --export=ALL,FUSION_STAGE=aggregate "${JOB}")
printf 'aggregate=%s\n' "${aggregate}" >> "${WORK_ROOT}/submission.txt"
cat "${WORK_ROOT}/submission.txt"
