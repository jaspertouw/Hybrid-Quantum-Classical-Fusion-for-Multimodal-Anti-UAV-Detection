#!/bin/bash
# Run only from a new, checksum-verified bundle on Snellius.
set -euo pipefail
umask 077
phase=${1:?Use development or evaluation}
[[ "$phase" == development || "$phase" == evaluation ]]
bundle=$(pwd -P)
job="$bundle/scripts/successor/box_selection_tuning.job"
mkdir -p jobs logs timings
exec 8>jobs/submission.lock
flock -n 8

read -r fits val test < <(python3 - <<'PY'
import json
import math
from pathlib import Path
body = json.loads(Path("tuning-plan.json").read_text())["body"]
fit = sum(math.prod(len(v) for v in grid.values()) for grid in body["protocol"]["grids"].values())
print(fit, *(sum(task["split"] == split for task in body["conditions"]) for split in ("val", "test")))
PY
)

submit() {
    local name=$1
    shift
    local record="jobs/$name.jobid" id
    if [[ -s "$record" ]]; then
        read -r id < "$record"
    else
        id=$(sbatch --parsable --job-name="tuning_$name" --output="$bundle/logs/%x_%A_%a.out" "$@")
        id=${id%%;*}
        [[ "$id" =~ ^[0-9]+$ ]]
        printf '%s\n' "$id" > "$record.tmp"
        mv "$record.tmp" "$record"
    fi
    [[ "$id" =~ ^[0-9]+$ ]]
    printf '%s\n' "$id"
}

if [[ "$phase" == development ]]; then
    preflight=$(submit preflight --time=00:05:00 "$job" "$bundle" preflight)
    prepare=$(submit prepare --time=00:12:00 --dependency="afterok:$preflight" "$job" "$bundle" prepare)
    fit=$(submit fit --array="0-$((fits - 1))%8" --time=00:20:00 --dependency="afterok:$prepare" "$job" "$bundle" fit)
    validation=$(submit validation --array="0-$((val - 1))%6" --time=02:00:00 --dependency="afterok:$fit" \
        "$job" "$bundle" validation)
    freeze=$(submit freeze --time=00:15:00 --dependency="afterok:$validation" "$job" "$bundle" freeze)
    printf 'Development jobs: preflight=%s prepare=%s fit=%s validation=%s freeze=%s\n' \
        "$preflight" "$prepare" "$fit" "$validation" "$freeze"
else
    test -f selected/COMPLETED.json
    preflight=$(submit preflight_test --time=00:05:00 "$job" "$bundle" preflight-test)
    test_job=$(submit test --array="0-$((test - 1))%6" --time=00:45:00 --dependency="afterok:$preflight" \
        "$job" "$bundle" test)
    report=$(submit report --time=00:20:00 --dependency="afterok:$test_job" "$job" "$bundle" report)
    cpu=$(submit timings_cpu --time=00:15:00 "$job" "$bundle" timings)
    gpu=$(submit timings_gpu "$bundle/scripts/successor/box_selection_tuning_gpu.job" "$bundle")
    printf 'Evaluation jobs: preflight=%s scoring=%s report=%s timings_cpu=%s timings_gpu=%s\n' \
        "$preflight" "$test_job" "$report" "$cpu" "$gpu"
fi
