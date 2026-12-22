#!/bin/bash
set -euo pipefail
umask 077
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$bundle"
sha256sum --quiet -c checksums.txt
mkdir -p jobs logs
exec 8>jobs/submission.lock
flock -n 8

submit() {
    local stage=$1 script=$2 id record
    shift 2
    record="jobs/$stage.jobid"
    if [[ -s "$record" ]]; then
        read -r id < "$record"
    else
        id=$(sbatch --parsable --job-name="joint_$stage" --output="$bundle/logs/%x_%A_%a.out" "$@" "$bundle/$script" "$bundle" "$stage")
        id=${id%%;*}
        [[ "$id" =~ ^[0-9]+$ ]]
        printf '%s\n' "$id" > "$record.tmp"
        mv "$record.tmp" "$record"
    fi
    [[ "$id" =~ ^[0-9]+$ ]]
    printf '%s\n' "$id"
}

preflight=$(submit preflight-val joint_cpu.job --time=00:10:00)
fits=$(submit fit joint_cpu.job --array=0-111%12 --time=00:20:00 --dependency="afterok:$preflight")
validation=$(submit val joint_cpu.job --array=0-123%12 --time=00:50:00 --dependency="afterok:$fits")
freeze=$(submit freeze joint_cpu.job --time=00:15:00 --dependency="afterok:$validation")
heldout=$(submit preflight-test joint_cpu.job --time=00:08:00 --dependency="afterok:$freeze")
testing=$(submit test joint_cpu.job --array=0-30%8 --time=00:40:00 --dependency="afterok:$heldout")
report=$(submit report joint_cpu.job --time=00:25:00 --dependency="afterok:$testing")
cpu=$(submit timing joint_cpu.job --time=00:20:00 --dependency="afterok:$freeze")
gpu=$(submit a100 joint_gpu.job --dependency="afterok:$freeze")
printf 'Preflight %s, fit %s, validation %s, freeze %s, test preflight %s, test %s, report %s, CPU timing %s, A100 timing %s\n' \
    "$preflight" "$fits" "$validation" "$freeze" "$heldout" "$testing" "$report" "$cpu" "$gpu"
