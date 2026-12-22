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
        id=$(sbatch --parsable --job-name="followup_$stage" --output="$bundle/logs/%x_%A_%a.out" "$@" "$bundle/$script" "$bundle" "$stage")
        id=${id%%;*}
        [[ "$id" =~ ^[0-9]+$ ]]
        printf '%s\n' "$id" > "$record.tmp"
        mv "$record.tmp" "$record"
    fi
    [[ "$id" =~ ^[0-9]+$ ]]
    printf '%s\n' "$id"
}

preflight=$(submit preflight-val followup.job --time=00:10:00)
fits=$(submit fit followup.job --array=0-5%6 --time=00:20:00 --dependency="afterok:$preflight")
validation=$(submit val followup.job --array=0-30%8 --time=00:35:00 --dependency="afterok:$fits")
freeze=$(submit freeze followup.job --time=00:10:00 --dependency="afterok:$validation")
heldout=$(submit preflight-test followup.job --time=00:08:00 --dependency="afterok:$freeze")
testing=$(submit test followup.job --array=0-30%8 --time=00:35:00 --dependency="afterok:$heldout")
report=$(submit report followup.job --time=00:30:00 --dependency="afterok:$testing")
timing=$(submit timing followup.job --time=00:20:00 --dependency="afterok:$freeze")
visual=$(submit visual visual_inputs.job --dependency="afterok:$report")
printf 'Preflight %s, fit %s, validation %s, freeze %s, test preflight %s, test %s, report %s, CPU timing %s, visual inputs %s\n' \
    "$preflight" "$fits" "$validation" "$freeze" "$heldout" "$testing" "$report" "$timing" "$visual"
