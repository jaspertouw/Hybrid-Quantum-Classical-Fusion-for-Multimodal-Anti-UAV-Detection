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
    local stage=$1 id record
    shift
    record="jobs/$stage.jobid"
    if [[ -s "$record" ]]; then
        read -r id < "$record"
    else
        id=$(sbatch --parsable --job-name="subsets_$stage" --output="$bundle/logs/%x_%A_%a.out" \
            "$@" "$bundle/feature_subsets.job" "$bundle" "$stage")
        id=${id%%;*}
        [[ "$id" =~ ^[0-9]+$ ]]
        printf '%s\n' "$id" > "$record.tmp"
        mv "$record.tmp" "$record"
    fi
    [[ "$id" =~ ^[0-9]+$ ]]
    printf '%s\n' "$id"
}

preflight=$(submit preflight-val --time=00:05:00)
fits=$(submit fit --array=0-27%8 --time=00:15:00 --dependency="afterok:$preflight")
validation=$(submit val --array=0-30%6 --time=00:35:00 --dependency="afterok:$fits")
freeze=$(submit freeze --time=00:10:00 --dependency="afterok:$validation")
heldout=$(submit preflight-test --time=00:05:00 --dependency="afterok:$freeze")
testing=$(submit test --array=0-30%6 --time=00:25:00 --dependency="afterok:$heldout")
report=$(submit report --time=00:15:00 --dependency="afterok:$testing")
printf 'Preflight %s, fit %s, validation %s, freeze %s, test preflight %s, test %s, report %s\n' \
    "$preflight" "$fits" "$validation" "$freeze" "$heldout" "$testing" "$report"
