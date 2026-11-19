#!/bin/bash
# Run from a Snellius login node after the held-out input has been staged.
set -euo pipefail
umask 077
readonly base="${THESIS_RUN_ROOT:?Select a fresh held-out run root in shared scratch}"
case "$(realpath "$base")" in /gpfs/scratch1/shared/*) ;; *) exit 2 ;; esac
: "${THESIS_SOURCE_ROOT:?}" "${THESIS_DATASET_ROOT:?}" "${THESIS_RELEASE:?}" "${THESIS_RELEASE_SHA256:?}"
test -d "$THESIS_DATASET_ROOT/test"
test -f "$THESIS_DATASET_ROOT/label_new/test.json"
printf '%s  %s\n' "$THESIS_RELEASE_SHA256" "$THESIS_RELEASE" | sha256sum -c -
export THESIS_DERIVED_ROOT="$base/derived" THESIS_FRAME_MANIFEST="$base/frames.jsonl"
export THESIS_CACHE_ROOT="$base/caches"
mkdir "$base/logs"
declare -a common=(--parsable --account=gisr139746 --ntasks=1 --cpus-per-task=8 --mem=24G
                   --output="$base/logs/%x_%A_%a.out")
declare -a cpu=(--partition=rome)
declare -a gpu=(--partition=gpu_a100 --gpus=1)
readonly wrapper='bash "$THESIS_SOURCE_ROOT/scripts/successor/heldout_cache.job"'
prepare=$(sbatch "${common[@]}" "${cpu[@]}" --job-name=heldout_prepare --time=02:00:00 \
    --export=ALL,THESIS_CACHE_STAGE=prepare --wrap="$wrapper")
printf 'prepare=%s\n' "$prepare" | tee "$base/submission.txt"
clean=$(sbatch "${common[@]}" "${gpu[@]}" --job-name=heldout_clean --time=02:00:00 \
    --dependency="afterok:$prepare" --export=ALL,THESIS_CACHE_STAGE=extract --wrap="$wrapper")
printf 'clean=%s\n' "$clean" | tee -a "$base/submission.txt"
corruptions=$(sbatch "${common[@]}" "${gpu[@]}" --job-name=heldout_corrupt --time=02:00:00 \
    --array=1-30%2 --dependency="afterok:$clean" --export=ALL,THESIS_CACHE_STAGE=extract --wrap="$wrapper")
printf 'corruptions=%s\n' "$corruptions" | tee -a "$base/submission.txt"
dropouts=$(sbatch "${common[@]}" "${cpu[@]}" --job-name=heldout_dropout --time=00:45:00 \
    --array=31-32 --dependency="afterok:$clean" --export=ALL,THESIS_CACHE_STAGE=extract --wrap="$wrapper")
printf 'dropouts=%s\n' "$dropouts" | tee -a "$base/submission.txt"
verify=$(sbatch "${common[@]}" "${cpu[@]}" --job-name=heldout_verify --time=01:00:00 \
    --dependency="afterok:$corruptions:$dropouts" --export=ALL,THESIS_CACHE_STAGE=verify --wrap="$wrapper")
printf 'verify=%s\n' "$verify" | tee -a "$base/submission.txt"
