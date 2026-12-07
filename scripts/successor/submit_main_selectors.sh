#!/bin/bash
# Submit from the staged Snellius bundle after its clean-validation benchmark.
set -euo pipefail
umask 077
bundle="$(pwd -P)"
read -r benchmark < benchmark.jobid
python3 - <<'PY'
import hashlib
import json
from pathlib import Path
folder = Path("run/val/clean")
marker = json.loads((folder / "COMPLETED.json").read_text())
for name, expected in marker["files"].items():
    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Corrupt benchmark output: {name}")
report = json.loads((folder / "report.json").read_text())
fit = json.loads(Path("models/fit.json").read_text())
support = report["support"]
if sum(support["frames"]) != 61999 or sum(support["informative"]) != fit["validation_pairs_with_distinct_iou"]:
    raise ValueError("Benchmark coverage mismatch")
for kind in ("svm", "forest"):
    accuracy = sum(report["methods"][kind+"_11"]["correct"])/sum(support["informative"])
    expected = max(t["accuracy"] for t in fit["trials"][kind])
    if abs(accuracy - expected) > 1e-12:
        raise ValueError(f"Benchmark validation accuracy mismatch: {kind}")
print(f"Verified {int(sum(support['both']))} two-box decisions in {report['seconds']:.1f} scoring seconds.")
PY
# Record each accepted job ID before the next submission. Resume after an interruption.
job=scripts/successor/main_box_selection.job
if [[ ! -s workers.jobid ]]; then
    sbatch --parsable --dependency="afterok:$benchmark" --array=1-61%4 --output=logs/%x_%A_%a.out \
        "$job" "$bundle" worker > workers.jobid
fi
read -r workers < workers.jobid
if [[ ! -s aggregate.jobid ]]; then
    sbatch --parsable --dependency="afterok:$workers" --output=logs/%x_%j.out \
        "$job" "$bundle" aggregate > aggregate.jobid
fi
cat workers.jobid aggregate.jobid
