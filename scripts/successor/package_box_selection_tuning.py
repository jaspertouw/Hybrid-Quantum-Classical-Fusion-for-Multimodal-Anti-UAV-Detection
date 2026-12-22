"""Build the versioned Snellius tuning bundle without uploading or submitting it."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import shutil
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.validate_protocol import load_protocol, validate_dataset
from src.thesis_experiments.detector_cache import digest
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.provenance import sha256_file

PROTOCOL = "experiments/protocol/box_selection_tuning_v1.json"
SUCCESSOR = (
    "box_selection_tuning.py", "box_selection_tuning.job", "box_selection_tuning_gpu.job", "box_selection_tuning.md",
    "submit_box_selection_tuning.sh", "run_box_selection_pilot.py", "rehearse_frozen_evaluation.py",
    "evaluate_full_robustness.py", "score_main_selectors.py", "summarize_main_selectors.py",
    "benchmark_box_selectors.py", "benchmark_box_pipeline.py", "build_detector_cache.py",
    "extract_validation_candidates.py",
)


def make_plan(original, cache, dataset, sources):
    """Use the verified earlier experiment to lock inputs, without reading test outputs."""
    dataset_protocol = load_protocol(ROOT / "experiments/protocol/v1.json")
    validate_dataset(dataset_protocol, dataset)
    membership = {s: sorted(path.name for path in (dataset / s).iterdir() if path.is_dir())
                  for s in ("train", "val", "test")}
    if any(set(a) & set(b) for a, b in combinations(membership.values(), 2)):
        raise ValueError("A sequence occurs in multiple splits")
    tasks = read_json(original / "plan.json")
    validation = {(t["condition"], t["rows"]) for t in tasks if t["split"] == "val"}
    testing = {(t["condition"], t["rows"]) for t in tasks if t["split"] == "test"}
    if (len(tasks) != 62 or len(validation) != 31 or len(testing) != 31
            or {condition for condition, _ in validation} != {condition for condition, _ in testing}
            or {rows for _, rows in validation} != {61999} or {rows for _, rows in testing} != {85374}):
        raise ValueError("Expected the complete original validation and test condition plan")
    remote_clean = next(Path(task["cache"]) for task in tasks if task["split"] == "val" and task["condition"] == "clean")
    train = cache / "clean/train"
    training_index = read_json(train / "COMPLETED.json")
    local_val = cache / "clean/val/COMPLETED.json"
    old_val, = [task for task in tasks if task["split"] == "val" and task["condition"] == "clean"]
    if sha256_file(local_val) != old_val["hash"]:
        raise ValueError("Clean validation cache differs from the original run")
    old_fit = read_json(original / "models/fit.json")
    if training_index["rows"] != old_fit["sample"]["pairs"]:
        raise ValueError("Training cache coverage differs from the original run")
    clean = read_json(original / "snellius-summary.json")["val"]["per_condition"]["clean"]["metrics"]
    protocol = read_json(ROOT / PROTOCOL)
    baseline = {
        family: {"seeds": [11] if family == "svm" else protocol["seeds"],
                 "edtc": clean["sequence_mean_edtc"]["means"][family],
                 "accuracy": clean["better_box_accuracy"]["means"][family]}
        for family in protocol["grids"]
    }
    body = {
        "protocol": protocol, "sequences": membership, "conditions": tasks,
        "train": {"cache": str(remote_clean.with_name("train")), "hash": sha256_file(train / "COMPLETED.json"),
                  "rows": training_index["rows"], "condition": "clean", "split": "train"},
        "sample": old_fit["sample"], "features": old_fit["features"], "original_clean": baseline,
        "original_tolerance": 0.0002, "source_hashes": sources,
        "versions": {"numpy": "1.26.4", "sklearn": "1.5.2", "torch": "2.4.1"},
    }
    return {"body": body, "id": digest(body)}


def package(output, original, cache, dataset):
    output.mkdir(parents=True, exist_ok=False)
    bundle = output / "bundle"
    paths = [ROOT / PROTOCOL, ROOT / "experiments/protocol/corruptions_v1.json", ROOT / "src/__init__.py",
             *sorted((ROOT / "src/thesis_experiments").glob("*.py")),
             *(ROOT / "scripts/successor" / name for name in SUCCESSOR)]
    sources = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = bundle / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        sources[str(relative)] = sha256_file(target)
    plan = make_plan(original, cache, dataset, sources)
    atomic_write_json(bundle / "tuning-plan.json", plan)
    hashes = {**sources, "tuning-plan.json": sha256_file(bundle / "tuning-plan.json")}
    (bundle / "checksums.txt").write_text("".join(f"{h}  {p}\n" for p, h in sorted(hashes.items())))
    archive = output / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                stream.add(path, arcname=path.relative_to(bundle), recursive=False)
    (output / "bundle.tar.gz.sha256").write_text(f"{sha256_file(archive)}  {archive.name}\n")
    print(f"{archive}\nPlan ID: {plan['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original", type=Path, default=ROOT / "outputs/verification/box-selection-main-v1")
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/caches/v1")
    parser.add_argument("--dataset", type=Path, default=ROOT / "Anti-UAV-RGBT")
    package(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
