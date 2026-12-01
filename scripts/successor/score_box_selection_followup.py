#!/usr/bin/env python3
"""Evaluate frozen selectors on test caches and diagnose validation thermal blur."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.successor.score_box_selection_full import compact_summary, load_models, load_plan, score
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.jobs import task_lock, verify_files
from src.thesis_experiments.provenance import sha256_file


def records_for_run(test_cache, validation_cache):
    """Enumerate clean and corrupted test tasks plus five validation blur diagnostics."""
    frozen, validated, corruptions, validation = load_plan()
    test = read_json(ROOT / "test-cache-evidence.json")
    if (read_json(test_cache / "VERIFIED.json") != test or test["split"] != "test"
            or set(test["conditions"]) != {"clean", "rgb_dropout", "thermal_dropout", *corruptions}):
        raise ValueError("Test cache verification differs from the frozen evidence")
    if read_json(validation_cache / "FULL_VALIDATION_VERIFIED.json") != validated:
        raise ValueError("Validation cache verification differs from the frozen evidence")
    records = [("test", test_cache, name, test["pairs"], test["conditions"][name])
               for name in ["clean", *corruptions]]
    records += [("val", validation_cache, name, validation[name]["rows"], validation[name]["completion_sha256"])
                for name in corruptions if name.startswith("thermal_gaussian_blur_")]
    return frozen, records


def check_completion(cache, name, expected):
    """Check the on-disk condition cache against its recorded completion hash."""
    if sha256_file(cache / name / "COMPLETED.json") != expected:
        raise ValueError(f"Cache completion marker changed for {name}")


def worker(record, output, frozen, plan_id):
    """Score a frozen condition and cross-check repeated validation blur scores."""
    split, cache, name, count, expected = record
    folder = output / split / name
    folder.mkdir(parents=True, exist_ok=True)
    with task_lock(folder / ".lock", plan_id):
        marker = folder / "COMPLETED.json"
        if marker.exists():
            previous = read_json(marker)
            if previous["plan_id"] != plan_id:
                raise ValueError("Existing result belongs to a different plan")
            verify_files(folder, previous)
            return
        check_completion(cache, name, expected)
        rows = list(iter_cache(cache / name, expected_split=split))
        if len(rows) != count or {row["condition"] for row in rows} != {name}:
            raise ValueError(f"Unexpected coverage for {split}/{name}")
        report = score(
            rows, frozen, load_models(frozen), heldout=split == "test",
            diagnose=split == "val" or name.startswith("thermal_gaussian_blur_"),
        )
        if split == "val":
            reference = read_json(ROOT / "validation-summary.json")["per_condition"][name]["methods"]
            for method, result in report["methods"].items():
                np.testing.assert_allclose(result["edtc"], reference[method]["edtc"], atol=1e-12, rtol=0)
        report.update(split=split, condition=name, plan_id=plan_id, cache_completion_sha256=expected)
        path = folder / "report.json"
        atomic_write_json(path, report)
        atomic_write_json(marker, {"plan_id": plan_id, "files": {"report.json": sha256_file(path)}})
        print(f"{split}/{name}: scored {count:,} pairs", flush=True)


def aggregate(records, output, plan_id):
    """Pool the test sequences and retain the directional switch counts for each blur condition."""
    reports = {"test": {}, "val": {}}
    for split, _, name, count, expected in records:
        folder = output / split / name
        marker = read_json(folder / "COMPLETED.json")
        verify_files(folder, marker)
        report = read_json(folder / "report.json")
        if (marker["plan_id"] != plan_id or report["plan_id"] != plan_id or report["split"] != split
                or report["condition"] != name or report["pairs"] != count
                or report["cache_completion_sha256"] != expected):
            raise ValueError(f"Incompatible completed result for {split}/{name}")
        reports[split][name] = report
    test = reports["test"].copy()
    clean = test.pop("clean")
    if any(report["sequence_ids"] != clean["sequence_ids"] for report in test.values()):
        raise ValueError("Test conditions differ in sequence membership")
    families = defaultdict(dict)
    for name, report in test.items():
        families[name.rsplit("_s", 1)[0]][name] = report
    summary = {
        "plan_id": plan_id, "test_accessed": True, "training_performed": False,
        "test_clean": compact_summary({"clean": clean}), "test_30_corruptions": compact_summary(test),
        "test_by_family": {name: compact_summary(group) for name, group in families.items()},
        "thermal_blur_diagnostic": {
            split: {name: report["vqc_switches_vs_mlp"] for name, report in conditions.items()
                    if "vqc_switches_vs_mlp" in report}
            for split, conditions in reports.items()
        },
        "test_conditions": {name: {key: value for key, value in report.items()
                                   if key not in {"sequence_ids", "sequence_scores"}}
                            for name, report in reports["test"].items()},
    }
    path = output / "summary.json"
    atomic_write_json(path, summary)
    atomic_write_json(output / "COMPLETED.json", {"plan_id": plan_id, "files": {"summary.json": sha256_file(path)}})
    print(f"Verified {len(reports['test'])} test conditions and {len(reports['val'])} validation diagnostics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "worker", "aggregate"))
    parser.add_argument("--test-cache", type=Path, required=True)
    parser.add_argument("--validation-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    frozen, records = records_for_run(args.test_cache, args.validation_cache)
    plan_id = sha256_file(ROOT / "PLAN.json")
    if args.stage == "preflight":
        for _, cache, name, _, expected in records:
            check_completion(cache, name, expected)
        print(f"Verified {len(records)} cache completion markers", flush=True)
    elif args.stage == "worker":
        if args.index is None or not 0 <= args.index < len(records):
            parser.error("worker requires an array index in the plan's range")
        worker(records[args.index], args.output, frozen, plan_id)
    else:
        aggregate(records, args.output, plan_id)


if __name__ == "__main__":
    main()
