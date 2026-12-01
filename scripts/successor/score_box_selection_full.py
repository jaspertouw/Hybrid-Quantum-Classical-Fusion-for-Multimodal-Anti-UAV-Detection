#!/usr/bin/env python3
"""Score frozen box selectors on the 30 verified full validation corruptions."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.successor.evaluate_full_robustness import condition_ids
from src.thesis_experiments.box_selection import (
    MATCHED_SEEDS, NeuralBoxSelector, add_seed_means, compare_sequences, score_condition,
)
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.jobs import task_lock, verify_files
from src.thesis_experiments.neural_fusion import NeuralFusion
from src.thesis_experiments.provenance import sha256_file


FROZEN = ROOT / "frozen"
FULL_CACHE_MARKER = "FULL_VALIDATION_VERIFIED.json"
NON_CORRUPTIONS = {"clean", "rgb_dropout", "thermal_dropout"}


def load_plan():
    """Verify the bundle and check every corruption against the frozen clean validation cohort."""
    plan = read_json(ROOT / "PLAN.json")
    verify_files(ROOT, plan)
    frozen = read_json(FROZEN / "FROZEN.json")
    verify_files(FROZEN, frozen)
    evidence = read_json(ROOT / "cache-evidence.json")
    conditions = [name for name in condition_ids() if name not in NON_CORRUPTIONS]
    records = {entry["condition"]: entry for entry in evidence["conditions"]}
    if (len(evidence["conditions"]) != len(conditions) or set(records) != set(conditions)
            or evidence["clean_parent_context_id"] != frozen["clean_context"]
            or any(entry["rows"] != frozen["validation_pairs"] for entry in records.values())
            or evidence["rows"] != frozen["validation_pairs"] * len(conditions)):
        raise ValueError("Frozen cache evidence does not match the evaluation scope")
    return frozen, evidence, conditions, records


def load_models(frozen):
    """Restore the shared presence model and the six sensor-choice state dictionaries."""
    selectors = {}
    expected = [f"{kind}_{seed}" for seed in MATCHED_SEEDS for kind in ("mlp", "vqc")]
    if frozen["selectors"] != expected:
        raise ValueError("Unexpected frozen selector inventory")
    for name in expected:
        model = NeuralBoxSelector(name.split("_")[0])
        model.load_state_dict(torch.load(FROZEN / f"{name}.pt", map_location="cpu", weights_only=True))
        selectors[name] = model
    return NeuralFusion.load(FROZEN / "presence.pt"), selectors


def score(rows, frozen, models, *, heldout=False, diagnose=False):
    """Return condition metrics and aligned sequence scores for subsequent paired comparisons."""
    presence, selectors = models
    with threadpool_limits(limits=2):
        result, sequences, scores = score_condition(
            rows, frozen["features"], presence, frozen["presence_threshold"], selectors,
            heldout=heldout, diagnose=diagnose,
        )
    add_seed_means(result, scores)
    return {**result, "sequence_ids": sequences.tolist(),
            "sequence_scores": {name: values.tolist() for name, values in scores.items()}}


def compact_summary(reports):
    """Average conditions within each sequence before estimating paired intervals."""
    ordered = list(reports.values())
    sequences = ordered[0]["sequence_ids"]
    method_names = set(ordered[0]["sequence_scores"])
    if any(report["sequence_ids"] != sequences or set(report["sequence_scores"]) != method_names
           for report in ordered):
        raise ValueError("Conditions do not share sequence and selector membership")
    scores = {name: np.mean([report["sequence_scores"][name] for report in ordered], axis=0)
              for name in sorted(method_names)}
    return {
        "conditions": len(ordered),
        "edtc": {name: float(values.mean()) for name, values in scores.items()},
        "paired_sequence_comparisons": compare_sequences(sequences, scores, matched=True),
    }


def check_cache_index(cache, record):
    """Match this condition's cache to the completion hash bound into the plan."""
    path = cache / record["condition"] / "COMPLETED.json"
    if sha256_file(path) != record["completion_sha256"]:
        raise ValueError(f"Full validation completion marker differs for {record['condition']}")


def worker(cache, output, condition, record, frozen, plan_id):
    """Score one array task, or verify its existing result on a retry."""
    folder = output / "conditions" / condition
    folder.mkdir(parents=True, exist_ok=True)
    with task_lock(folder / ".lock", plan_id):
        marker_path = folder / "COMPLETED.json"
        if marker_path.exists():
            marker = read_json(marker_path)
            if marker["plan_id"] != plan_id:
                raise ValueError("Result belongs to a different frozen plan")
            verify_files(folder, marker)
            print(f"{condition}: verified existing result", flush=True)
            return
        check_cache_index(cache, record)
        rows = list(iter_cache(cache / condition, expected_split="val"))
        if len(rows) != record["rows"] or {row["condition"] for row in rows} != {condition}:
            raise ValueError("Unexpected validation row count or condition")
        report = score(rows, frozen, load_models(frozen))
        report.update(condition=condition, plan_id=plan_id, cache_completion_sha256=record["completion_sha256"])
        atomic_write_json(folder / "report.json", report)
        atomic_write_json(marker_path, {"plan_id": plan_id,
                                       "files": {"report.json": sha256_file(folder / "report.json")}})
        print(f"{condition}: scored {len(rows):,} validation pairs", flush=True)


def aggregate(output, records, conditions, plan_id):
    """Verify each condition's provenance before pooling by family, severity and overall."""
    reports = {}
    files = {}
    for condition in conditions:
        folder = output / "conditions" / condition
        marker = read_json(folder / "COMPLETED.json")
        verify_files(folder, marker)
        report = read_json(folder / "report.json")
        if (marker["plan_id"] != plan_id or report["plan_id"] != plan_id
                or report["condition"] != condition or report["pairs"] != records[condition]["rows"]
                or report["cache_completion_sha256"] != records[condition]["completion_sha256"]):
            raise ValueError(f"Incompatible completed result: {condition}")
        reports[condition] = report
        for name in ("COMPLETED.json", "report.json"):
            files[f"conditions/{condition}/{name}"] = sha256_file(folder / name)

    families = defaultdict(dict)
    severities = defaultdict(dict)
    for condition, report in reports.items():
        family, severity = condition.rsplit("_s", 1)
        families[family][condition] = report
        severities[severity][condition] = report
    atomic_write_json(output / "summary.json", {
        "plan_id": plan_id, "test_accessed": False, "training_performed": False,
        "overall": compact_summary(reports),
        "by_family": {name: compact_summary(group) for name, group in families.items()},
        "by_severity": {name: compact_summary(group) for name, group in severities.items()},
        "per_condition": {name: {key: value for key, value in report.items()
                                 if key not in {"sequence_ids", "sequence_scores"}}
                          for name, report in reports.items()},
    })
    files["summary.json"] = sha256_file(output / "summary.json")
    atomic_write_json(output / "COMPLETED.json", {"plan_id": plan_id, "files": files})
    print(f"Verified and aggregated {len(reports)} conditions", flush=True)


def rehearse(cache, output, frozen, conditions):
    """Replay clean validation and the smaller corruption pilot against the frozen pilot report."""
    models = load_models(frozen)
    pilot = read_json(FROZEN / "pilot.json")
    rows = list(iter_cache(cache / "clean/val", expected_split="val"))
    clean = score(rows, frozen, models)
    if clean["methods"] != pilot["clean_validation"]["methods"] or clean["reported"] != pilot["clean_validation"]["reported"]:
        raise ValueError("Reloaded checkpoints did not exactly reproduce clean validation")
    del rows
    grouped = defaultdict(list)
    for row in iter_cache(cache / "pilot/val_3_per_sequence", expected_split="val"):
        grouped[row["condition"]].append(row)
    reports = {}
    for name, rows in grouped.items():
        report = score(rows, frozen, models)
        reference = pilot["corruption_pilot"]["conditions"][name]
        if report["methods"] != reference["methods"] or report["reported"] != reference["reported"]:
            raise ValueError(f"Reloaded checkpoints did not exactly reproduce {name}")
        if name in conditions:
            reports[name] = report
    summary = compact_summary({name: reports[name] for name in sorted(conditions)})
    if summary != pilot["corruption_pilot"]["summary"]:
        raise ValueError("Rehearsal did not reproduce the paired corruption summary")
    atomic_write_json(output / "rehearsal.json", {"clean_pairs": clean["pairs"],
                      "pilot_conditions": len(grouped), "summary": summary, "exact_reproduction": True})
    print(f"Reproduced {clean['pairs']:,} clean pairs and all {len(grouped)} local pilot conditions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "worker", "aggregate", "rehearse"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    frozen, evidence, conditions, records = load_plan()
    torch.set_num_threads(2)
    plan_id = sha256_file(ROOT / "PLAN.json")
    if args.stage == "rehearse":
        rehearse(args.cache, args.output, frozen, conditions)
        return
    if read_json(args.cache / FULL_CACHE_MARKER) != evidence:
        raise ValueError("Remote cache verification differs from the downloaded frozen evidence")
    if args.stage == "preflight":
        for record in records.values():
            check_cache_index(args.cache, record)
        print(f"Verified plan {plan_id} and {len(conditions)} cache completion markers", flush=True)
    elif args.stage == "worker":
        if args.index is None or not 0 <= args.index < len(conditions):
            parser.error("worker requires an array index in the plan's condition range")
        name = conditions[args.index]
        worker(args.cache, args.output, name, records[name], frozen, plan_id)
    else:
        aggregate(args.output, records, conditions, plan_id)


if __name__ == "__main__":
    main()
