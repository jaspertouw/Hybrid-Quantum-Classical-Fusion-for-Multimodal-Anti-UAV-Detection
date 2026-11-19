#!/usr/bin/env python3
"""Summarize verified subgroup reports and keep measured training costs separate."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.provenance import sha256_file


def read(path):
    return json.loads(path.read_text())


def summarize(root, reports, verified_path):
    final = read(root / "summary.json")
    verified = read(verified_path)
    if verified["release_sha256"] != final["release_sha256"]:
        raise ValueError("Incompatible main and supplemental runs")
    outputs = {}
    verified_hash = sha256_file(verified_path)
    for condition in final["conditions"]:
        file = reports / (condition + ".json")
        report = read(file)
        if (report["split"] != "test" or report["condition"] != condition
                or report["release_sha256"] != verified["release_sha256"]
                or report["cache_completion_sha256"] != verified["conditions"][condition]
                or report["verified_caches_sha256"] != verified_hash
                or report["conflict"]["all"]["rows"] != verified["pairs"]
                or len(report["metrics"]) != 28):
            raise ValueError(f"Unsupported supplement identity: {condition}")
        metrics = {}
        for group, support in report["subgroup_support"].items():
            entries = defaultdict(list)
            for item in report["metrics"].values():
                entries[item["kind"]].append(item["subgroups"][group] or {})
            models = {}
            for kind, rows in entries.items():
                values = {}
                for metric in ("edtc_sequence_mean", "brier", "ece", "balanced_accuracy"):
                    scores = [row[metric] for row in rows if row.get(metric) is not None]
                    values[metric] = {"mean": float(np.mean(scores)) if scores else None,
                                      "supported_seeds": len(scores), "total_seeds": len(rows)}
                models[kind] = values
            metrics[group] = {"support": support, "models": models}
        outputs[condition] = {"sha256": sha256_file(file), "subgroups": metrics,
                              "conflict": report["conflict"]}
    return {"release_sha256": verified["release_sha256"], "conditions": outputs,
            "inference_cost": read(reports / "clean.json")["cost"]}


def training_cost(verification_root, selection_path):
    result = {}
    for phase, name in (("neural_grid", "fusion-grid-results-v1"),
                        ("selected_fits", "fusion-seeds-results-v1"),
                        ("ablation_fits", "vqc-ablations-results-v1")):
        path = verification_root / name / "run/metrics/aggregate.json"
        raw = read(path)
        groups = defaultdict(list)
        for case in raw["cases"]:
            groups[case["case"]["kind"]].append(case["training"]["seconds"])
        result[phase] = {"sha256": sha256_file(path), "models": {
            kind: {"fits": len(seconds), "sum_training_seconds": sum(seconds),
                   "median_training_seconds": float(np.median(seconds))}
            for kind, seconds in groups.items()}}
    gate = [read(verification_root / f"final-validation-v1/gate/gate-{s}.json")["training"]["seconds"]
            for s in (11, 22, 33, 44, 55)]
    result["gate_fits"] = {"machine": "local", "seconds_per_seed": gate}
    selection = read(selection_path)
    result["classical_grid_and_loss_pilot"] = {"machine": "local", "combined_seconds": selection["seconds"],
                                             "sha256": sha256_file(selection_path)}
    return result


def uncertainty_comparisons(root, release_dir):
    """Average only corruption conditions with support for both models."""
    select = read(release_dir / "selection-draft.json")
    fits = defaultdict(dict)
    for fit in select["models"]:
        case = fit["case"]
        fits[case["kind"]][case["seed"]] = "main/" + case.get("id", f"gate-{case['seed']}")
    for method in select["reference_settings"]:
        fits[method][11] = f"reference/{method}"
    conditions = [c for c in select["conditions"] if "_s" in c]
    reports = {c: read(root / "scoring-results-v1" / f"{c}.json")["metrics"] for c in conditions}
    comparisons = {}
    for comparator in ("mlp", "svm", "forest", "abf", "dbf"):
        scores = {}
        signals = ["confidence"]
        if comparator in ("mlp", "abf", "dbf"):
            signals.append("evidential")
        for signal in signals:
            for target in ("presence", "localization/all_present", "localization/available_pre_acceptance",
                           "localization/accepted_present"):
                for metric in ("auroc", "auprc"):
                    def lookup(values):
                        if target == "presence":
                            ranking = values["presence_error_ranking"]
                        else:
                            ranking = values["localization_error_ranking"][target.split("/")[1]]
                        return ranking[signal][metric]

                    left, right, support = [], [], []
                    for condition, values in reports.items():
                        a = [lookup(values[key]) for key in fits["vqc"].values()]
                        b = [lookup(values[key]) for key in fits[comparator].values()]
                        if all(value is not None for value in a + b):
                            left.append(float(np.mean(a)))
                            right.append(float(np.mean(b)))
                            support.append(condition)
                    name = f"{target}/{signal}/{metric}"
                    scores[name] = {"conditions": support, "supported_conditions": len(support),
                                    "vqc": float(np.mean(left)) if support else None,
                                    "comparator": float(np.mean(right)) if support else None}
        comparisons[comparator] = scores
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("results", "reports", "verification", "selection", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.results, args.reports, args.verification)
    result["training_cost"] = training_cost(args.results.parent, args.selection)
    result["uncertainty_common_support"] = uncertainty_comparisons(args.results, args.release)
    atomic_write_json(args.output, result)
    print(f"Verified {len(result['conditions'])} supplemental reports")


if __name__ == "__main__":
    main()
