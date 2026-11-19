#!/usr/bin/env python3
"""Verify condition reports and aggregate the frozen held-out comparison."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.metrics import bootstrap_edtc
from src.thesis_experiments.provenance import sha256_file

METRICS = ("edtc_sequence_mean", "brier", "ece", "ap50", "map50_95",
           "balanced_accuracy", "specificity", "sensitivity")


def summarize_values(values):
    supported = [value for value in values if value is not None]
    return {"mean": float(np.mean(supported)) if supported else None,
            "seed_std": float(np.std(supported, ddof=1)) if len(supported) > 1 else None,
            "supported_seeds": len(supported), "total_seeds": len(values)}


def summarize(directory, release_dir, verification):
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text())
    release_hash = sha256_file(release_path)
    selection_path = release_dir / "selection-draft.json"
    if sha256_file(selection_path) != release["files"]["selection-draft.json"]:
        raise ValueError("Selection identity mismatch")
    selection = json.loads(selection_path.read_text())
    verified = json.loads(verification.read_text())
    conditions = selection["conditions"]
    if (verified["release_sha256"] != release_hash or verified["split"] != "test"
            or set(verified["conditions"]) != set(conditions)):
        raise ValueError("Wrong verified cache inventory")

    fits = {}
    for category, key in (("main", "models"), ("ablation", "ablation_models")):
        for entry in selection[key]:
            c = entry["case"]
            model_id = c.get("id", f"{c['kind']}-{c['seed']}")
            name = c["kind"] if category == "main" else "ablation/" + c["variant"]
            fits.setdefault(name, {})[c["seed"]] = (f"{category}/{model_id}", entry["threshold"])
    references = {k: v["threshold"] for k, v in selection["reference_settings"].items()}
    references.update({"always_present": None, "prevalence": None})
    for name, threshold in references.items():
        fits[name] = {11: (f"reference/{name}", threshold)}
    expected_entries = {entry for group in fits.values() for entry, _ in group.values()}

    reports, hashes = {}, {}
    for condition in conditions:
        path = directory / f"{condition}.json"
        record = json.loads(path.read_text())
        if (record["split"] != "test" or record["condition"] != condition or record["rows"] != verified["pairs"]
                or record["release_sha256"] != release_hash
                or record["cache_completion_sha256"] != verified["conditions"][condition]
                or record["verified_caches_sha256"] != sha256_file(verification)
                or set(record["metrics"]) != expected_entries):
            raise ValueError(f"Scoring report identity mismatch: {condition}")
        for group in fits.values():
            for entry, threshold in group.values():
                values = record["metrics"][entry]
                if threshold is not None and values["threshold"] != threshold:
                    raise ValueError(f"Threshold mismatch: {condition}/{entry}")
        reports[condition] = record
        hashes[condition] = sha256_file(path)

    corruptions = [c for c in conditions if "_s" in c]
    if len(corruptions) != 30:
        raise ValueError("Expected all 30 corruptions")

    def metrics(name, seed, condition):
        return reports[condition]["metrics"][fits[name][seed][0]]

    summaries, clean_deltas = {}, {}
    for name, group in sorted(fits.items()):
        segments = {}
        for segment, selected in [(c, [c]) for c in conditions] + [("corruption_mean", corruptions)]:
            segments[segment] = {}
            for metric in METRICS:
                seed_means = []
                supported = 0
                for seed in group:
                    values = [metrics(name, seed, condition).get(metric) for condition in selected]
                    valid = [v for v in values if v is not None]
                    supported += len(valid)
                    seed_means.append(float(np.mean(valid)) if valid else None)
                if supported:
                    segments[segment][metric] = {**summarize_values(seed_means),
                                                 "supported_seed_conditions": supported,
                                                 "total_seed_conditions": len(group) * len(selected)}
        summaries[name] = segments
        clean_deltas[name] = {}
        for condition in conditions:
            if condition == "clean":
                continue
            clean_deltas[name][condition] = {}
            for metric in METRICS:
                values = []
                for seed in group:
                    observed = metrics(name, seed, condition).get(metric)
                    clean = metrics(name, seed, "clean").get(metric)
                    values.append(observed - clean if observed is not None and clean is not None else None)
                clean_deltas[name][condition][metric] = summarize_values(values)

    comparisons = {}
    for other in ("mlp", "svm", "forest", "abf", "dbf"):
        comparisons[other] = {}
        for name, selected in (("clean", ["clean"]), ("corruption_mean", corruptions)):
            seeds = sorted(fits["vqc"])
            fixed = len(fits[other]) == 1
            left = {s: {c: metrics("vqc", s, c)["per_sequence_edtc"] for c in selected} for s in seeds}
            right = {s: {c: metrics(other, 11 if fixed else s, c)["per_sequence_edtc"]
                         for c in selected} for s in seeds}
            comparisons[other][name] = {**bootstrap_edtc(left, right, selected), "fixed_comparator": fixed}
    return {"scope": "held-out test", "release_sha256": release_hash, "report_sha256": hashes,
            "conditions": conditions, "pairs_per_condition": verified["pairs"],
            "model_summaries": summaries, "paired_clean_deltas": clean_deltas,
            "vqc_minus_baseline_edtc": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reports", "release", "verification", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    result = summarize(a.reports, a.release, a.verification)
    atomic_write_json(a.output, result)
    print(f"Verified and aggregated {len(result['conditions'])} reports")


if __name__ == "__main__":
    main()
