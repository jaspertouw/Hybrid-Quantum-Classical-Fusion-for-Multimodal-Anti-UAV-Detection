"""Aggregate completed main-experiment conditions with paired sequence resampling."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from threadpoolctl import threadpool_limits

from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.jobs import verify_files

METRICS = {"better_box_accuracy": ("correct", "informative"), "two_box_mean_iou": ("two_box_iou", "both"),
           "brier": ("squared_error", "informative"), "all_present_mean_iou": ("present_iou", "present"),
           "sequence_mean_edtc": ("edtc", None)}
FAMILIES = {"spatial_rule": ["spatial_rule"], "svm": ["svm_11"],
            **{name: [f"{name}_{s}" for s in (11, 22, 33)] for name in ("mlp", "vqc", "forest")}}


def summarize(reports, indices=None, *, families=FAMILIES, include_fits=False):
    """Use the same sequence draws for all methods, conditions and fitted seeds."""
    sequences = reports[0]["sequences"]
    if any(r["sequences"] != sequences for r in reports):
        raise ValueError("Mismatched sequences")
    idx = np.arange(len(sequences)) if indices is None else np.asarray(indices)
    if not len(idx):
        return {"sequences": 0}
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(len(idx), np.full(len(idx), 1/len(idx)), size=2000)
    weights = np.vstack([np.ones(len(idx)), weights])
    result = {"sequences": len(idx), "conditions": len(reports), "metrics": {}, "support": {}}
    for key in reports[0]["support"]:
        result["support"][key] = int(sum(np.array(r["support"][key])[idx].sum() for r in reports))
    for metric, (numerator, denominator) in METRICS.items():
        by_method = {}
        fit_estimates = {}
        for family, members in families.items():
            if family == "spatial_rule" and metric == "brier":
                continue
            numerators = [np.mean([r["methods"][m][numerator] for m in members], axis=0)[idx] for r in reports]
            denominators = [np.ones(len(idx)) if denominator is None else np.asarray(r["support"][denominator])[idx]
                            for r in reports]
            a, b = weights @ np.array(numerators).T, weights @ np.array(denominators).T
            valid = b[0] > 0
            if include_fits:
                for member in members:
                    totals = np.array([np.sum(np.asarray(r["methods"][member][numerator])[idx])
                                       for r in reports])
                    fit_estimates[member] = float((totals[valid] / b[0, valid]).mean()) if valid.any() else None
            values = np.divide(a[:, valid], b[:, valid], out=np.full_like(a[:, valid], np.nan),
                               where=b[:, valid] > 0)
            by_method[family] = values.mean(axis=1) if valid.any() else np.full(len(weights), np.nan)
        estimates = {m: float(v[0]) if np.isfinite(v[0]) else None for m, v in by_method.items()}
        contrasts = {}
        for m, v in by_method.items():
            if m == "vqc":
                continue
            diff = by_method["vqc"] - v
            finite = diff[1:][np.isfinite(diff[1:])]
            contrasts[m] = {"difference": float(diff[0]) if np.isfinite(diff[0]) else None,
                            "ci95": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None,
                            "undefined_replicates": 2000-len(finite)}
        result["metrics"][metric] = {"means": estimates, "vqc_minus": contrasts, "conditions": int(valid.sum())}
        if include_fits:
            result["metrics"][metric]["per_fit"] = fit_estimates
    return result


def aggregate(plan_path, output):
    groups = defaultdict(dict)
    for task in read_json(plan_path):
        folder = output / task["split"] / task["condition"]
        marker = read_json(folder / "COMPLETED.json")
        verify_files(folder, marker)
        report = read_json(folder / "report.json")
        if (report["plan"] != marker["plan"] or report["plan"]["cache"] != task["hash"]
                or report["plan"]["condition"] != task["condition"] or report["plan"]["split"] != task["split"]
                or sum(report["support"]["frames"]) != task["rows"]):
            raise ValueError(f"Invalid condition report in {folder}")
        groups[task["split"]][task["condition"]] = report
    summary = {}
    for split, reports in groups.items():
        clean = reports["clean"]
        corrupt = {k:v for k,v in reports.items() if k != "clean"}
        families = sorted({k.rsplit("_s", 1)[0] for k in corrupt})
        if len(reports) != 31 or len(families) != 6:
            raise ValueError(f"Incomplete conditions for {split}")
        summary[split] = {"per_condition": {k:summarize([v]) for k,v in reports.items()},
                          "corruption_mean": summarize(list(corrupt.values())),
                          "families": {f:summarize([v for k,v in corrupt.items()
                                                    if k.rsplit("_s",1)[0] == f]) for f in families}}
        if split == "val":
            summary[split]["natural_tags"] = {tag:summarize([clean], [i for i,s in enumerate(clean["sequences"])
                                                 if tag in clean["attributes"][s]]) for tag in ("LI","OC","FM","TC")}
    atomic_write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        aggregate(args.plan, args.output)
