#!/usr/bin/env python3
"""Compute prespecified test subsets, conflict support and fusion costs."""
import argparse
from functools import partial
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import sklearn
import torch

from scripts.successor.rehearse_frozen_evaluation import load_fit
from scripts.successor.score_heldout_condition import load_verified_condition
from src.thesis_experiments.features import transform_features
from src.thesis_experiments.fusion import disagreement, predict_reference
from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.metrics import evaluate, evaluation_data

TAGS = ("LI", "OC", "FM", "TC")


def support_diagnostics(signals, mask):
    """Summarize disagreement signals on the selected frame population."""
    result = {"rows": int(mask.sum())}
    for name, values in signals.items():
        x = values[mask]
        result[name] = {"mean": float(x.mean()) if len(x) else None,
                        "max": float(x.max()) if len(x) else None,
                        "positive": int(np.count_nonzero(x))}
    return result


def describe_fit(model):
    """Record architecture-specific size and circuit counts for a frozen presence model."""
    if model.kind == "svm":
        return {"support_vectors": int(model.estimator[-1].support_.size)}
    if model.kind == "forest":
        nodes = [tree.tree_.node_count for tree in model.estimator.estimators_]
        return {"trees": len(nodes), "total_nodes": sum(nodes), "nodes_by_tree": nodes}
    result = {"trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    if model.kind == "vqc":
        c = model.config
        result.update({"qubits": 4, "depth": c["depth"],
                       "encoding_blocks": c["depth"] if c["reupload"] else 1,
                       "cnots": c["depth"] * {"ring": 4, "chain": 3, "none": 0}[c["layout"]],
                       "circuits_per_pair": 1, "training_gradient": "statevector autograd"})
    return result


def latency(predict):
    """Measure mean batch latency over 20 repetitions following three warm-up batches."""
    for _ in range(3):
        predict(128)
    before = time.perf_counter()
    for _ in range(20):
        predict(128)
    return (time.perf_counter() - before) / 20


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "caches", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--release-sha256", required=True)
    p.add_argument("--condition", required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest, rows, features, prevalence, grid, provenance = load_verified_condition(
        a.release, a.release_sha256, a.caches, a.condition)
    torch.set_num_threads(2)
    raw, norm, _ = transform_features(rows, features, heldout=True)
    signals = disagreement(rows)
    high = signals["belief_difference"] > manifest["high_disagreement"]["cutoff"]
    missing = signals["rgb_missing"] | signals["thermal_missing"]
    clean = a.condition == "clean"
    masks = {"high_disagreement": high, "other_disagreement": ~high}
    if clean:
        masks.update({tag: np.array([tag in row["attributes"] for row in rows]) for tag in TAGS})
    indices = {label: np.flatnonzero(mask) for label, mask in masks.items()}
    subsets = {label: [rows[i] for i in ix] for label, ix in indices.items()}
    data = {}
    counts = {}
    for label, selected in subsets.items():
        counts[label] = {"pairs": len(selected), "present": sum(r["paired_presence"] for r in selected),
                         "sequences": len({r["sequence"] for r in selected})}
        if selected:
            data[label] = {sensor: evaluation_data(selected, sensor=sensor, heldout=True)
                           for sensor in (None, "rgb", "thermal")}
    result, costs = {}, {}

    def add(label, kind, seed, predict, threshold, *, sensor=None, box_scores=True):
        probability, uncertainty = predict(len(rows))
        entry = {"kind": kind, "seed": seed, "subgroups": {}}
        for group, ix in indices.items():
            if len(ix):
                entry["subgroups"][group] = evaluate(
                    data[group][sensor], probability[ix],
                    None if uncertainty is None else uncertainty[ix], threshold=threshold, box_scores=box_scores)
            else:
                entry["subgroups"][group] = None
        result[label] = entry

    def fit_predict(model, inputs, n):
        return model.predict(inputs[:n])

    for fit in manifest["models"] + (manifest["ablation_models"] if clean else []):
        case = fit["case"]
        kind = case["kind"]
        label = ("ablation/" + case["id"]) if "variant" in case else "main/" + case.get("id", f"{kind}-{case['seed']}")
        model = load_fit(fit, a.release.resolve(), grid)
        predict = partial(fit_predict, model, norm if kind in ("mlp", "vqc") else raw)
        if "variant" not in case:
            add(label, kind, case["seed"], predict, fit["threshold"])
        if clean:
            costs[label] = {"kind": kind, "seed": case["seed"], **describe_fit(model),
                            "seconds_per_batch": latency(predict)}

    def reference_predict(method, exponent, n):
        return predict_reference(rows[:n], method, prevalence=prevalence, exponent=exponent)

    for name, settings in {**manifest["reference_settings"], "always_present": {"threshold": 0.5, "exponent": 1},
                           "prevalence": {"threshold": 0.5, "exponent": 1}}.items():
        predict = partial(reference_predict, name, settings["exponent"])
        add("reference/" + name, name, None, predict, settings["threshold"],
            sensor=name if name in ("rgb", "thermal") else None,
            box_scores=name not in ("always_present", "prevalence"))
        if clean:
            costs["reference/" + name] = {"kind": name, "seconds_per_batch": latency(predict)}
    report = {**provenance, "subgroup_support": counts, "metrics": result,
              "conflict": {name: support_diagnostics(signals, mask) for name, mask in
                           {"all": np.ones(len(rows), dtype=bool), "both_available": ~missing,
                            "any_missing": missing, "high_disagreement": high}.items()}}
    if clean:
        report["cost"] = {"batch_size": 128, "warmups": 3, "repetitions": 20, "threads": 2,
                          "hardware": platform.platform(), "torch": torch.__version__,
                          "numpy": np.__version__, "scikit_learn": sklearn.__version__, "models": costs}
    atomic_write_json(a.output, report)
    print(a.condition, len(rows), len(result), "supplement complete", flush=True)


if __name__ == "__main__":
    main()
