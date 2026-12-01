#!/usr/bin/env python3
"""Finish validation-only inputs for the final selection manifest."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.successor.evaluate_full_robustness import condition_ids, verified_run
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.fusion import disagreement
from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.jobs import inputs
from src.thesis_experiments.metrics import evaluate, select_threshold
from src.thesis_experiments.neural_fusion import NeuralFusion, train_neural
from src.thesis_experiments.provenance import sha256_file


def fit_gate(run, output):
    """Fit the presence gate for each seed and verify predictions after checkpoint reload."""
    plan = verified_run(run)
    arrays, data, prepared_id = inputs(run, plan)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads((ROOT / "experiments/protocol/v1.json").read_text())
    settings = protocol["training"]
    rate = json.loads((ROOT / "experiments/config/fusion_pilot.json").read_text())["learning_rate"]
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for seed in settings["final_seeds"]:
        torch.manual_seed(seed)
        gate = NeuralFusion("gate")
        training = train_neural(gate, arrays["train_raw"], arrays["train_labels"], arrays["validation_raw"], data,
                                epochs=settings["max_epochs"], patience=settings["early_stopping_patience"],
                                learning_rate=rate, seed=seed)
        probability, uncertainty = gate.predict(arrays["validation_raw"])
        threshold = select_threshold(data, probability)
        model = output / f"gate-{seed}.pt"
        gate.save(model)
        reloaded = NeuralFusion.load(model).predict(arrays["validation_raw"])
        np.testing.assert_array_equal(reloaded[0], probability)
        np.testing.assert_array_equal(reloaded[1], uncertainty)
        record = output / f"gate-{seed}.json"
        atomic_write_json(record, {"seed": seed, "training": training, "threshold": threshold,
                                   "reference": evaluate(data, probability, uncertainty),
                                   "selected_threshold": evaluate(data, probability, uncertainty, threshold=threshold)})
        files.update({p.name: sha256_file(p) for p in (model, record)})
        print("Gate seed", seed, "complete", flush=True)
    atomic_write_json(output / "COMPLETED.json", {"files": files, "shared_prepared_id": prepared_id,
                      "parent_run_sha256": sha256_file(run / "COMPLETED.json"),
                      "source_sha256": sha256_file(Path(__file__)), "test_accessed": False})


def disagreement_cutoff(cache, output):
    """Estimate the weighted upper-decile cutoff over verified validation corruptions."""
    condition_ids()
    verified_path = cache / "FULL_VALIDATION_VERIFIED.json"
    verified = json.loads(verified_path.read_text())
    records = {entry["condition"]: entry for entry in verified["conditions"]}
    expected = {name for name in condition_ids() if name not in ("clean", "rgb_dropout", "thermal_dropout")}
    if set(records) != expected:
        raise ValueError("incorrect verification coverage")
    vectors, weights = [], []
    counts = {}
    reference_keys = None
    for condition in sorted(expected):
        folder = cache / condition
        if sha256_file(folder / "COMPLETED.json") != records[condition]["completion_sha256"]:
            raise ValueError(f"verification mismatch: {condition}")
        rows = list(iter_cache(folder))
        if any(row["split"] != "val" or row["condition"] != condition for row in rows):
            raise ValueError("expected a single validation condition")
        keys = [row["key"] for row in rows]
        if reference_keys is None:
            reference_keys = keys
        if keys != reference_keys or len(rows) != records[condition]["rows"]:
            raise ValueError(f"unmatched validation pairs: {condition}")
        sequences, inverse, frames = np.unique([row["sequence"] for row in rows],
                                               return_inverse=True, return_counts=True)
        vectors.append(disagreement(rows)["belief_difference"])
        weights.append(1 / (len(expected) * len(sequences) * frames[inverse]))
        counts[condition] = {"rows": len(rows), "sequences": len(sequences)}
        print(condition, len(rows), flush=True)
    values = np.concatenate(vectors)
    mass = np.concatenate(weights)
    order = np.argsort(values, kind="stable")
    percentile = json.loads((ROOT / "experiments/protocol/v1.json").read_text())[
        "evaluation"]["high_disagreement_validation_weighted_percentile"]
    cdf = np.cumsum(mass[order])
    cutoff = float(values[order[np.searchsorted(cdf, (percentile / 100) * cdf[-1], side="left")]])
    atomic_write_json(output, {"cutoff": cutoff, "percentile": percentile,
                      "membership": "strictly greater than cutoff",
                      "weighting": "equal condition, equal sequence within condition, equal frame within sequence",
                      "weighted_fraction_above": float(np.sum(mass[values > cutoff]) / cdf[-1]),
                      "counts": counts, "verification_sha256": sha256_file(verified_path),
                      "source_sha256": sha256_file(Path(__file__)), "test_accessed": False})
    print("Cutoff:", cutoff, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    gate = commands.add_parser("gate")
    gate.add_argument("--run", type=Path, required=True)
    gate.add_argument("--output", type=Path, required=True)
    cutoff = commands.add_parser("cutoff")
    cutoff.add_argument("--cache", type=Path, required=True)
    cutoff.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "gate":
        fit_gate(args.run, args.output)
    else:
        disagreement_cutoff(args.cache, args.output)
