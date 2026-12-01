#!/usr/bin/env python3
"""Apply the frozen simulated-noise protocol to one verified test condition."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from scripts.successor.rehearse_frozen_evaluation import load_fit
from scripts.successor.score_heldout_condition import load_verified_condition
from src.thesis_experiments.circuit_noise import noisy_quantum_features
from src.thesis_experiments.features import transform_features
from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.metrics import evaluate, evaluation_data
from src.thesis_experiments.neural_fusion import evidential_output
from src.thesis_experiments.provenance import sha256_file

CONDITIONS = ("clean", "rgb_gaussian_noise_s3", "thermal_gaussian_noise_s3")


def sample(rows, cap):
    """Allocate the capped noise-study sample proportionally across sequences."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["sequence"]].append(row)
    fractions = {s: Fraction(len(group) * min(cap, len(rows)), len(rows))
                 for s, group in groups.items()}
    counts = {s: int(n) for s, n in fractions.items()}
    order = sorted(groups, key=lambda s: (counts[s] - fractions[s], s))
    for s in order[:min(cap, len(rows)) - sum(counts.values())]:
        counts[s] += 1
    chosen = []
    for sequence, group in groups.items():
        rank = sorted(group, key=lambda row: hashlib.sha256(
            f"heldout-circuit-noise:11:{row['key']}".encode()).digest())
        chosen.extend(rank[:counts[sequence]])
    return sorted(chosen, key=lambda row: row["key"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    release_dir = (a.run / "release").resolve()
    manifest, rows, prepared, _, grid, provenance = load_verified_condition(
        release_dir, a.release_sha256, a.run / "caches", a.condition)
    with (ROOT / "experiments/protocol/v1.json").open() as handle:
        protocol = json.load(handle)
    settings = protocol["vqc_ablations"]
    selected = sample(rows, settings["test_noise_pair_cap"])
    keys = [row["key"] for row in selected]
    sample_path = a.output.with_suffix(".sample.json")
    atomic_write_json(sample_path, {"seed": 11, "keys": keys})
    features = torch.from_numpy(transform_features(selected, prepared, heldout=True)[1])
    data = evaluation_data(selected, heldout=True)
    torch.set_num_threads(2)
    result = {}
    for fit in manifest["models"]:
        if fit["case"]["kind"] != "vqc":
            continue
        model = load_fit(fit, release_dir, grid)
        seed = fit["case"]["seed"]
        result[seed] = {}
        with torch.no_grad():
            for rate in settings["depolarizing_noise"]:
                values = torch.cat([noisy_quantum_features(model, chunk, rate) for chunk in features.split(128)])
                if rate == 0:
                    torch.testing.assert_close(values, model.quantum_features(features), atol=1e-12, rtol=0)
                p, u = evidential_output(torch.nn.functional.softplus(model.head(values)))
                result[seed][str(rate)] = evaluate(data, p.numpy(), u.numpy(), threshold=fit["threshold"])
        print(a.condition, seed, "complete", flush=True)
    if set(result) != set(protocol["training"]["final_seeds"]):
        raise ValueError("Incorrect fitted seed coverage")
    atomic_write_json(a.output, {**provenance, "models": result, "pairs": len(keys),
                                 "present": int(data["label"].sum()), "sequences": len(data["sequences"]),
                                 "sample_sha256": sha256_file(sample_path)})


if __name__ == "__main__":
    main()
