#!/usr/bin/env python3
"""Run matched sensitivity and hardware-noise diagnostics on clean validation."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.func import functional_call, jacrev, vmap

from scripts.successor.evaluate_full_robustness import verified_run
from src.thesis_experiments.circuit_noise import noisy_quantum_features
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.features import transform_features, validation_sample
from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.metrics import evaluation_data, evaluate
from src.thesis_experiments.neural_fusion import NeuralFusion, evidential_output
from src.thesis_experiments.provenance import sha256_file


class Probe(torch.nn.Module):
    """Expose four circuit measurements and both evidential outputs for differentiation."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        representation = self.model.quantum_features(features[None])
        probability, uncertainty = evidential_output(torch.nn.functional.softplus(self.model.head(representation)))
        return torch.cat((representation[0], probability, uncertainty))


def sensitivity(model, features):
    """Average squared derivatives over frames before taking the root for each input or angle."""
    probe = Probe(model)

    def outputs(x, angles):
        return functional_call(probe, {"model.angles": angles}, (x,))

    gradient = jacrev(outputs, argnums=(0, 1))
    squared = [torch.zeros(6, 8), torch.zeros((6, *model.angles.shape))]
    with torch.no_grad():
        for batch in features.split(64):
            gradients = vmap(gradient, in_dims=(0, None))(batch, model.angles)
            for stats, values in zip(squared, gradients):
                stats.add_(values.square().sum(dim=0))
    return {"outputs": ["Z0", "Z1", "Z2", "Z3", "p_uav", "uncertainty"],
            "rms_by_feature": (squared[0] / len(features)).sqrt().tolist(),
            "rms_by_angle": (squared[1] / len(features)).sqrt().tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = verified_run(args.run)
    torch.set_num_threads(2)
    protocol = json.loads((ROOT / "experiments/protocol/v1.json").read_text())["vqc_ablations"]
    metadata = json.loads((args.run / "caches/prepared/data.json").read_text())
    rows = list(iter_cache(args.cache))
    if {row["context_id"] for row in rows} != {metadata["input_context_ids"][1]}:
        raise ValueError("incorrect clean validation cache")
    subset = [rows[i] for i in validation_sample(rows, protocol["sensitivity_pair_cap"], seed=11)]
    args.output.mkdir(parents=True, exist_ok=False)
    sample = args.output / "sample.json"
    atomic_write_json(sample, {"seed": 11, "keys": [row["key"] for row in subset],
                              "clean_context_id": metadata["input_context_ids"][1]})
    data = evaluation_data(subset)
    features = {}
    for condition in ("clean", "rgb_dropout", "thermal_dropout"):
        sensor = condition.split("_")[0]
        inputs = subset if condition == "clean" else [
            {**row, "condition": condition, sensor: {"candidate": None}} for row in subset]
        features[condition] = torch.from_numpy(transform_features(inputs, metadata["features"])[1])
    report = {"scope": "Clean validation simulator diagnostic and input sensitivity",
              "frames": len(subset), "present": int(data["label"].sum()),
              "sequences": len(data["sequences"]), "sample_sha256": sha256_file(sample),
              "seed_run_sha256": sha256_file(args.run / "COMPLETED.json"),
              "noise_source_sha256": sha256_file(ROOT / "src/thesis_experiments/circuit_noise.py"),
              "diagnostics_source_sha256": sha256_file(Path(__file__)),
              "gate_order": "Ry/Rz encoding by qubit, Rx/Rz/Ry by qubit, ordered CNOTs. Pauli channel after every rotation and on both CNOT legs.",
              "seeds": {}}
    for case in plan["plan"]["cases"]:
        if case["kind"] != "vqc":
            continue
        folder = args.run / "models" / case["id"]
        marker = json.loads((folder / "COMPLETED.json").read_text())
        path = folder / marker["result"]
        saved = json.loads(path.read_text())
        selected = NeuralFusion.load(path.parent / "model.pt")
        torch.manual_seed(case["seed"])
        initial = NeuralFusion(**selected.config)
        seed_result = {"threshold": saved["selected_threshold"], "noise": {}, "sensitivity": {}}
        with torch.no_grad():
            for rate in protocol["depolarizing_noise"]:
                representation = torch.cat([noisy_quantum_features(selected, x, rate)
                                            for x in features["clean"].split(128)])
                if rate == 0:
                    torch.testing.assert_close(representation, selected.quantum_features(features["clean"]),
                                               atol=1e-12, rtol=0)
                p, u = evidential_output(torch.nn.functional.softplus(selected.head(representation)))
                seed_result["noise"][str(rate)] = evaluate(data, p.numpy(), u.numpy(),
                                                           threshold=saved["selected_threshold"])
        for stage, model in (("initialization", initial), ("selected", selected)):
            seed_result["sensitivity"][stage] = {name: sensitivity(model, x) for name, x in features.items()}
            model.config["reupload"] = False
            seed_result["sensitivity"][stage]["skip_later_encoding_same_weights"] = sensitivity(model, features["clean"])
        report["seeds"][str(case["seed"])] = seed_result
        print(f"Seed {case['seed']} complete", flush=True)
    atomic_write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
