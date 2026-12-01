#!/usr/bin/env python3
"""Export a small set of frozen box-selector circuits for Quantum Inspire."""

import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.thesis_experiments.box_selection import NeuralBoxSelector
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.features import transform_features, validation_sample
from src.thesis_experiments.io import atomic_write_bytes, atomic_write_json, read_json
from src.thesis_experiments.jobs import verify_files
from src.thesis_experiments.metrics import acceptance_mask
from src.thesis_experiments.neural_fusion import CNOT_RING, NeuralFusion
from src.thesis_experiments.provenance import sha256_file


TUNA_CENTER = 2
TUNA_MAPPING = (2, 0, 1, 3)
TUNA17_MAPPING = (0, 1, 4, 2)
LAYOUTS = {"logical": (4, (0, 1, 2, 3)), "tuna5": (5, TUNA_MAPPING), "tuna17": (17, TUNA17_MAPPING)}


def cqasm(features, angles, *, target):
    """Encode both modalities and emit the trained ring using the target's physical wire order."""
    register_size, mapping = LAYOUTS[target]
    bit_count = 17 if target == "tuna17" else 4
    lines = ["version 3.0", f"qubit[{register_size}] q", f"bit[{bit_count}] b", f"init q[0:{register_size - 1}]"]
    for block in angles:
        for qubit, physical in enumerate(mapping):
            lines.append(f"Ry({math.pi / 4 + math.pi / 2 * features[qubit]:.17f}) q[{physical}]")
            lines.append(f"Rz({math.pi * features[qubit + 4]:.17f}) q[{physical}]")
        for physical, parameters in zip(mapping, block):
            for axis, angle in zip(("x", "z", "y"), parameters):
                lines.append(f"R{axis}({angle:.17f}) q[{physical}]")
        for control, logical_target in CNOT_RING:
            source, destination = mapping[control], mapping[logical_target]
            if target == "tuna5" and TUNA_CENTER not in (source, destination):
                # Move the control to the center and restore the logical layout after the gate.
                lines.extend((f"SWAP q[{source}], q[{TUNA_CENTER}]",
                              f"CNOT q[{TUNA_CENTER}], q[{destination}]",
                              f"SWAP q[{source}], q[{TUNA_CENTER}]"))
            else:
                lines.append(f"CNOT q[{source}], q[{destination}]")
    indices = "0,1,2,4" if target == "tuna17" else "0:3"
    lines.append(f"b[{indices}] = measure q[{indices}]")
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def export(cache, frozen, output):
    """Export near- and far-boundary validation examples per predicted sensor from seed 11."""
    torch.set_num_threads(2)
    record = read_json(frozen / "FROZEN.json")
    verify_files(frozen, record)
    source = frozen / "vqc_11.pt"
    selector = NeuralBoxSelector("vqc")
    selector.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    presence = NeuralFusion.load(frozen / "presence.pt")
    rows = list(iter_cache(cache, expected_split="val"))
    sample = [rows[index] for index in validation_sample(rows, cap=512, seed=11)]
    sample = [row for row in sample if all(row[sensor]["candidate"] is not None for sensor in ("rgb", "thermal"))]
    features = transform_features(sample, record["features"])[1]
    presence_score, _ = presence.predict(features)
    measured = selector.quantum_features(torch.from_numpy(features))
    preference = selector.head(measured).squeeze(-1).sigmoid().numpy()
    eligible = acceptance_mask(True, presence_score, record["presence_threshold"])
    rgb = np.flatnonzero(eligible & (preference > 0.5))
    thermal = np.flatnonzero(eligible & (preference < 0.5))
    if min(len(rgb), len(thermal)) < 2:
        raise ValueError("Hardware sample requires both sensor choices")
    indices = (rgb[np.argmax(preference[rgb])], rgb[np.argmin(preference[rgb])],
               thermal[np.argmin(preference[thermal])], thermal[np.argmax(preference[thermal])])
    output.mkdir(parents=True, exist_ok=False)
    examples = {}
    angles = selector.angles.numpy()
    for index, row_index in enumerate(indices, start=1):
        name = f"example-{index}"
        for target in LAYOUTS:
            source_text = cqasm(features[row_index], angles, target=target)
            atomic_write_bytes(output / f"{name}-{target}.cq", source_text.encode())
        examples[name] = {
            "normalized_features": features[row_index].tolist(),
            "exact_z_q0_to_q3": measured[row_index].tolist(),
            "exact_rgb_score": float(preference[row_index]),
            "exact_sensor": "rgb" if preference[row_index] > 0.5 else "thermal",
        }
    atomic_write_json(output / "reference.json", {
        "checkpoint_sha256": sha256_file(source), "seed": 11,
        "sample_policy": "Clean validation, two accepted examples per predicted sensor, near and far from the switch threshold",
        "proposed_shots_per_input": 4096, "logical_to_tuna5": TUNA_MAPPING,
        "tuna5_mapping_note": "The five-qubit register matches the chip; q4 is unused. Verify backend mapping before execution.",
        "tuna17_mapping_note": "The ring follows physical couplers Q0-Q1-Q4-Q2-Q0; extract bits in that order.",
        "bitstring_order": "Physical qubit order, with b0 on the right. Tuna-17 uses 17 bits; other exports use four.",
        "logical_readout_order": {name: mapping for name, (_, mapping) in LAYOUTS.items()},
        "readout_weights_q0_to_q3": selector.head.weight[0].tolist(),
        "readout_bias": selector.head.bias.item(), "examples": examples,
    })
    print(f"Exported {len(examples)} examples from the frozen seed-11 checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("cache", "frozen", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    export(args.cache, args.frozen, args.output)
