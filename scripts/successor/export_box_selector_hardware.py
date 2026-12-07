#!/usr/bin/env python3
"""Export frozen box-selector circuits for logical simulation and Tuna-17."""

import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.thesis_experiments.box_selection import NeuralBoxSelector
from src.thesis_experiments.detector_cache import digest, iter_cache
from src.thesis_experiments.features import transform_features, validation_sample
from src.thesis_experiments.io import atomic_write_bytes, atomic_write_json, read_json
from src.thesis_experiments.jobs import verify_files
from src.thesis_experiments.metrics import acceptance_mask
from src.thesis_experiments.neural_fusion import CNOT_RING, NeuralFusion
from src.thesis_experiments.paired_evaluation import Candidate, corrected_dms_winner, frame_iou
from src.thesis_experiments.provenance import sha256_file


TUNA17_MAPPING = (0, 1, 4, 2)
LAYOUTS = {"logical": (4, (0, 1, 2, 3)), "tuna17": (17, TUNA17_MAPPING)}
SEED = 11
SHOTS = 4096


def cqasm(features, angles, *, target):
    """Encode both modalities and emit the trained ring using the target's physical wire order."""
    register_size, mapping = LAYOUTS[target]
    lines = ["version 3.0", f"qubit[{register_size}] q", f"bit[{register_size}] b", f"init q[0:{register_size - 1}]"]
    for block in angles:
        for qubit, physical in enumerate(mapping):
            lines.append(f"Ry({math.pi / 4 + math.pi / 2 * features[qubit]:.17f}) q[{physical}]")
            lines.append(f"Rz({math.pi * features[qubit + 4]:.17f}) q[{physical}]")
        for physical, parameters in zip(mapping, block):
            for axis, angle in zip(("x", "z", "y"), parameters):
                lines.append(f"R{axis}({angle:.17f}) q[{physical}]")
        for control, logical_target in CNOT_RING:
            lines.append(f"CNOT q[{mapping[control]}], q[{mapping[logical_target]}]")
    indices = "0,1,2,4" if target == "tuna17" else "0:3"
    lines.append(f"b[{indices}] = measure q[{indices}]")
    return "\n".join(lines) + "\n"


def stratified_inputs(rows, preference, eligible, per_group):
    """Split each predicted sensor by median margin and sample by a stable hash."""
    groups = []
    for sensor, mask in (("rgb", preference > 0.5), ("thermal", preference < 0.5)):
        ranked = sorted(np.flatnonzero(eligible & mask),
                        key=lambda index: (abs(preference[index] - 0.5), rows[index]["key"]))
        middle = len(ranked) // 2
        groups.extend(((sensor, "near", ranked[:middle]), (sensor, "far", ranked[middle:])))

    selected, sequences = {}, set()
    for sensor, margin, indices in sorted(groups, key=lambda group: len(group[2])):
        ordered = sorted(indices, key=lambda index: digest([SEED, rows[index]["key"]]))
        group = []
        for index in ordered:
            sequence = rows[index]["sequence"]
            if sequence in sequences:
                continue
            sequences.add(sequence)
            group.append(index)
            if len(group) == per_group:
                break
        if len(group) != per_group:
            raise ValueError(f"Too few unused sequences for {sensor}/{margin}")
        selected[sensor, margin] = group
    return [(sensor, margin, index) for sensor, margin in sorted(selected)
            for index in selected[sensor, margin]]


def localization_reference(row):
    """Record both native overlaps and the spatial choice used for a score tie."""
    frame = {"paired_presence": row["paired_presence"], **row["ground_truth"]}
    candidates = {sensor: row[sensor]["candidate"] for sensor in ("rgb", "thermal")}
    overlaps = {
        sensor: frame_iou(frame, Candidate(sensor, tuple(candidate["box_xywh_native"])))
        for sensor, candidate in candidates.items()
    }
    fallback = corrected_dms_winner(*(candidate["spatial_uncertainty_corrected"]
                                      for candidate in candidates.values()))
    return overlaps, fallback


@torch.inference_mode()
def export(cache, frozen, output, *, per_group=None, exclude_pairs=()):
    """Export the preliminary examples or a stratified validation subset from seed 11."""
    if per_group is not None and per_group < 1:
        raise ValueError("Inputs per group must be positive")
    torch.set_num_threads(2)
    record = read_json(frozen / "FROZEN.json")
    verify_files(frozen, record)
    source = frozen / "vqc_11.pt"
    selector = NeuralBoxSelector("vqc")
    selector.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    presence = NeuralFusion.load(frozen / "presence.pt")
    rows = list(iter_cache(cache, expected_split="val"))
    sample = [rows[index] for index in validation_sample(rows, cap=512, seed=SEED)]
    sample = [row for row in sample if all(row[sensor]["candidate"] is not None for sensor in ("rgb", "thermal"))]
    features = transform_features(sample, record["features"])[1]
    presence_score, _ = presence.predict(features)
    basis = selector.basis_probabilities(torch.from_numpy(features))
    measured = basis @ selector.z_signs.T
    preference = selector.head(measured).squeeze(-1).sigmoid().numpy()
    eligible = acceptance_mask(True, presence_score, record["presence_threshold"])
    rgb = np.flatnonzero(eligible & (preference > 0.5))
    thermal = np.flatnonzero(eligible & (preference < 0.5))
    if per_group is None:
        if min(len(rgb), len(thermal)) < 2:
            raise ValueError("Hardware sample requires both sensor choices")
        selected = [
            ("rgb", "far", rgb[np.argmax(preference[rgb])]),
            ("rgb", "near", rgb[np.argmin(preference[rgb])]),
            ("thermal", "far", thermal[np.argmin(preference[thermal])]),
            ("thermal", "near", thermal[np.argmax(preference[thermal])]),
        ]
    else:
        excluded = set(exclude_pairs)
        eligible &= np.array([row["key"] not in excluded for row in sample])
        selected = stratified_inputs(sample, preference, eligible, per_group)

    output.mkdir(parents=True, exist_ok=False)
    examples = {}
    angles = selector.angles.numpy()
    for index, (sensor, margin, row_index) in enumerate(selected, start=1):
        name = f"example-{index}"
        for target in LAYOUTS:
            source_text = cqasm(features[row_index], angles, target=target)
            atomic_write_bytes(output / f"{name}-{target}.cq", source_text.encode())
        examples[name] = {
            "normalized_features": features[row_index].tolist(),
            "exact_z_q0_to_q3": measured[row_index].tolist(),
            "exact_rgb_score": float(preference[row_index]),
            "exact_sensor": sensor,
        }
        if per_group is not None:
            row = sample[row_index]
            iou, fallback = localization_reference(row)
            # Draw joint bitstrings so the four finite-shot Z estimates retain their correlations.
            probabilities = basis[row_index].numpy()
            counts = np.random.default_rng([SEED, index]).multinomial(
                SHOTS, probabilities / probabilities.sum()
            )
            z = torch.as_tensor(counts / SHOTS) @ selector.z_signs.T
            score = float(selector.head(z).sigmoid().item())
            chosen = "rgb" if score > 0.5 else "thermal" if score < 0.5 else fallback
            examples[name].update({
                "pair_id": row["key"],
                "margin_group": margin,
                "presence_score": float(presence_score[row_index]),
                "candidate_iou": iou,
                "spatial_fallback_sensor": fallback,
                "exact_selected_box_iou": iou[sensor],
                "finite_shot": {"z_q0_to_q3": z.tolist(), "rgb_score": score,
                                "sensor": chosen, "selected_box_iou": iou[chosen]},
                "tuna17_circuit_sha256": sha256_file(output / f"{name}-tuna17.cq"),
            })
    subset_metadata = {} if per_group is None else {
        "inputs_per_group": per_group,
        "cache_completion_sha256": sha256_file(cache / "COMPLETED.json"),
        "excluded_preliminary_pairs": sorted(excluded),
        "sample_policy": (
            "Clean validation pool of 512 sequence-sampled pairs. Keep accepted two-candidate "
            "pairs with a strict preference. Within each preferred sensor rank by margin "
            "and split in half. Hash-sort each group and select distinct sequences across groups."
        ),
        "finite_shot_method": "One joint multinomial draw per input, seeded by [11, example number].",
    }
    atomic_write_json(output / "reference.json", {
        "checkpoint_sha256": sha256_file(source), "seed": SEED,
        "sample_policy": "Clean validation, two accepted examples per predicted sensor, near and far from the switch threshold",
        "proposed_shots_per_input": SHOTS,
        "tuna17_mapping_note": "The ring follows physical couplers Q0-Q1-Q4-Q2-Q0; extract bits in that order.",
        "bitstring_order": "Physical qubit order, with b0 on the right. Tuna-17 uses 17 bits and logical simulation uses four.",
        "logical_readout_order": {name: mapping for name, (_, mapping) in LAYOUTS.items()},
        "readout_weights_q0_to_q3": selector.head.weight[0].tolist(),
        "readout_bias": selector.head.bias.item(), "examples": examples,
        **subset_metadata,
    })
    print(f"Exported {len(examples)} examples from the frozen seed-11 checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("cache", "frozen", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--per-group", type=int, help="Export this many inputs per sensor and margin group")
    parser.add_argument("--preliminary-results", type=Path, help="Prior results whose input IDs to exclude")
    args = parser.parse_args()
    if args.preliminary_results is not None and args.per_group is None:
        parser.error("--preliminary-results requires --per-group")
    excluded = () if args.preliminary_results is None else [
        example["development_pair_id"] for example in read_json(args.preliminary_results)["examples"].values()
    ]
    export(args.cache, args.frozen, args.output, per_group=args.per_group, exclude_pairs=excluded)
