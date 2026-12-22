"""Sensor-choice models and paired EDTC scoring under shared presence decisions."""

import numpy as np
import torch
from torch import nn

from .features import transform_features
from .metrics import acceptance_mask, edtc_by_sequence, evaluation_data, paired_bootstrap
from .neural_fusion import NeuralFusion


MATCHED_SEEDS = (11, 22, 33)
MATCHED_BATCH_SIZE = 512


class NeuralBoxSelector(NeuralFusion):
    """Use the existing circuit or MLP features with a binary sensor-choice readout."""

    def __init__(self, kind, *, widths=(16,), depth=2, layout="ring", reupload=True):
        if kind not in ("mlp", "vqc"):
            raise ValueError(f"Unknown box selector: {kind}")
        # Initializing the backbone before the selector head preserves the seeded fits.
        super().__init__(kind, widths=widths, depth=depth, layout=layout, reupload=reupload)
        readout = nn.Linear(4 if kind == "vqc" else widths[-1], 1, dtype=torch.float64)
        nn.init.xavier_uniform_(readout.weight)
        nn.init.zeros_(readout.bias)
        if kind == "vqc":
            self.head = readout
        else:
            self.head[-1] = readout

    def forward(self, inputs):
        """Return one RGB preference logit per normalized feature vector."""
        features = self.quantum_features(inputs) if self.kind == "vqc" else inputs
        return self.head(features).squeeze(-1)

    @torch.inference_mode()
    def predict_proba(self, inputs):
        """Return thermal and RGB probabilities in columns 0 and 1, respectively."""
        self.eval()
        features = torch.as_tensor(inputs, dtype=torch.float64)
        batches = features.split(MATCHED_BATCH_SIZE)
        rgb = np.concatenate([self(batch).sigmoid().numpy() for batch in batches])
        return np.column_stack((1 - rgb, rgb))


def score_condition(rows, features, presence_model, cutoff, models, *, heldout=False, diagnose=False):
    """Score all frames under one presence gate. Only accepted two-box frames can switch."""
    inputs = transform_features(rows, features, heldout=heldout)[1]
    probability, _ = presence_model.predict(inputs)
    fixed = evaluation_data(rows, heldout=heldout)
    rgb = evaluation_data(rows, "rgb", heldout=heldout)
    thermal = evaluation_data(rows, "thermal", heldout=heldout)
    both = rgb["available"] & thermal["available"]
    accepted = acceptance_mask(fixed["available"], probability, cutoff)
    selectable = accepted & both
    positions = np.flatnonzero(selectable)
    best_iou = np.maximum(rgb["iou"], thermal["iou"])
    informative = selectable & (rgb["iou"] != thermal["iou"])
    accepted_present = accepted & fixed["label"]
    chosen = {"spatial_rule": fixed["iou"], "oracle": np.where(selectable, best_iou, fixed["iou"])}
    choices = {}
    # The fixed rule also resolves an exact tie in the learned sensor score.
    fallback_rgb = rgb["spatial"][positions] < thermal["spatial"][positions]
    for name, model in models.items():
        iou = fixed["iou"].copy()
        if len(positions):
            prefer_rgb = model.predict_proba(inputs[positions])[:, 1]
            if not np.isfinite(prefer_rgb).all():
                raise ValueError(f"Nonfinite sensor preference from {name}")
            use_rgb = (prefer_rgb > 0.5) | ((prefer_rgb == 0.5) & fallback_rgb)
            iou[positions] = np.where(use_rgb, rgb["iou"][positions], thermal["iou"][positions])
            if diagnose:
                choices[name] = use_rgb
        chosen[name] = iou

    per_sequence = {name: edtc_by_sequence(fixed, iou, accepted) for name, iou in chosen.items()}
    baseline_scores = per_sequence["spatial_rule"]
    results = {}
    for name, iou in chosen.items():
        scores = per_sequence[name]
        results[name] = {
            "edtc": float(scores.mean()),
            "edtc_delta": float((scores - baseline_scores).mean()),
            "reported_present_mean_iou": float(iou[accepted_present].mean()) if accepted_present.any() else None,
            "better_box_fraction": float((iou[informative] == best_iou[informative]).mean()) if informative.any() else None,
            "improved_boxes": int((iou > fixed["iou"]).sum()),
            "worsened_boxes": int((iou < fixed["iou"]).sum()),
        }
    support = {"pairs": len(rows), "sequences": len(fixed["sequences"]), "reported": int(accepted.sum()),
               "reported_with_two_candidates": len(positions), "reported_with_distinct_iou": int(informative.sum())}
    if diagnose and len(positions):
        support["vqc_switches_vs_mlp"] = {
            str(seed): switch_diagnostic(choices, chosen, positions, seed)
            for seed in MATCHED_SEEDS
        }
    return {**support, "methods": results}, fixed["sequences"], per_sequence


def switch_diagnostic(choices, overlaps, positions, seed):
    """Count IoU gains and losses where the two fits chose different sensors."""
    mlp, vqc = f"mlp_{seed}", f"vqc_{seed}"
    before, after = overlaps[mlp][positions], overlaps[vqc][positions]
    directions = {
        "thermal_to_rgb": ~choices[mlp] & choices[vqc],
        "rgb_to_thermal": choices[mlp] & ~choices[vqc],
    }
    result = {}
    for direction, mask in directions.items():
        result[direction] = {
            "switches": int(mask.sum()),
            "higher_iou": int((mask & (after > before)).sum()),
            "lower_iou": int((mask & (after < before)).sum()),
            "zero_overlap_rescued": int((mask & (before == 0) & (after > 0)).sum()),
            "zero_overlap_introduced": int((mask & (before > 0) & (after == 0)).sum()),
            "net_iou": float((after[mask] - before[mask]).sum()),
        }
    return result


def compare_sequences(sequences, scores, matched=False):
    """Bootstrap paired sequence differences for the classical pilot or matched fits."""
    comparisons = (("vqc", "mlp"), ("vqc", "spatial_rule"), ("mlp", "spatial_rule")) if matched else (
        ("linear", "spatial_rule"), ("mlp", "spatial_rule"), ("mlp", "linear"))
    by_sequence = {name: dict(zip(sequences, values)) for name, values in scores.items()}
    return {
        f"{first}_vs_{second}": paired_bootstrap(by_sequence[first], by_sequence[second])
        for first, second in comparisons
    }


def add_seed_means(result, scores):
    """Add equal-weight means of the fitted seeds to the metrics and per-sequence scores in place."""
    methods = result["methods"]
    for kind in ("mlp", "vqc"):
        seed_names = [f"{kind}_{seed}" for seed in MATCHED_SEEDS]
        scores[kind] = np.mean([scores[name] for name in seed_names], axis=0)
        methods[kind] = {metric: float(np.mean([methods[name][metric] for name in seed_names]))
                         if methods[seed_names[0]][metric] is not None else None
                         for metric in methods[seed_names[0]]}
