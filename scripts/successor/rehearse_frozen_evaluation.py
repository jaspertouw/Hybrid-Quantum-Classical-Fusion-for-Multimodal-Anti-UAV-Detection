#!/usr/bin/env python3
"""Exercise the frozen model loader and scoring path on clean validation."""

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.successor.evaluate_full_robustness import condition_ids
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.features import transform_features
from src.thesis_experiments.fusion import disagreement, predict_reference
from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.metrics import evaluate, evaluation_data
from src.thesis_experiments.models import ClassicalModel
from src.thesis_experiments.neural_fusion import NeuralFusion
from src.thesis_experiments.provenance import sha256_file


def checked(path, expected_hash):
    """Return the artifact path only after its content matches the release manifest."""
    if sha256_file(path) != expected_hash:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return path


def on_threshold_grid(threshold, allowed_thresholds):
    # Preserve the stored cutoff, including its float representation.
    return any(math.isclose(threshold, value, rel_tol=0, abs_tol=1e-12)
               for value in allowed_thresholds)


def load_fit(entry, artifact_root, allowed_thresholds):
    """Check checkpoint identity, threshold and architecture before restoring a presence model."""
    path = (artifact_root / entry["path"]).resolve()
    if not path.is_relative_to(artifact_root):
        raise ValueError("Checkpoint path outside artifact root")
    if not on_threshold_grid(entry["threshold"], allowed_thresholds):
        raise ValueError(f"Threshold outside protocol grid: {entry['threshold']}")
    checked(path, entry["sha256"])
    kind = entry["case"]["kind"]
    model = ClassicalModel.load(path) if kind in ("svm", "forest") else NeuralFusion.load(path)
    if model.kind != kind:
        raise ValueError("Checkpoint model kind does not match manifest")
    if kind in ("mlp", "vqc", "gate"):
        for key in ("widths", "depth", "layout", "reupload"):
            if key in entry["case"] and model.config[key] != entry["case"][key]:
                raise ValueError(f"Checkpoint setting mismatch: {key}")
    return model


def evaluate_frozen_models(manifest, rows, features, prevalence, artifact_root, allowed_thresholds,
                           *, heldout=False):
    """Use each saved model's feature scale and cutoff to score a common set of frames."""
    raw, normalized, clipping = transform_features(rows, features, heldout=heldout)
    data = evaluation_data(rows, heldout=heldout)
    results = {}
    groups = {"main": manifest["models"], "ablation": manifest["ablation_models"]}
    for group, entries in groups.items():
        for entry in entries:
            case = entry["case"]
            label = case.get("id", f"{case['kind']}-{case['seed']}")
            key = f"{group}/{label}"
            if key in results:
                raise ValueError(f"Duplicate model: {key}")
            model = load_fit(entry, artifact_root, allowed_thresholds)
            inputs = normalized if case["kind"] in ("mlp", "vqc") else raw
            probability, uncertainty = model.predict(inputs)
            results[key] = evaluate(data, probability, uncertainty, threshold=entry["threshold"])
    for method, settings in manifest["reference_settings"].items():
        if not on_threshold_grid(settings["threshold"], allowed_thresholds):
            raise ValueError(f"Reference threshold outside protocol grid: {method}")
        probability, uncertainty = predict_reference(rows, method, exponent=settings["exponent"])
        reference_data = evaluation_data(rows, method, heldout=heldout) if method in ("rgb", "thermal") else data
        results[f"reference/{method}"] = evaluate(reference_data, probability, uncertainty,
                                                  threshold=settings["threshold"])
    for method in ("always_present", "prevalence"):
        probability, uncertainty = predict_reference(rows, method, prevalence=prevalence)
        results[f"reference/{method}"] = evaluate(data, probability, uncertainty, box_scores=False)
    conflict = disagreement(rows)
    high = conflict["belief_difference"] > manifest["high_disagreement"]["cutoff"]
    return {"rows": len(rows), "sequences": len(data["sequences"]), "clipping": clipping,
            "high_disagreement_rows": int(high.sum()), "metrics": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="Verified prepared input data.json")
    parser.add_argument("--presence-references", type=Path, required=True)
    parser.add_argument("--cutoff", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text())
    protocol = json.loads(checked(ROOT / "experiments/protocol/v1.json", manifest["protocol_sha256"]).read_text())
    prepared = json.loads(checked(args.features, manifest["feature_record_sha256"]).read_text())
    presence = json.loads(checked(args.presence_references, manifest["presence_reference_sha256"]).read_text())
    cutoff = json.loads(checked(args.cutoff, manifest["high_disagreement"]["artifact_sha256"]).read_text())
    if cutoff["test_accessed"] is not False or cutoff["cutoff"] != manifest["high_disagreement"]["cutoff"]:
        raise ValueError("Validation cutoff does not match manifest")
    if manifest["conditions"] != condition_ids():
        raise ValueError("Condition list differs from the frozen protocol")
    rows = list(iter_cache(args.cache))
    if any(row["split"] != "val" or row["condition"] != "clean" for row in rows):
        raise ValueError("Rehearsal requires clean validation")
    if {row["context_id"] for row in rows} != {prepared["input_context_ids"][1]}:
        raise ValueError("Rehearsal cache identity differs from training preparation")
    torch.set_num_threads(2)
    report = evaluate_frozen_models(manifest, rows, prepared["features"], presence["training_prevalence"],
                                    ROOT, set(protocol["training"]["threshold_grid"]))
    report.update({"scope": "frozen evaluation rehearsal on clean validation",
                   "manifest_sha256": sha256_file(args.manifest), "test_accessed": False})
    atomic_write_json(args.output, report)
    print(f"Scored {len(report['metrics'])} entries on {report['rows']} validation pairs")


if __name__ == "__main__":
    main()
