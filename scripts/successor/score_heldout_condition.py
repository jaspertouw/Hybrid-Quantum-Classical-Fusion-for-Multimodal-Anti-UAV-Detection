#!/usr/bin/env python3
"""Score one verified held-out condition with the frozen release."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from scripts.successor.rehearse_frozen_evaluation import checked, evaluate_frozen_models
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.provenance import sha256_file


def load_verified_condition(release_dir, release_hash, caches, condition):
    """Bind the requested cache and feature transform to the frozen held-out release."""
    release_dir = release_dir.resolve()
    release = json.loads(checked(release_dir / "release.json", release_hash).read_text())
    if release["status"] != "frozen_for_heldout":
        raise ValueError("Expected frozen held-out release")
    protocol = json.loads(checked(ROOT / "experiments/protocol/v1.json", release["protocol_sha256"]).read_text())

    def artifact(name):
        return json.loads(checked(release_dir / name, release["files"][name]).read_text())

    manifest = artifact("selection-draft.json")
    prepared = artifact("prepared-data.json")
    presence = artifact("presence_references.json")
    cutoff = artifact("disagreement-cutoff.json")
    if cutoff["test_accessed"] is not False or cutoff["cutoff"] != manifest["high_disagreement"]["cutoff"]:
        raise ValueError("Disagreement cutoff differs from the frozen selection")
    for fit in manifest["models"] + manifest["ablation_models"]:
        if release["files"].get(fit["path"]) != fit["sha256"]:
            raise ValueError("Checkpoint is outside the frozen release")

    verified_path = caches / "VERIFIED.json"
    verified = json.loads(verified_path.read_text())
    if (verified["split"] != "test" or verified["release_sha256"] != release_hash
            or set(verified["conditions"]) != set(manifest["conditions"])
            or condition not in verified["conditions"]):
        raise ValueError("Cache verification does not match the frozen release")
    path = caches / condition
    checked(path / "COMPLETED.json", verified["conditions"][condition])
    metadata = json.loads((path / "CACHE.json").read_text())["context"]
    if metadata["release_sha256"] != release_hash:
        raise ValueError("Condition cache has a different release identity")
    rows = list(iter_cache(path, expected_split="test"))
    if len(rows) != verified["pairs"] or any(row["condition"] != condition for row in rows):
        raise ValueError("Condition rows do not match the verified inventory")
    sequences = sorted({row["sequence"] for row in rows})
    membership = hashlib.sha256("".join(name + "\n" for name in sequences).encode()).hexdigest()
    if membership != protocol["dataset"]["membership_sha256"]["test"]:
        raise ValueError("Unexpected held-out sequence membership")

    provenance = {"split": "test", "condition": condition, "release_sha256": release_hash,
                  "cache_completion_sha256": verified["conditions"][condition],
                  "verified_caches_sha256": sha256_file(verified_path)}
    return manifest, rows, prepared["features"], presence["training_prevalence"], set(protocol["training"]["threshold_grid"]), provenance


def score(release_dir, release_hash, caches, condition, output):
    """Evaluate the frozen presence models and references on one verified condition."""
    if output.exists():
        raise FileExistsError(output)
    manifest, rows, features, prevalence, grid, provenance = load_verified_condition(
        release_dir, release_hash, caches, condition)
    torch.set_num_threads(2)
    result = evaluate_frozen_models(manifest, rows, features, prevalence, release_dir.resolve(), grid, heldout=True)
    result.update(provenance)
    atomic_write_json(output, result)
    print(f"{condition}: {len(result['metrics'])} model and baseline entries, {len(rows)} pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--caches", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    score(a.release, a.release_sha256, a.caches, a.condition, a.output)
