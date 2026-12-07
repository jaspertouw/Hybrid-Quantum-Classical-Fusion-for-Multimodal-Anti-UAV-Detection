#!/usr/bin/env python3
"""Compare learned box selectors on verified development caches with frozen acceptance."""

import argparse
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from scripts.successor.rehearse_frozen_evaluation import checked, load_fit
from src.thesis_experiments.box_selection import (
    MATCHED_BATCH_SIZE, MATCHED_SEEDS, NeuralBoxSelector, add_seed_means,
    compare_sequences, score_condition,
)
from src.thesis_experiments.detector_cache import digest, iter_cache
from src.thesis_experiments.features import training_sample, transform_features
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.metrics import evaluation_data
from src.thesis_experiments.provenance import sha256_file


SEED = 11
TRAINING_CAP = 20_000
MATCHED_EPOCHS = 30
MATCHED_LEARNING_RATE = 0.01


def selector_training_data(rows, features, *, with_groups=False):
    """Sample clean two-box pairs with unequal native IoU. A positive label favours RGB."""
    rgb = evaluation_data(rows, "rgb")
    thermal = evaluation_data(rows, "thermal")
    gap = rgb["iou"] - thermal["iou"]
    informative = rgb["available"] & thermal["available"] & (gap != 0)
    indices = np.flatnonzero(informative)
    eligible = [rows[i] for i in indices]
    sample = training_sample(eligible, cap=TRAINING_CAP, seed=SEED)
    training_rows = [eligible[i] for i in sample]
    inputs = transform_features(training_rows, features)[1]
    labels = gap[indices[sample]] > 0
    if np.unique(labels).size != 2:
        raise ValueError("Selector training requires examples favoring each sensor")
    result = inputs, labels, {
        "pairs": len(rows), "eligible_pairs": len(eligible), "sampled_pairs": len(sample),
        "sampled_sequences": len({row["sequence"] for row in training_rows}),
        "rgb_labels": int(labels.sum()), "thermal_labels": int((~labels).sum()),
        "sample_keys_sha256": digest([row["key"] for row in training_rows]),
    }

    if with_groups:
        return (*result, np.array([row["sequence"] for row in training_rows]))
    return result


def fit_selectors(inputs, labels):
    """Fit the logistic and single-hidden-layer sklearn models for the classical pilot."""
    models = {
        "linear": LogisticRegression(max_iter=200, random_state=SEED),
        "mlp": MLPClassifier(hidden_layer_sizes=(16,), max_iter=200, random_state=SEED),
    }
    fits = {}
    for name, model in models.items():
        started = perf_counter()
        model.fit(inputs, labels)
        fits[name] = {"seconds": perf_counter() - started,
                      "iterations": int(np.max(model.n_iter_))}
    return models, fits


def fit_matched_selectors(inputs, labels):
    """Train each MLP/VQC pair on identical minibatch orders for a fixed number of epochs."""
    features = torch.as_tensor(inputs, dtype=torch.float64)
    targets = torch.as_tensor(labels, dtype=torch.float64)
    models, fits = {}, {}
    for seed in MATCHED_SEEDS:
        for kind in ("mlp", "vqc"):
            started = perf_counter()
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            model = NeuralBoxSelector(kind)
            optimizer = torch.optim.Adam(model.parameters(), lr=MATCHED_LEARNING_RATE)
            history = []
            for epoch in range(1, MATCHED_EPOCHS + 1):
                total_loss = 0.0
                for indices in torch.randperm(len(features), generator=generator).split(MATCHED_BATCH_SIZE):
                    optimizer.zero_grad()
                    loss = F.binary_cross_entropy_with_logits(model(features[indices]), targets[indices])
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.detach()) * len(indices)
                epoch_loss = total_loss / len(features)
                if not np.isfinite(epoch_loss):
                    raise FloatingPointError(f"Nonfinite loss for {kind} with seed {seed}")
                history.append(epoch_loss)
                if kind == "vqc" and (epoch == 1 or epoch % 10 == 0):
                    print(f"VQC seed {seed}, epoch {epoch}/{MATCHED_EPOCHS}: loss {epoch_loss:.5f}", flush=True)
            name = f"{kind}_{seed}"
            models[name] = model
            fits[name] = {"seed": seed, "seconds": perf_counter() - started, "training_loss": history,
                          "config": model.config, "parameters": sum(p.numel() for p in model.parameters())}
            print(f"Fitted {kind} seed {seed} in {fits[name]['seconds']:.1f}s", flush=True)
    return models, fits


def freeze_selectors(folder, reference, report, models, presence_path, features, clean_context):
    """Check replayed scores and sample identity before recording checkpoints and hashes."""
    previous = read_json(reference)
    for key in ("frozen_presence", "cache_completion_sha256", "clean_validation", "corruption_pilot"):
        if previous[key] != report[key]:
            raise ValueError(f"Matched pilot did not reproduce: {key}")
    for key in ("sample_keys_sha256", "matched_settings"):
        if previous["training"][key] != report["training"][key]:
            raise ValueError(f"Training contract changed: {key}")
    folder.mkdir(parents=True, exist_ok=False)
    copyfile(presence_path, folder / "presence.pt")
    for name, model in models.items():
        torch.save(model.state_dict(), folder / f"{name}.pt")
    atomic_write_json(folder / "pilot.json", report)
    atomic_write_json(folder / "FROZEN.json", {
        "files": {path.name: sha256_file(path) for path in sorted(folder.iterdir())},
        "selectors": list(models),
        "features": features,
        "presence_threshold": report["frozen_presence"]["threshold"],
        "clean_context": clean_context,
        "validation_pairs": report["clean_validation"]["pairs"],
        "pilot_reference_sha256": sha256_file(reference),
    })
    print("Reproduced the matched pilot and froze six selector checkpoints", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matched-vqc", action="store_true", help="Run the matched three-seed VQC and MLP comparison")
    parser.add_argument("--freeze-dir", type=Path, help="Save matched fits after exact pilot replay")
    parser.add_argument("--reference-report", type=Path, help="Prior matched report for freeze verification")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.freeze_dir is not None and (not args.matched_vqc or args.reference_report is None):
        parser.error("--freeze-dir requires --matched-vqc and --reference-report")
    if args.freeze_dir is not None and args.freeze_dir.exists():
        raise FileExistsError(args.freeze_dir)
    torch.set_num_threads(2)
    release_dir = ROOT / "outputs/verification/heldout-extraction-ready-v1"
    release_hash = (release_dir / "release.sha256").read_text().split()[0]
    release = read_json(checked(release_dir / "release.json", release_hash))
    files = release["files"]
    manifest = read_json(checked(release_dir / "selection-draft.json", files["selection-draft.json"]))
    prepared = read_json(checked(release_dir / "prepared-data.json", files["prepared-data.json"]))
    protocol = read_json(checked(ROOT / "experiments/protocol/v1.json", release["protocol_sha256"]))
    presence_fit, = [entry for entry in manifest["models"]
                     if entry["case"]["kind"] == "mlp" and entry["case"]["seed"] == SEED]
    presence_model = load_fit(presence_fit, ROOT, set(protocol["training"]["threshold_grid"]))
    cutoff = presence_fit["threshold"]
    cache = ROOT / "outputs/caches/v1"
    paths = {"train": cache / "clean/train", "validation": cache / "clean/val",
             "corruption_pilot": cache / "pilot/val_3_per_sequence"}
    features = prepared["features"]
    train_rows = list(iter_cache(paths["train"], expected_split="train"))
    if {row["context_id"] for row in train_rows} != {prepared["input_context_ids"][0]}:
        raise ValueError("Training cache differs from the frozen feature inputs")
    with threadpool_limits(limits=2):
        inputs, labels, training = selector_training_data(train_rows, features)
        del train_rows
        print(f"Prepared {training['sampled_pairs']:,} training pairs", flush=True)
        if args.matched_vqc:
            torch.use_deterministic_algorithms(True)
            models, training["fits"] = fit_matched_selectors(inputs, labels)
            training["matched_settings"] = {"epochs": MATCHED_EPOCHS, "batch_size": MATCHED_BATCH_SIZE,
                                            "learning_rate": MATCHED_LEARNING_RATE, "optimizer": "Adam",
                                            "loss": "binary cross-entropy", "seeds": list(MATCHED_SEEDS)}
        else:
            models, training["fits"] = fit_selectors(inputs, labels)
        rows = list(iter_cache(paths["validation"], expected_split="val"))
        if {row["context_id"] for row in rows} != {prepared["input_context_ids"][1]}:
            raise ValueError("Validation cache differs from the frozen feature inputs")
        clean, sequences, scores = score_condition(rows, features, presence_model, cutoff, models)
        if args.matched_vqc:
            add_seed_means(clean, scores)
        clean["paired_sequence_comparisons"] = compare_sequences(sequences, scores, matched=args.matched_vqc)
        del rows
        print(f"Scored {clean['pairs']:,} clean validation pairs", flush=True)

        conditions = defaultdict(list)
        for row in iter_cache(paths["corruption_pilot"], expected_split="val"):
            conditions[row["condition"]].append(row)
        if set(conditions) != set(manifest["conditions"]):
            raise ValueError("Corruption pilot conditions differ from the frozen protocol")
        pilot = {}
        corruption_scores = defaultdict(list)
        for name, rows in sorted(conditions.items()):
            pilot[name], pilot_sequences, scores = score_condition(rows, features, presence_model, cutoff, models)
            np.testing.assert_array_equal(pilot_sequences, sequences)
            if args.matched_vqc:
                add_seed_means(pilot[name], scores)
            if name not in {"clean", "rgb_dropout", "thermal_dropout"}:
                for method, values in scores.items():
                    corruption_scores[method].append(values)
        averaged = {method: np.mean(values, axis=0) for method, values in corruption_scores.items()}
        corruption_summary = {
            "conditions": len(corruption_scores["spatial_rule"]),
            "edtc": {method: float(score.mean()) for method, score in averaged.items()},
            "paired_sequence_comparisons": compare_sequences(sequences, averaged, matched=args.matched_vqc),
        }
    report = {
        "scope": "Development-only box selection; all selectors use frozen MLP presence and acceptance",
        "test_accessed": False,
        "source_sha256": sha256_file(Path(__file__)),
        "selector_source_sha256": sha256_file(ROOT / "src/thesis_experiments/box_selection.py"),
        "cache_completion_sha256": {name: sha256_file(path / "COMPLETED.json")
                                     for name, path in paths.items()},
        "frozen_presence": {"case": presence_fit["case"]["id"], "seed": SEED, "threshold": cutoff,
                            "checkpoint_sha256": presence_fit["sha256"]},
        "training": training, "clean_validation": clean,
        "corruption_pilot": {"summary": corruption_summary, "conditions": pilot},
    }
    if args.freeze_dir is not None:
        freeze_selectors(args.freeze_dir, args.reference_report, report, models, ROOT / presence_fit["path"],
                         features, prepared["input_context_ids"][1])
    atomic_write_json(args.output, report)
    print(f"Scored {len(pilot)} pilot conditions. Results saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
