"""Rehearse the feature-subset run with tiny real detector-format caches."""
from pathlib import Path

import numpy as np
import pytest
import torch

from feature_subsets import Experiment, FAMILIES, FULL, GROUPS, REDUCED, fit_key, mask_features
from scripts.successor import box_selection_tuning as tuning
from scripts.successor.run_box_selection_pilot import selector_training_data
from src.thesis_experiments.detector_cache import digest, iter_cache
from src.thesis_experiments.features import fit_features
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.selector_evaluation import evaluate
from test_box_selection_tuning import BLUR, CLEAN, create_cache


def test_masks_both_sensors_without_changing_shape():
    inputs = np.arange(16).reshape(2, 8)
    np.testing.assert_array_equal(mask_features(inputs, GROUPS), inputs)
    assert len(REDUCED) == len(dict(REDUCED)) == 14
    for _, groups in REDUCED:
        enabled = np.array([group in groups for group in GROUPS] * 2)
        masked = mask_features(inputs, groups)
        np.testing.assert_array_equal(masked[:, enabled], inputs[:, enabled])
        np.testing.assert_array_equal(masked[:, ~enabled], 0.5)


def test_runs_all_subsets_and_freezes_test_candidates(tmp_path):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base, output = tmp_path / "baseline", tmp_path / "run"
    membership = {s: [f"{s}-{i}" for i in range(2)] for s in ("train", "val", "test")}
    train = create_cache(tmp_path / "train", "train", CLEAN, membership["train"])
    conditions = [create_cache(tmp_path / split / condition["id"], split, condition, membership[split])
                  for split in ("val", "test") for condition in (CLEAN, BLUR)]
    rows = list(iter_cache(Path(train["cache"]), expected_split="train"))
    features = fit_features(rows)
    inputs, labels, sample = selector_training_data(rows, features)
    protocol = {"seeds": [11, 22, 33], "batch_size": 24, "epochs": [1]}
    body = {"conditions": conditions, "sequences": membership, "features": features, "protocol": protocol}
    plan = {"body": body, "id": digest(body)}
    with tuning.publish(base / "training", {"plan": plan["id"], "stage": "training"}) as staging:
        np.savez_compressed(staging / "sample.npz", features=inputs, labels=labels)
    selection, configurations = {}, {}
    frozen_dir = base / "selected" / "frozen"
    frozen_dir.mkdir(parents=True)
    for family, settings in (("mlp", {"widths": [8], "learning_rate": 0.03}),
                             ("vqc", {"depth": 3, "learning_rate": 0.03})):
        trial = {"id": family, "family": family, "settings": settings}
        selection[family] = {"trial": trial, "epoch": 1}
        for seed in protocol["seeds"]:
            info = tuning.neural_fit(trial, seed, protocol, inputs, labels, frozen_dir)
            fit = frozen_dir / f"{tuning.fit_name(trial, 1, seed)}.pt"
            fit.rename(frozen_dir / f"{family}_{seed}.pt")
            configurations[f"{family}_{seed}"] = info["architecture"]
    atomic_write_json(frozen_dir / "FROZEN.json", {"configurations": configurations})
    selection_file = base / "selected" / "selection.json"
    atomic_write_json(selection_file, {"selected": selection})

    run = Experiment(base, output, plan, "fixture")
    full = dict(run.predictors({family: [FULL] for family in FAMILIES}))
    for task in run.conditions("val"):
        scores, _ = evaluate(tuning.cached_rows(task, body), features, full, keep_predictions=False)
        split_key = "clean" if task["condition"] == "clean" else "degraded"
        for family in FAMILIES:
            selection[family][f"{split_key}_edtc"] = float(np.mean([
                scores["methods"][fit_key(family, "full", seed)]["edtc"] for seed in protocol["seeds"]
            ]))
    atomic_write_json(selection_file, {"selected": selection})
    run = Experiment(base, output, plan, "fixture")
    run.preflight("val")
    with pytest.raises(FileNotFoundError):
        run.score("test", 0)

    for index in range(len(FAMILIES) * len(REDUCED)):
        run.fit(index)
    run.fit(0)
    for index in range(len(run.conditions("val"))):
        run.score("val", index)
    run.baseline["vqc"]["degraded_edtc"] += 0.01
    with pytest.raises(ValueError, match="Full-feature validation replay failed"):
        run.freeze()
    run.baseline = selection
    run.freeze()
    run.freeze()
    marker, frozen = run.selection()
    assert frozen["test_used_for_selection"] is False
    assert all(len(frozen["scores"][family]) == 15 for family in FAMILIES)
    assert all(set(frozen["winners"][family]) == {"1", "2", "3"} for family in FAMILIES)
    run.preflight("test")
    for index in range(len(run.conditions("test"))):
        run.score("test", index)
    clean = run.reports("test", digest(marker))["clean"]
    assert len(clean["methods"]) == 25
    run.report()
    result = read_json(output / "results" / "summary.json")
    for family in FAMILIES:
        metric = result["test"][family]["degraded"]["metrics"]["sequence_mean_edtc"]
        assert set(metric["full_minus_subset"]) == set(frozen["winners"][family].values())
        for subset, estimate in metric["full_minus_subset"].items():
            assert estimate["difference"] == pytest.approx(metric["means"]["full"] - metric["means"][subset])
            assert len(estimate["ci95"]) == 2
