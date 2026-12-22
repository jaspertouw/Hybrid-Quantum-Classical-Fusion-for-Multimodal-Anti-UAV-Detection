"""Rehearse the full tuning pipeline on synthetic, disjoint cache splits."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from scripts.successor import box_selection_tuning as tuning
from scripts.successor.benchmark_box_selectors import benchmark
from scripts.successor.run_box_selection_pilot import selector_training_data
from src.thesis_experiments import detector_cache as cache
from src.thesis_experiments.features import fit_features
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.provenance import sha256_file

CLEAN = {"id": "clean", "sensor": None, "corruption": "clean", "severity": None}
BLUR = {"id": "thermal_gaussian_blur_s3", "sensor": "thermal", "corruption": "gaussian_blur", "severity": 3}


def create_cache(root, split, condition, sequences):
    context = cache.initialize(root, {"split": split, "conditions": [condition]})
    frames_by_sequence = {}
    for sequence in sequences:
        frames = []
        rows = []
        for i in range(1, 13):
            gt = {"present": True, "box_valid": True, "box_xywh": [0, 0, 10, 10]}
            frame = {"split": split, "sequence": sequence, "frame": i, "paired_presence": True,
                     "key": f"{split}/{sequence}/{i:06}", "attributes": [], "rgb": gt, "thermal": gt}
            sensors = {}
            for sensor in ("rgb", "thermal"):
                rgb_better = i % 2 == 0
                offset = 0 if (sensor == "rgb") == rgb_better else 1 + (condition == BLUR)
                spatial = (1 + offset) / 100
                objectness = 0.75 + i / 100 + (0.03 if offset == 0 else 0)
                candidate = {
                    "beliefs": [0.7, 0.1], "semantic_uncertainty": 0.2, "objectness": objectness,
                    "candidate_score": objectness * 0.7, "anchor_index": 1,
                    "box_xywh_input": [5 + offset, 5, 10, 10], "box_xywh_native": [offset, 0, 10, 10],
                    "sigma2_grid": [100 * spatial / 64] * 4, "sigma2_pixel": [100 * spatial] * 4,
                    "sigma2_norm_corrected_components": [spatial] * 4,
                    "sigma2_norm_inherited_head_components": [spatial] * 4,
                    "spatial_uncertainty_corrected": spatial,
                }
                sensors[sensor] = cache.sensor_record(
                    candidate, source_condition=condition["id"] if sensor == condition["sensor"] else "clean"
                )
            frames.append(frame)
            rows.append(cache.make_row(frame, condition, sensors, context, expected_split=split))
        frames_by_sequence[sequence] = frames
        cache.write_shard(cache.shard_path(root, condition, sequence), rows, condition, context,
                          frames, expected_split=split)
    cache.finalize(root, context, frames_by_sequence, [condition], expected_split=split)
    return {"split": split, "condition": condition["id"], "cache": str(root),
            "hash": sha256_file(root / "COMPLETED.json"), "rows": len(sequences) * 12}


def test_tuning_pipeline(tmp_path):
    torch.set_num_threads(2)
    root = tmp_path / "run"
    membership = {s: [f"{s}-{i}" for i in range(6)] for s in ("train", "val", "test")}
    train = create_cache(tmp_path / "train", "train", CLEAN, membership["train"])
    conditions = [create_cache(tmp_path / s / c["id"], s, c, membership[s])
                  for s in ("val", "test") for c in (CLEAN, BLUR)]
    rows = list(cache.iter_cache(Path(train["cache"]), expected_split="train"))
    features = fit_features(rows)
    _, _, sample = selector_training_data(rows, features)
    protocol = {
        "seeds": [11, 22], "batch_size": 24, "epochs": [1, 2], "selection_metric": "test fixture validation EDTC",
        "grids": {"mlp": {"widths": [[3], [3, 2]], "learning_rate": [0.01]},
                  "vqc": {"depth": [2, 4], "learning_rate": [0.01]},
                  "svm": {"C": [1.0], "gamma": ["scale"]},
                  "forest": {"max_depth": [4], "min_samples_leaf": [2]}},
    }
    body = {"train": train, "conditions": conditions, "sequences": membership,
            "features": features, "sample": sample, "protocol": protocol}
    atomic_write_json(root / "tuning-plan.json", {"body": body, "id": cache.digest(body)})
    plan = tuning.load_plan(root)
    with pytest.raises(FileNotFoundError, match="selected"):
        tuning.test(root, plan, 0)
    tuning.preflight(root, plan)
    tuning.prepare(root, plan)
    for i, _ in enumerate(tuning.trials(protocol)):
        tuning.fit(root, plan, i)
    for i in range(2):
        tuning.validation(root, plan, i)
    tuning.freeze(root, plan)
    tuning.freeze(root, plan)
    tuning.preflight(root, plan, heldout=True)
    selection = read_json(root / "selected" / "selection.json")
    assert selection["test_used_for_selection"] is False
    assert selection["primary_classical"] in tuning.CLASSICAL
    assert len(selection["trials"]["mlp"]) == 4
    for i in range(2):
        tuning.test(root, plan, i)
    tuning.report(root, plan)
    summary = read_json(root / "results" / "summary.json")
    assert len(summary["primary"]["ci95"]) == 2
    assert len(summary["test"]["corruption_mean"]["metrics"]["sequence_mean_edtc"]["per_fit"]) == 9
    assert (root / "test" / "clean" / "frames.npz").is_file()
    from argparse import Namespace
    timing = benchmark(Namespace(plan=root / "selected" / "plan.json", cache=Path(conditions[0]["cache"]),
                                 frozen=root / "selected" / "frozen", models=root / "selected" / "models",
                                 pairs=12, repeats=1, warmup=1, threads=2, machine="synthetic rehearsal"))
    assert set(timing["methods"]) == {"spatial_rule", *tuning.FAMILIES}

    changed = deepcopy(body)
    changed["sequences"]["val"][0] = changed["sequences"]["test"][0]
    atomic_write_json(root / "tuning-plan.json", {"body": changed, "id": cache.digest(changed)})
    with pytest.raises(ValueError, match="overlap"):
        tuning.load_plan(root)


def test_edtc_variance_includes_an_interaction():
    results = tuning.edtc_effects(np.array([[0.7, 0.8], [0.8, 0.7]]), ["width", "learning_rate"])
    assert results["variance_share"]["width × learning_rate"] == pytest.approx(1)
