"""Fit sensor-choice baselines on the frozen matched selector sample."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.successor.run_box_selection_pilot import selector_training_data
from src.thesis_experiments.box_selection import MATCHED_SEEDS
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.features import transform_features
from src.thesis_experiments.io import read_json, atomic_write_json
from src.thesis_experiments.metrics import evaluation_data
from src.thesis_experiments.models import ClassicalModel
from src.thesis_experiments.provenance import sha256_file

GRID = {"svm": [{"C": c, "gamma": "scale"} for c in (1., 10.)],
        "forest": [{"max_depth": d, "min_samples_leaf": 5} for d in (8, None)]}


def fit(cache, frozen, output):
    output.mkdir(parents=True, exist_ok=False)
    record = read_json(frozen / "FROZEN.json")
    features = record["features"]
    pilot = frozen / "pilot.json"
    assert sha256_file(pilot) == record["files"]["pilot.json"]
    train = list(iter_cache(cache / "clean/train", expected_split="train"))
    assert {r["context_id"] for r in train} == set(features["fit_context_ids"])
    x, y, training, groups = selector_training_data(train, features, with_groups=True)
    reference = read_json(pilot)["training"]
    if any(v != reference[k] for k, v in training.items()):
        raise ValueError("Frozen training sample mismatch")
    del train
    val = list(iter_cache(cache / "clean/val", expected_split="val"))
    assert {r["context_id"] for r in val} == {record["clean_context"]}
    rgb, thermal = (evaluation_data(val, s) for s in ("rgb", "thermal"))
    mask = rgb["available"] & thermal["available"] & (rgb["iou"] != thermal["iou"])
    vx = transform_features(val, features)[1][mask]
    vy = rgb["iou"][mask] > thermal["iou"][mask]
    fallback = rgb["spatial"][mask] < thermal["spatial"][mask]
    del val
    report = {"sample": training, "grid": GRID, "validation_pairs_with_distinct_iou": int(mask.sum()),
              "selection": "seed 11 clean-validation better-box accuracy; first grid entry on ties",
              "trials": {}, "files": {}, "features": features}
    for kind, settings in GRID.items():
        best_score = -1.
        for setting in settings:
            start = perf_counter()
            model = ClassicalModel(kind, seed=11, **setting).fit(x, y, groups)
            p, _ = model.predict(vx)
            choices = (p > .5) | ((p == .5) & fallback)
            accuracy = float(np.mean(choices == vy))
            report["trials"].setdefault(kind, []).append(dict(settings=setting, accuracy=accuracy,
                                                               seconds=perf_counter()-start))
            print(kind, setting, accuracy, flush=True)
            if accuracy > best_score:
                best_score, best, chosen = accuracy, model, setting
        for seed in ((11,) if kind == "svm" else MATCHED_SEEDS):
            model = best if seed == 11 else ClassicalModel(kind, seed=seed, **chosen).fit(x, y, groups)
            path = output / f"{kind}_{seed}.joblib"
            model.save(path)
            report["files"][path.name] = sha256_file(path)
    atomic_write_json(output / "fit.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "frozen", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    with threadpool_limits(limits=2):
        fit(**vars(parser.parse_args()))
