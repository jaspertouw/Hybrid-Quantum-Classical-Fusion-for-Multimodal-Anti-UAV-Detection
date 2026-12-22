"""Selector-only timing for the matched VQC ablations and simple objectness rule."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from followup import production, REFERENCES, VARIANTS, add_baselines
from scripts.successor import box_selection_tuning as tuning
from scripts.successor.benchmark_box_selectors import pick_box, statistics
from src.thesis_experiments.detector_cache import digest
from src.thesis_experiments.features import validation_sample
from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.selector_evaluation import evaluate


def objectness_choice(row):
    rgb, thermal = row["rgb"]["candidate"], row["thermal"]["candidate"]
    return rgb if rgb["objectness"] > thermal["objectness"] else thermal


def benchmark(run, pairs=512, passes=5, warmup=32):
    marker, models = run.frozen()
    contract = {"plan": run.id, "stage": "matched-cpu-timing", "selection": digest(marker),
                "pairs": pairs, "passes": passes, "warmup": warmup,
                "code": digest(Path(__file__).read_text())}
    with tuning.publish(run.output / "timings", contract) as staging:
        if staging is None:
            return
        task = next(task for task in run.conditions("val") if task["condition"] == "clean")
        rows = [row for row in tuning.cached_rows(task, run.body)
                if all(row[s]["candidate"] is not None for s in ("rgb", "thermal"))]
        sampled = [rows[i] for i in validation_sample(rows, cap=pairs)]
        del rows
        names = [name for name in (*REFERENCES, *(f"{r}-{v}" for r in REFERENCES for v in VARIANTS),
                                   "full_mlp", "joint_clean_mlp", "joint_degraded_mlp") if name in models]
        predictors = {name: run.load_predictor(models[name], 11) for name in names}
        features = run.body["features"]
        scores, expected = evaluate(sampled, features, predictors)
        add_baselines(sampled, scores, expected)
        runners = {name: (lambda row, predict=predict: pick_box(row, features, predict))
                   for name, predict in {"spatial_rule": None, **predictors}.items()}
        runners["objectness_rule"] = objectness_choice
        for name, predict in runners.items():
            decisions = [predict(row) is row["rgb"]["candidate"] for row in sampled]
            np.testing.assert_array_equal(decisions, expected["rgb_" + name], err_msg=name)
        rng = np.random.default_rng(11)
        times = {name: [] for name in runners}
        for repeat in range(passes):
            order = rng.permutation(len(sampled))
            for name in rng.permutation(list(runners)):
                predict = runners[name]
                for i in order[:warmup]:
                    predict(sampled[i])
                for i in order:
                    start = perf_counter_ns()
                    predict(sampled[i])
                    times[name].append(perf_counter_ns() - start)
        atomic_write_json(staging / "report.json", {
            "methods": {name: statistics(values) for name, values in times.items()},
            "samples_ns": times, "seed": 11, "cpu": os.environ.get("TIMING_CPU"),
            "passes": passes, "warmup": warmup, "pairs": len(sampled),
            "sample_keys": [row["key"] for row in sampled], "cache_sha256": task["hash"],
            "scope": "Single pair with two cached candidates. Includes feature preparation, inference and routing.",
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        benchmark(production(args.output.resolve()))
