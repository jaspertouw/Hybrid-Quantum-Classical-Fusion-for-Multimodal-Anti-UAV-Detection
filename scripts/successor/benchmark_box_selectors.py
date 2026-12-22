"""Measure single-pair box-selection latency using the final fitted selectors."""

import argparse
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
import torch

from scripts.successor.score_main_selectors import load_predictors
from src.thesis_experiments.detector_cache import digest, iter_cache
from src.thesis_experiments.features import transform_features, validation_sample
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.selector_evaluation import evaluate


def pick_box(row, features, predict):
    """Return one original candidate with the same threshold and ties as the scorer."""
    rgb = row["rgb"]["candidate"]
    thermal = row["thermal"]["candidate"]
    spatial_rgb = rgb["spatial_uncertainty_corrected"] < thermal["spatial_uncertainty_corrected"]
    if predict is None:
        return rgb if spatial_rgb else thermal
    _, normalized, _ = transform_features([row], features)
    probability = predict(normalized)[0]
    choose_rgb = probability > 0.5 or (probability == 0.5 and spatial_rgb)
    return rgb if choose_rgb else thermal


def statistics(times_ns):
    times_ms = np.asarray(times_ns) / 1e6
    return {
        "decisions": len(times_ms),
        "mean_ms": float(times_ms.mean()),
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "decisions_per_second": float(1000 / times_ms.mean()),
    }


def benchmark(args):
    clean = next(row for row in read_json(args.plan)
                 if (row["split"], row["condition"]) == ("val", "clean"))
    cache_hash = sha256_file(args.cache / "COMPLETED.json")
    if cache_hash != clean["hash"]:
        raise ValueError("Cache does not match the main run's clean validation cache")
    rows = list(iter_cache(args.cache, expected_split="val"))
    if len(rows) != clean["rows"] or any(row["condition"] != "clean" for row in rows):
        raise ValueError("Unexpected validation cache contents")
    eligible = [row for row in rows
                if all(row[sensor]["candidate"] is not None for sensor in ("rgb", "thermal"))]
    sampled = [eligible[i] for i in validation_sample(eligible, cap=args.pairs)]
    del rows, eligible
    features, predictors = load_predictors(args.frozen, args.models)
    decisions = {"spatial_rule": None, **predictors}
    print(f"Timing {len(sampled)} validation pairs across {len(decisions)} fitted or fixed rules", flush=True)

    # Check single-pair outcomes against the main run's batched scorer.
    _, expected = evaluate(sampled, features, predictors)
    for name, predict in decisions.items():
        actual = [pick_box(row, features, predict) is row["rgb"]["candidate"] for row in sampled]
        np.testing.assert_array_equal(actual, expected["rgb_" + name], err_msg=name)

    rng = np.random.default_rng(11)
    samples = {name: [] for name in decisions}
    for _ in range(args.repeats):
        pair_order = rng.permutation(len(sampled))
        for name in rng.permutation(list(decisions)):
            predict = decisions[name]
            for index in pair_order[:args.warmup]:
                pick_box(sampled[index], features, predict)
            for index in pair_order:
                row = sampled[index]
                start = perf_counter_ns()
                pick_box(row, features, predict)
                samples[name].append(perf_counter_ns() - start)

    methods = {}
    for method in ("spatial_rule", "mlp", "svm", "forest", "vqc"):
        fits = {name: times for name, times in samples.items()
                if name == method or name.startswith(method + "_")}
        pooled = [duration for times in fits.values() for duration in times]
        methods[method] = {**statistics(pooled), "fits": {name: statistics(times) for name, times in fits.items()}}
    return {
        "scope": "Single RGB–thermal pair with two cached candidates. Includes feature preparation, "
                 "model inference and returning the selected candidate. Excludes detectors, storage, "
                 "model loading and evaluation. VQC runs in exact CPU simulation.",
        "machine": args.machine,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "threads": args.threads,
        "repetitions": args.repeats,
        "warmup_per_fit_per_repetition": min(args.warmup, len(sampled)),
        "pairs": len(sampled),
        "sequences": len({row["sequence"] for row in sampled}),
        "sample_keys": [row["key"] for row in sampled],
        "sample_keys_sha256": digest([row["key"] for row in sampled]),
        "cache_sha256": cache_hash,
        "model_fit_sha256": sha256_file(args.models / "fit.json"),
        "frozen_sha256": sha256_file(args.frozen / "FROZEN.json"),
        "benchmark_source_sha256": sha256_file(Path(__file__)),
        "selector_parity": "All single-pair choices matched batched evaluation",
        "methods": methods,
        "samples_ns": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "cache", "frozen", "models", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--machine", required=True, help="CPU model or cluster node description")
    parser.add_argument("--pairs", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.pairs, args.repeats, args.threads) < 1 or args.warmup < 0:
        parser.error("Use positive pair, repetition and thread counts and a nonnegative warm-up count")
    if args.output.exists():
        parser.error("Choose a new timing output path")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=args.threads):
        report = benchmark(args)
    atomic_write_json(args.output, report)
    for name, result in report["methods"].items():
        print(f"{name:12} {result['median_ms']:9.4f} ms median  {result['p95_ms']:9.4f} ms p95")


if __name__ == "__main__":
    main()
