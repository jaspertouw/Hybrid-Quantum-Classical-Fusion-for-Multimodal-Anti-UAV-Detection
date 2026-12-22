"""Time the frozen RGB–thermal detector and box-selection pipeline on one GPU."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
import torch

from scripts.successor.benchmark_box_selectors import pick_box, statistics
from scripts.successor.build_detector_cache import Engine
from scripts.successor.extract_validation_candidates import _candidate_record
from scripts.successor.score_main_selectors import load_predictors
from lib.models.yolo_evidential.postprocess import select_successor_batch
from src.thesis_experiments.detector_cache import SENSORS, iter_cache
from src.thesis_experiments.detector_contract import load_detector_pair, load_phase2_manifest
from src.thesis_experiments.detector_preprocessing import prepare_image
from src.thesis_experiments.features import validation_sample
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.selector_evaluation import evaluate
from yolov5.utils.augmentations import letterbox


def image_paths(manifest, derived_root, rows):
    remaining = {row["key"] for row in rows}
    paths = {}
    with manifest.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["key"] in remaining:
                paths[row["key"]] = tuple(derived_root / row[sensor]["image"] for sensor in SENSORS)
                remaining.remove(row["key"])
            if not remaining:
                break
    if remaining:
        raise ValueError(f"{len(remaining)} sampled keys are absent from the image manifest")
    return paths


def prepare_encoded_image(encoded, stride):
    """Apply the canonical BGR decode and per-image letterbox to in-memory bytes."""
    original = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError("Unreadable encoded detector image")
    image, ratio, pad = letterbox(original, 640, stride=stride, auto=True)
    chw = np.ascontiguousarray(image.transpose(2, 0, 1)[::-1])
    return chw, (original.shape[:2], (ratio, pad))


def process_pair(row, inputs, models, strides, features, predict):
    start = perf_counter_ns()
    prepared = [prepare_encoded_image(image, stride) for image, stride in zip(inputs, strides)]
    ready = perf_counter_ns()
    candidates = []
    for (pixels, geometry), model in zip(prepared, models):
        image = torch.from_numpy(pixels).unsqueeze(0).to("cuda:0").float().div_(255.0)
        output = model(image)
        candidate = select_successor_batch(output[0], output[4])[0]
        candidates.append(None if candidate is None else _candidate_record(candidate, image[0], geometry)[0])
    torch.cuda.synchronize()
    detected = perf_counter_ns()
    rgb, thermal = candidates
    both = rgb is not None and thermal is not None
    if both:
        live = {**row, "rgb": {"candidate": rgb}, "thermal": {"candidate": thermal}}
        selected = pick_box(live, features, predict)
    else:
        selected = rgb if rgb is not None else thermal
    finished = perf_counter_ns()
    return candidates, selected, (ready - start, detected - ready, finished - detected, finished - start)


def benchmark(args):
    if sklearn.__version__ != "1.5.2":
        raise ValueError(f"Frozen classical predictors require scikit-learn 1.5.2, got {sklearn.__version__}")
    clean = next(row for row in read_json(args.main / "plan.json")
                 if (row["split"], row["condition"]) == ("val", "clean"))
    cache_hash = sha256_file(args.cache / "COMPLETED.json")
    if cache_hash != clean["hash"]:
        raise ValueError("Cache does not match the main run's clean validation cache")
    rows = list(iter_cache(args.cache, expected_split="val"))
    if len(rows) != clean["rows"] or any(row["condition"] != "clean" for row in rows):
        raise ValueError("Unexpected validation cache contents")
    sampled = [rows[i] for i in validation_sample(rows, cap=args.pairs)]
    del rows

    phase2 = load_phase2_manifest(args.phase2, repository=args.source)
    pair = load_detector_pair(Path(phase2["detector_pair"]["path"]))
    paths = image_paths(Path(phase2["development_manifest"]["path"]), args.derived, sampled)
    engine = Engine(pair, args.derived, args.threads)
    models = [engine.models[sensor] for sensor in SENSORS]
    strides = [int(model.stride.max()) for model in models]
    inputs = {key: tuple(np.frombuffer(path.read_bytes(), dtype=np.uint8) for path in pair_paths)
              for key, pair_paths in paths.items()}
    for row in sampled[:args.warmup]:
        for path, encoded, stride in zip(paths[row["key"]], inputs[row["key"]], strides):
            reference, _, reference_geometry = prepare_image(path, 640, stride)
            prepared, geometry = prepare_encoded_image(encoded, stride)
            np.testing.assert_array_equal(prepared, reference, err_msg=str(path))
            if geometry != reference_geometry:
                raise ValueError(f"Image geometry differs for {path}")
    features, predictors = load_predictors(args.main / "frozen", args.main / "models")
    decisions = {"spatial_rule": None, **{name: predictors[name] for name in
                 ("mlp_11", "svm_11", "forest_11", "vqc_11")}}
    _, expected = evaluate(sampled, features, {name: p for name, p in decisions.items() if p is not None})
    numpy_rng = np.random.default_rng(11)
    results = {name: [] for name in decisions}
    print(f"Timing {len(sampled)} validation pairs on {engine.hardware['gpu']}", flush=True)

    with torch.inference_mode(), threadpool_limits(limits=args.threads):
        for repeat in range(args.repeats):
            pair_order = numpy_rng.permutation(len(sampled))
            for name in numpy_rng.permutation(list(decisions)):
                for index in pair_order[:args.warmup]:
                    row = sampled[index]
                    process_pair(row, inputs[row["key"]], models, strides, features, decisions[name])
                for index in pair_order:
                    row = sampled[index]
                    candidates, selected, times = process_pair(
                        row, inputs[row["key"]], models, strides, features, decisions[name],
                    )
                    expected_anchors = [row[sensor]["candidate"]["anchor_index"]
                                        if row[sensor]["candidate"] is not None else None for sensor in SENSORS]
                    anchors = [candidate["anchor_index"] if candidate is not None else None
                               for candidate in candidates]
                    choice_rgb = selected is not None and selected is candidates[0]
                    if anchors != expected_anchors or choice_rgb != expected["rgb_" + name][index]:
                        raise ValueError(f"Single-pair pipeline disagrees with cached scoring on {row['key']} ({name})")
                    results[name].append((times, all(candidate is not None for candidate in candidates)))
                print(f"Repetition {repeat + 1}/{args.repeats}: {name} complete", flush=True)

    report = {}
    for name, samples in results.items():
        stages = np.array([times for times, _ in samples])
        both = np.array([two for _, two in samples])
        report[name] = {
            "decode_and_prepare": statistics(stages[:, 0]),
            "detectors_and_candidate_extraction": statistics(stages[:, 1]),
            "selector_two_candidates": statistics(stages[both, 2]),
            "end_to_end": statistics(stages[:, 3]),
            "pairs_within_40ms_percent": float(100 * np.mean(stages[:, 3] <= 40_000_000)),
        }
    return {
        "scope": "One clean validation pair at a time, from decoding both prepared images held in "
                 "memory through returning the original selected box. Both detectors run sequentially "
                 "on the GPU and the selector runs on the CPU. Excludes disk reads, camera "
                 "acquisition, model loading and scoring.",
        "hardware": engine.hardware,
        "cpu": args.cpu,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "sklearn": sklearn.__version__,
        "threads": args.threads,
        "repetitions": args.repeats,
        "warmup_per_method_per_repetition": min(args.warmup, len(sampled)),
        "pairs": len(sampled),
        "sequences": len({row["sequence"] for row in sampled}),
        "sample_keys": [row["key"] for row in sampled],
        "cache_sha256": cache_hash,
        "detector_pair_sha256": pair.manifest_sha256,
        "model_fit_sha256": sha256_file(args.main / "models/fit.json"),
        "frozen_sha256": sha256_file(args.main / "frozen/FROZEN.json"),
        "benchmark_source_sha256": sha256_file(Path(__file__)),
        "selector_parity": "All timed detector anchors and sensor choices matched cached scoring.",
        "methods": report,
        "samples": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "phase2", "cache", "derived", "main", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--pairs", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.pairs, args.repeats, args.threads) < 1 or args.warmup < 0:
        parser.error("Use positive pair, repetition and thread counts and a nonnegative warm-up count")
    if args.output.exists():
        parser.error("Choose a new timing output path")
    torch.set_num_interop_threads(1)
    atomic_write_json(args.output, benchmark(args))


if __name__ == "__main__":
    main()
