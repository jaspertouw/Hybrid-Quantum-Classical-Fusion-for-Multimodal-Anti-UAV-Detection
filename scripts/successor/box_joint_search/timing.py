"""Time the frozen clean- and degraded-validation winners on the archived timing inputs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits
import sklearn
import torch

from joint_search import load_run
from scripts.successor import box_selection_tuning as tuning
from scripts.successor.benchmark_box_selectors import pick_box, statistics
from src.thesis_experiments.detector_cache import SENSORS, digest
from src.thesis_experiments.features import validation_sample
from src.thesis_experiments.io import atomic_write_json
from src.thesis_experiments.selector_evaluation import evaluate


def timing_catalog(regimes):
    return {f"{objective}-{role}": regime["winners"][role]
            for objective, regime in regimes.items() for role in ("vqc", "classical")}


def pipeline_inputs(project, sampled):
    import cv2
    from scripts.successor.benchmark_box_pipeline import image_paths, prepare_encoded_image, process_pair
    from scripts.successor.build_detector_cache import Engine
    from src.thesis_experiments.detector_contract import load_detector_pair, load_phase2_manifest
    from src.thesis_experiments.detector_preprocessing import prepare_image

    source = project / "outputs/full-validation-extraction-v1/source"
    derived = project / "data/derived/yolo_inherited_v1"
    phase2 = load_phase2_manifest(project / "outputs/manifests/phase2_completion_v1.json", repository=source)
    pair = load_detector_pair(Path(phase2["detector_pair"]["path"]))
    engine = Engine(pair, derived, 2)
    models = [engine.models[sensor] for sensor in SENSORS]
    strides = [int(model.stride.max()) for model in models]
    paths = image_paths(Path(phase2["development_manifest"]["path"]), derived, sampled)
    encoded = {key: tuple(np.frombuffer(path.read_bytes(), dtype=np.uint8) for path in images)
               for key, images in paths.items()}
    for row in sampled[:24]:
        for path, buffer, stride in zip(paths[row["key"]], encoded[row["key"]], strides):
            prepared, geometry = prepare_encoded_image(buffer, stride)
            reference, _, ref_geometry = prepare_image(path, 640, stride)
            np.testing.assert_array_equal(prepared, reference, err_msg=str(path))
            if geometry != ref_geometry:
                raise ValueError(f"Image geometry differs for {path}")

    def process(row, features, predict):
        candidates, selected, intervals = process_pair(row, encoded[row["key"]], models, strides, features, predict)
        actual_anchors = [item["anchor_index"] if item is not None else None for item in candidates]
        expected_anchors = [row[sensor]["candidate"]["anchor_index"] if row[sensor]["candidate"] is not None else None
                            for sensor in SENSORS]
        if actual_anchors != expected_anchors:
            raise ValueError(f"Detector does not replay the cached anchors on {row['key']}")
        return selected is not None and selected is candidates[0], intervals, all(x is not None for x in candidates)

    return process, {**engine.hardware, "opencv": cv2.__version__, "detector_pair_sha256": pair.manifest_sha256}


def cpu_pair(row, features, predict):
    start = perf_counter_ns()
    selected = pick_box(row, features, predict)
    elapsed = perf_counter_ns() - start
    return selected is row["rgb"]["candidate"], (elapsed,), True


def summarize_timings(samples, pipeline):
    raw = np.asarray([times for times, _ in samples])
    if not pipeline:
        return statistics(raw[:, 0])
    both = np.asarray([flag for _, flag in samples])
    return {"end_to_end": statistics(raw[:, 3]), "two_candidate_selector": statistics(raw[both, 2]),
            "within_40ms_percent": float(100 * np.mean(raw[:, 3] <= 40_000_000)),
            "two_candidate_within_40ms_percent": float(100 * np.mean(raw[both, 3] <= 40_000_000))}


def benchmark(run, pipeline, project):
    marker, selection = run.selection()
    roles = timing_catalog(selection["regimes"])
    task = next(task for task in run.conditions("val") if task["condition"] == "clean")
    folder = run.output / "timings" / ("a100" if pipeline else "cpu")
    contract = {"plan": run.id, "stage": "timing", "pipeline": pipeline, "selection": digest(marker),
                "source": digest({"script": Path(__file__).read_text()})}
    with tuning.publish(folder, contract) as staging:
        if staging is None:
            return
        rows = tuning.cached_rows(task, run.body)
        if not pipeline:
            rows = [row for row in rows if all(row[s]["candidate"] is not None for s in SENSORS)]
        count, passes, warmup = (192, 3, 24) if pipeline else (512, 5, 32)
        sampled = [rows[i] for i in validation_sample(rows, cap=count)]
        del rows
        features = run.body["features"]
        predictors = {name: run.load_predictor(selection["models"][name], 11) for name in set(roles.values())}
        predictors = dict(sorted(predictors.items()))
        _, expected = evaluate(sampled, features, predictors)
        decisions = {"spatial_rule": None, **predictors}
        process, hardware = pipeline_inputs(project, sampled) if pipeline else (cpu_pair, {})
        rng = np.random.default_rng(11)
        results = {name: [] for name in decisions}
        with torch.inference_mode():
            for repeat in range(passes):
                order = rng.permutation(len(sampled))
                for name in rng.permutation(list(decisions)):
                    for index in order[:warmup]:
                        process(sampled[index], features, decisions[name])
                    for index in order:
                        rgb, times, both = process(sampled[index], features, decisions[name])
                        if rgb != expected["rgb_" + name][index]:
                            raise ValueError(f"Timed choice differs on {sampled[index]['key']} ({name})")
                        results[name].append((times, both))
                print(f"Timing pass {repeat + 1}/{passes} complete", flush=True)
        atomic_write_json(staging / "report.json", {
            "pipeline": pipeline, "gpu": hardware, "cpu": os.environ.get("TIMING_CPU"),
            "num_threads": 2, "torch": torch.__version__, "job": os.environ.get("SLURM_JOB_ID"),
            "selector_seed": 11, "roles": roles, "repetitions": passes, "warmup": warmup,
            "sample_keys": [row["key"] for row in sampled], "cache_sha256": task["hash"],
            "scope": ("In-memory decode through output with two sequential A100 detector passes" if pipeline
                      else "Feature preparation, exact CPU inference and routing for cached two-candidate pairs"),
            "methods": {name: summarize_timings(data, pipeline) for name, data in results.items()},
            "samples": results,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("cpu", "a100"))
    args = parser.parse_args()
    pipeline = args.mode == "a100"
    if sklearn.__version__ != "1.5.2":
        raise ValueError(f"Expected scikit-learn 1.5.2, got {sklearn.__version__}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        run = load_run(args.output.resolve(), check_version=not pipeline)
        benchmark(run, pipeline, run.base.parents[1])


if __name__ == "__main__":
    main()
