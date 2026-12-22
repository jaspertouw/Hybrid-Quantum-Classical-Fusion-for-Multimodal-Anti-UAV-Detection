"""Score frozen box selectors on one verified cache condition or the local pilot."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from src.thesis_experiments.box_selection import NeuralBoxSelector
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.jobs import task_lock, verify_files
from src.thesis_experiments.models import ClassicalModel
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.selector_evaluation import evaluate


def load_predictors(frozen, models):
    original = read_json(frozen / "FROZEN.json")
    fitted = read_json(models / "fit.json")
    if original["features"] != fitted["features"]:
        raise ValueError("Feature transform mismatch")
    predictors = {}
    for name in original["selectors"]:
        path = frozen / (name + ".pt")
        if sha256_file(path) != original["files"][path.name]:
            raise ValueError(f"Checkpoint mismatch: {path}")
        config = original.get("configurations", {}).get(name)
        net = NeuralBoxSelector(**config) if config is not None else NeuralBoxSelector(name.split("_")[0])
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        predictors[name] = lambda x, model=net: model.predict_proba(x)[:, 1]
    verify_files(models, fitted)
    for filename in fitted["files"]:
        model = ClassicalModel.load(models / filename)
        predictors[Path(filename).stem] = lambda x, model=model: model.predict(x)[0]
    return original["features"], predictors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "models", "frozen", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache-hash", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if sha256_file(args.cache / "COMPLETED.json") != args.cache_hash:
        raise ValueError("Cache manifest mismatch")
    plan = {"cache": args.cache_hash, "split": args.split, "condition": args.condition,
            "models": sha256_file(args.models / "fit.json"), "frozen": sha256_file(args.frozen / "FROZEN.json"),
            "scorer": sha256_file(ROOT / "src/thesis_experiments/selector_evaluation.py")}
    args.output.mkdir(parents=True, exist_ok=True)
    with task_lock(args.output / ".lock", str(plan)):
        marker = args.output / "COMPLETED.json"
        if marker.exists():
            previous = read_json(marker)
            if previous["plan"] != plan:
                raise ValueError("Conflicting existing result")
            verify_files(args.output, previous)
            return
        start = perf_counter()
        features, predictors = load_predictors(args.frozen, args.models)
        rows = [r for r in iter_cache(args.cache, expected_split=args.split)
                if r["condition"] == args.condition]
        report, predictions = evaluate(rows, features, predictors, heldout=args.split == "test")
        np.savez_compressed(args.output / "frames.npz", **predictions)
        report.update(plan=plan, seconds=perf_counter()-start)
        atomic_write_json(args.output / "report.json", report)
        files = {f: sha256_file(args.output / f) for f in ("frames.npz", "report.json")}
        atomic_write_json(marker, {"plan": plan, "files": files})
        print(f"{len(rows)} pairs, {int(sum(report['support']['both']))} two-box decisions, "
              f"{report['seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
