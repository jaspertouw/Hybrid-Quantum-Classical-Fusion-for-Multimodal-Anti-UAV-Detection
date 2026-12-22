"""Evaluate all nonempty subsets of paired RGB–thermal detector feature types."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.successor import box_selection_tuning as tuning
from scripts.successor.summarize_main_selectors import summarize
from src.thesis_experiments.box_selection import NeuralBoxSelector
from src.thesis_experiments.detector_cache import FEATURE_ORDER, digest
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.jobs import verify_files
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.selector_evaluation import evaluate


BASE_RUN = Path("/projects/prjs2348/mm-uav-threat-detection/outputs/box-selection-tuning-extended-v1")
BASE_PLAN = "f0473ffcbf4425e5fa69b2669fb8b6cf85cfe5e6094a4bb12d7683f03fc57700"
BASE_SELECTION = "3deffeb2267d4d66f0671925b2890b9a9f5124028c90b880074b835057756ee8"
GROUPS = ("belief", "semantic", "objectness", "spatial")
FAMILIES = ("mlp", "vqc")
FULL = ("full", GROUPS)
REDUCED = tuple(("-".join(groups), groups) for size in (1, 2, 3) for groups in combinations(GROUPS, size))


def fit_key(family, subset, seed):
    return f"{family}-{subset}_{seed}"


def mask_features(inputs, groups):
    """Retain the same eight input positions and use the scaled midpoint for omitted values."""
    enabled = [group in groups for group in GROUPS] * 2
    return np.where(enabled, inputs, 0.5)


class Experiment:
    def __init__(self, base, output, plan, frozen_digest):
        self.base = base
        self.output = output
        self.plan = plan
        self.body = plan["body"]
        self.seeds = self.body["protocol"]["seeds"]
        self.baseline = read_json(base / "selected" / "selection.json")["selected"]
        self.frozen = read_json(base / "selected" / "frozen" / "FROZEN.json")
        self.training = tuning.completed(base / "training", {"plan": plan["id"], "stage": "training"})
        self.id = digest({"plan": plan["id"], "baseline": frozen_digest, "training": digest(self.training),
                          "code": sha256_file(Path(__file__)), "subsets": REDUCED, "masked_value": 0.5})

    def conditions(self, split):
        return tuning.condition_tasks(self.plan, split)

    def preflight(self, split):
        if split == "test":
            self.selection()
        for task in self.conditions(split):
            path = tuning.cache_path(task) / "COMPLETED.json"
            if sha256_file(path) != task["hash"]:
                raise ValueError(f"Cache manifest differs: {path}")
        print(f"Verified {len(self.conditions(split))} {split} cache manifests.", flush=True)

    def trial(self, family, subset):
        return {"id": f"{family}-{subset}", "family": family, "settings": self.baseline[family]["trial"]["settings"]}

    def fit_location(self, family, subset, groups):
        trial = self.trial(family, subset)
        folder = self.output / "fits" / trial["id"]
        contract = {"plan": self.id, "trial": trial, "groups": list(groups),
                    "epoch": self.baseline[family]["epoch"], "seeds": self.seeds}
        return folder, contract

    def fit(self, index):
        family, (subset, groups) = [(f, s) for f in FAMILIES for s in REDUCED][index]
        trial = self.trial(family, subset)
        folder, contract = self.fit_location(family, subset, groups)
        with tuning.publish(folder, contract) as staging:
            if staging is None:
                return
            with np.load(self.base / "training" / "sample.npz", allow_pickle=False) as data:
                inputs = mask_features(data["features"], groups)
                labels = data["labels"]
            protocol = {**self.body["protocol"], "epochs": [contract["epoch"]]}
            results = {}
            for seed in self.seeds:
                results[str(seed)] = tuning.neural_fit(trial, seed, protocol, inputs, labels, staging)
                print(f"{trial['id']} / {seed}: {results[str(seed)]['fit_seconds']:.1f} s", flush=True)
            atomic_write_json(staging / "fit.json", results)

    def fit_markers(self):
        return {f"{family}/{subset}": tuning.completed(*self.fit_location(family, subset, groups))
                for family in FAMILIES for subset, groups in REDUCED}

    def predictors(self, candidates):
        for family, options in candidates.items():
            for subset, groups in options:
                trial = self.trial(family, subset)
                for seed in self.seeds:
                    baseline_name = f"{family}_{seed}"
                    architecture = self.frozen["configurations"][baseline_name]
                    if subset == "full":
                        path = self.base / "selected" / "frozen" / f"{baseline_name}.pt"
                    else:
                        name = tuning.fit_name(trial, self.baseline[family]["epoch"], seed)
                        path = self.output / "fits" / trial["id"] / f"{name}.pt"
                    yield fit_key(family, subset, seed), self.predictor(path, architecture, groups)

    @staticmethod
    def predictor(path, architecture, groups):
        def predict(inputs):
            model = NeuralBoxSelector(**architecture)
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            return model.predict_proba(mask_features(inputs, groups))[:, 1]
        return predict

    def score_location(self, task, artifact):
        return (self.output / task["split"] / task["condition"],
                {"plan": self.id, "task": task, "models": artifact})

    def score(self, split, index):
        if split == "val":
            artifact = digest(self.fit_markers())
            candidates = {family: (*REDUCED, FULL) for family in FAMILIES}
        else:
            marker, selection = self.selection()
            artifact = digest(marker)
            lookup = dict(REDUCED)
            candidates = {family: [(name, lookup[name]) for name in selection["winners"][family].values()] + [FULL]
                          for family in FAMILIES}
        task = self.conditions(split)[index]
        with tuning.publish(*self.score_location(task, artifact)) as staging:
            if staging is None:
                return
            start = perf_counter()
            rows = tuning.cached_rows(task, self.body)
            report, _ = evaluate(rows, self.body["features"], dict(self.predictors(candidates)),
                                 heldout=(split == "test"), keep_predictions=False)
            atomic_write_json(staging / "scores.json", report)
            print(f"{split} / {task['condition']}: {len(rows):,} pairs in {perf_counter() - start:.1f} s", flush=True)

    def reports(self, split, artifact):
        reports = {}
        for task in self.conditions(split):
            folder, contract = self.score_location(task, artifact)
            tuning.completed(folder, contract)
            reports[task["condition"]] = read_json(folder / "scores.json")
        return reports

    def freeze(self):
        artifact = digest(self.fit_markers())
        reports = self.reports("val", artifact)
        degraded = [result for condition, result in reports.items() if condition != "clean"]
        contract = {"plan": self.id, "stage": "freeze", "fits": artifact, "validation": digest(reports)}
        with tuning.publish(self.output / "selected", contract) as staging:
            if staging is None:
                return
            scores, winners = {}, {}
            for family in FAMILIES:
                scores[family] = {}
                for subset, groups in (*REDUCED, FULL):
                    names = [fit_key(family, subset, seed) for seed in self.seeds]
                    clean = float(np.mean([reports["clean"]["methods"][name]["edtc"] for name in names]))
                    mean = float(np.mean([report["methods"][name]["edtc"]
                                          for report in degraded for name in names]))
                    scores[family][subset] = {"groups": groups, "clean": clean, "degraded": mean}
                for key in ("clean", "degraded"):
                    if not np.isclose(scores[family]["full"][key], self.baseline[family][f"{key}_edtc"],
                                      rtol=0, atol=1e-8):
                        raise ValueError(f"Full-feature validation replay failed for {family} on {key}")
                winners[family] = {str(size): max((name for name, groups in REDUCED if len(groups) == size),
                                                  key=lambda name: scores[family][name]["degraded"])
                                   for size in (1, 2, 3)}
            atomic_write_json(staging / "selection.json", {"scores": scores, "winners": winners,
                                                           "test_used_for_selection": False})
            print(f"Frozen validation winners: {winners}", flush=True)

    def selection(self):
        folder = self.output / "selected"
        marker = read_json(folder / "COMPLETED.json")
        contract = marker["contract"]
        if (contract["plan"] != self.id or contract["stage"] != "freeze"
                or contract["fits"] != digest(self.fit_markers())):
            raise ValueError("Frozen feature selection does not match the current fits")
        verify_files(folder, marker)
        return marker, read_json(folder / "selection.json")

    def report(self):
        marker, selection = self.selection()
        reports = self.reports("test", digest(marker))
        degraded = [value for key, value in reports.items() if key != "clean"]
        families = sorted({key.rsplit("_s", 1)[0] for key in reports if key != "clean"})
        conditions = {"clean": [reports["clean"]], "degraded": degraded}
        for family in families:
            conditions[family] = [value for key, value in reports.items() if key.rsplit("_s", 1)[0] == family]
        summary = {}
        for family, winners in selection["winners"].items():
            # The shared bootstrap uses the key 'vqc' for its reference. Here the reference
            # is the full-feature model of the same family, including for MLP comparisons.
            methods = {"vqc": [fit_key(family, "full", seed) for seed in self.seeds]}
            methods.update({name: [fit_key(family, name, seed) for seed in self.seeds]
                            for name in winners.values()})
            summary[family] = {}
            for key, group in conditions.items():
                result = summarize(group, families=methods, include_fits=True)
                for metric in result["metrics"].values():
                    metric["means"]["full"] = metric["means"].pop("vqc")
                    metric["full_minus_subset"] = metric.pop("vqc_minus")
                summary[family][key] = result
        contract = {"plan": self.id, "stage": "report", "selection": digest(marker), "test_scores": digest(reports)}
        with tuning.publish(self.output / "results", contract) as staging:
            if staging is not None:
                atomic_write_json(staging / "summary.json", {"selection": selection, "test": summary,
                    "interval_scope": "Paired sequence bootstrap, conditional on fitted seeds and the previously examined test benchmark."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("preflight-val", "fit", "val", "freeze", "preflight-test", "test", "report"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        plan = tuning.load_plan(BASE_RUN)
        frozen_digest = digest(tuning.selected_marker(BASE_RUN, plan))
        if plan["id"] != BASE_PLAN or frozen_digest != BASE_SELECTION:
            raise ValueError("Expected the archived extended-tuning plan and selected checkpoints")
        if tuple(plan["body"]["features"]["feature_order"]) != tuple(FEATURE_ORDER):
            raise ValueError("Feature order differs from the original scaler")
        run = Experiment(BASE_RUN, args.output, plan, frozen_digest)
        limits = {"fit": len(FAMILIES) * len(REDUCED), "val": len(run.conditions("val")),
                  "test": len(run.conditions("test"))}
        if args.stage in limits:
            if args.index is None or not 0 <= args.index < limits[args.stage]:
                parser.error("Task index outside the sealed design")
            if args.stage == "fit":
                run.fit(args.index)
            else:
                run.score(args.stage, args.index)
        elif args.stage.startswith("preflight-"):
            run.preflight(args.stage.removeprefix("preflight-"))
        else:
            {"freeze": run.freeze, "report": run.report}[args.stage]()


if __name__ == "__main__":
    main()
