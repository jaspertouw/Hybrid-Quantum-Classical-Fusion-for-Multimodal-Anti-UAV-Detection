"""Small joint feature and hyperparameter search with two validation objectives."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from feature_subsets import BASE_PLAN, BASE_RUN, BASE_SELECTION, Experiment, FAMILIES, FULL, REDUCED, mask_features
from scripts.successor import box_selection_tuning as tuning
from scripts.successor.summarize_main_selectors import summarize
from src.thesis_experiments.box_selection import NeuralBoxSelector
from src.thesis_experiments.detector_cache import digest
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.jobs import verify_files
from src.thesis_experiments.models import ClassicalModel
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.selector_evaluation import evaluate


OBJECTIVES = ("clean", "degraded")
EPOCHS = (30, 60)
OPTIONS = {
    "mlp": tuple({"widths": [width], "learning_rate": rate} for width, rate in product((8, 16), (0.01, 0.03))),
    "vqc": tuple({"depth": depth, "learning_rate": rate} for depth, rate in product((2, 3), (0.01, 0.03))),
}
FIXED = ("spatial_rule", "rgb_priority", "thermal_priority")


def selection_table(candidates, scores):
    """Use only the requested validation objective, breaking ties in candidate order."""
    neural = [name for name, row in candidates.items() if row["family"] in FAMILIES]
    selected = {}
    for objective in OBJECTIVES:
        def score(name):
            return scores[name][objective]
        best_sizes, best_subsets, winners = {}, {}, {}
        for family in FAMILIES:
            options = [name for name in neural if candidates[name]["family"] == family]
            subset_names = list(dict.fromkeys(candidates[name]["subset"] for name in options))
            best_subsets[family] = {
                subset: max((name for name in options if candidates[name]["subset"] == subset), key=score)
                for subset in subset_names
            }
            best_sizes[family] = {
                str(size): max((name for name in options if len(candidates[name]["groups"]) == size), key=score)
                for size in (1, 2, 3, 4)
            }
            winners[family] = max(options, key=lambda name: (score(name), -len(candidates[name]["groups"])))
        for family in ("svm", "forest"):
            if f"{family}-{objective}" in candidates:
                winners[family] = f"{family}-{objective}"
        winners["classical"] = max((name for family, name in winners.items() if family != "vqc"), key=score)
        matched = sorted({candidates[name]["subset"] for sizes in best_sizes.values() for name in sizes.values()})
        selected[objective] = {"winners": winners, "by_size": best_sizes, "by_subset": best_subsets,
                               "matched": {subset: {family: best_subsets[family][subset] for family in FAMILIES}
                                           for subset in matched}}
    return selected


def test_catalog(regimes):
    return sorted({name for regime in regimes.values() for name in (
        *regime["winners"].values(),
        *(value for sizes in regime["by_size"].values() for value in sizes.values()),
        *(value for models in regime["matched"].values() for value in models.values()),
    )})


def constant_predictor(value):
    return lambda x: np.full(len(x), value, dtype=float)


def paired(reports, reference, comparator, seeds):
    def names(name):
        return [name] if name in FIXED else [f"{name}_{seed}" for seed in seeds]
    alias = "spatial_rule" if comparator == "spatial_rule" else "comparison"
    result = summarize(reports, families={"vqc": names(reference), alias: names(comparator)}, include_fits=True)
    for name in list(result["metrics"]):
        if name == "brier" and (reference in FIXED or comparator in FIXED):
            del result["metrics"][name]
            continue
        row = result["metrics"][name]
        row["means"] = {reference: row["means"]["vqc"], comparator: row["means"][alias]}
        row["reference_minus_comparator"] = row.pop("vqc_minus")[alias]
    return result


class JointSearch(Experiment):
    def __init__(self, base, output, plan, frozen_digest, *, options=OPTIONS, epochs=EPOCHS, reuse=True):
        super().__init__(base, output, plan, frozen_digest)
        self.options = options
        self.epochs = epochs
        self.archive = read_json(base / "selected" / "selection.json")
        self.trials = []
        archived_trials = list(tuning.trials(self.body["protocol"])) if reuse else []
        for family, (subset, groups) in product(FAMILIES, (*REDUCED, FULL)):
            for index, settings in enumerate(options[family]):
                old = next((t for t in archived_trials if t["family"] == family and t["settings"] == settings), None)
                trial = {"id": f"{family}-{subset}-{index}", "family": family, "settings": settings}
                self.trials.append({"trial": trial, "subset": subset, "groups": list(groups), "shard": index,
                                    "archived": old if subset == "full" else None})
        self.id = digest({"base": self.id, "code": sha256_file(Path(__file__)), "grid": self.trials, "epochs": epochs})
        self.new_trials = [record for record in self.trials if record["archived"] is None]
        self.shards = max(len(values) for values in options.values())

    def archive_fit(self, trial):
        folder = self.base / "fits" / trial["id"]
        contract = {"plan": self.plan["id"], "trial": trial, "sample": digest(self.training)}
        return folder, contract

    def joint_fit_location(self, record):
        if record["archived"]:
            return self.archive_fit(record["archived"])
        folder = self.output / "fits" / record["trial"]["id"]
        return folder, {"plan": self.id, "record": record, "epochs": list(self.epochs), "seeds": self.seeds}

    def fit(self, index):
        record = self.new_trials[index]
        folder, contract = self.joint_fit_location(record)
        with tuning.publish(folder, contract) as staging:
            if staging is None:
                return
            with np.load(self.base / "training" / "sample.npz", allow_pickle=False) as data:
                inputs = mask_features(data["features"], record["groups"])
                labels = data["labels"]
            protocol = {**self.body["protocol"], "epochs": self.epochs}
            results = {}
            for seed in self.seeds:
                results[str(seed)] = tuning.neural_fit(record["trial"], seed, protocol, inputs, labels, staging)
                print(f"{record['trial']['id']} / {seed}: {results[str(seed)]['fit_seconds']:.1f} s", flush=True)
            atomic_write_json(staging / "fit.json", results)

    def candidates(self, shard):
        candidates, manifests = {}, {}
        for record in self.trials:
            if record["shard"] != shard:
                continue
            folder, contract = self.joint_fit_location(record)
            verified = tuning.completed(folder, contract)
            trial = record["archived"] or record["trial"]
            manifests[record["trial"]["id"]] = digest(verified)
            info = read_json(folder / "fit.json")
            for epoch in self.epochs:
                name = f"{record['trial']['id']}-e{epoch}"
                files = {str(seed): folder / (tuning.fit_name(trial, epoch, seed) + ".pt") for seed in self.seeds}
                candidates[name] = self.candidate_record(
                    record["trial"], files, verified, subset=record["subset"], groups=record["groups"],
                    epoch=epoch, architecture=info[str(self.seeds[0])]["architecture"])
        return candidates, digest(manifests)

    @staticmethod
    def candidate_record(trial, paths, marker, **details):
        return {"family": trial["family"], "settings": trial["settings"],
                "files": {seed: {"path": str(path), "sha256": marker["files"][path.name]} for seed, path in paths.items()},
                **details}

    def classical_candidates(self):
        candidates, scores = {}, {}
        for family in ("svm", "forest"):
            for objective in OBJECTIVES:
                key = objective + "_edtc"
                if family not in self.archive.get("trials", {}):
                    continue
                chosen = max(self.archive["trials"][family], key=lambda record: record[key])
                trial = chosen["trial"]
                folder, contract = self.archive_fit(trial)
                marker = tuning.completed(folder, contract)
                name = f"{family}-{objective}"
                files = {str(seed): folder / (tuning.fit_name(trial, None, seed) + ".joblib") for seed in self.seeds}
                candidates[name] = self.candidate_record(trial, files, marker, subset="full", groups=list(FULL[1]), epoch=None)
                scores[name] = {objective: chosen[objective + "_edtc"] for objective in OBJECTIVES}
        return candidates, scores

    @staticmethod
    def load_predictor(candidate, seed):
        item = candidate["files"][str(seed)]
        path = Path(item["path"])
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Checkpoint differs: {path}")
        if candidate["family"] not in FAMILIES:
            model = ClassicalModel.load(path)
            return lambda x: model.predict(x)[0]
        model = NeuralBoxSelector(**candidate["architecture"])
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        groups = candidate["groups"]
        return lambda x: model.predict_proba(mask_features(x, groups))[:, 1]

    def predictors_for(self, candidates, names):
        for name in names:
            for seed in self.seeds:
                # A condition can be scored with one checkpoint loaded at a time for each call.
                def predict(x, candidate=candidates[name], seed=seed):
                    return self.load_predictor(candidate, seed)(x)
                yield f"{name}_{seed}", predict

    def validation_location(self, task, shard, model_digest):
        folder = self.output / "val" / task["condition"] / str(shard)
        return folder, {"plan": self.id, "task": task, "shard": shard, "models": model_digest}

    def validation(self, index):
        condition_index, shard = divmod(index, self.shards)
        task = self.conditions("val")[condition_index]
        candidates, model_digest = self.candidates(shard)
        with tuning.publish(*self.validation_location(task, shard, model_digest)) as staging:
            if staging is None:
                return
            start = perf_counter()
            rows = tuning.cached_rows(task, self.body)
            report, _ = evaluate(rows, self.body["features"], dict(self.predictors_for(candidates, candidates)),
                                 keep_predictions=False)
            mean = {name: float(np.mean([report["methods"][f"{name}_{seed}"]["edtc"] for seed in self.seeds]))
                    for name in candidates}
            atomic_write_json(staging / "edtc.json", mean)
            print(f"{task['condition']} / shard {shard}: {len(candidates)} candidates in {perf_counter() - start:.1f} s",
                  flush=True)

    def freeze(self):
        candidates, scores = self.classical_candidates()
        manifests = {}
        for shard in range(self.shards):
            shard_models, model_digest = self.candidates(shard)
            means = {}
            for task in self.conditions("val"):
                folder, contract = self.validation_location(task, shard, model_digest)
                marker = tuning.completed(folder, contract)
                manifests[f"{task['condition']}/{shard}"] = digest(marker)
                means[task["condition"]] = read_json(folder / "edtc.json")
            for name in shard_models:
                scores[name] = {"clean": means["clean"][name],
                                "degraded": float(np.mean([m[name] for k, m in means.items() if k != "clean"]))}
            candidates.update(shard_models)
        for family in FAMILIES:
            if "trial" not in self.baseline.get(family, {}):
                continue
            incumbent = self.baseline[family]
            name = next(name for name, c in candidates.items() if c["family"] == family and c["subset"] == "full"
                        and c["settings"] == incumbent["trial"]["settings"] and c["epoch"] == incumbent["epoch"])
            for objective in OBJECTIVES:
                if not np.isclose(scores[name][objective], incumbent[objective + "_edtc"], rtol=0, atol=1e-8):
                    raise ValueError(f"Full-feature replay failed for {family} on {objective}")
        regimes = selection_table(candidates, scores)
        contract = {"plan": self.id, "stage": "joint-freeze", "validation": digest(manifests)}
        with tuning.publish(self.output / "selected", contract) as staging:
            if staging is None:
                return
            atomic_write_json(staging / "selection.json", {"models": candidates, "validation": scores, "regimes": regimes,
                              "test_catalog": test_catalog(regimes), "test_used_for_selection": False})
            print({key: value["winners"] for key, value in regimes.items()}, flush=True)

    def selection(self):
        folder = self.output / "selected"
        marker = read_json(folder / "COMPLETED.json")
        if marker["contract"]["plan"] != self.id or marker["contract"]["stage"] != "joint-freeze":
            raise ValueError("Frozen experiment does not match the joint search")
        verify_files(folder, marker)
        return marker, read_json(folder / "selection.json")

    def test(self, index):
        marker, chosen = self.selection()
        task = self.conditions("test")[index]
        with tuning.publish(*self.score_location(task, digest(marker))) as staging:
            if staging is None:
                return
            predictors = dict(self.predictors_for(chosen["models"], chosen["test_catalog"]))
            predictors["rgb_priority"] = constant_predictor(1)
            predictors["thermal_priority"] = constant_predictor(0)
            rows = tuning.cached_rows(task, self.body)
            scores, _ = evaluate(rows, self.body["features"], predictors, heldout=True, keep_predictions=False)
            atomic_write_json(staging / "scores.json", scores)
            print(f"{task['condition']}: scored {len(predictors)} fitted and priority rules", flush=True)

    def report(self):
        marker, selection = self.selection()
        reports = self.reports("test", digest(marker))
        families = sorted({key.rsplit("_s", 1)[0] for key in reports if key != "clean"})
        groups = {"clean": [reports["clean"]], "degraded": [r for key, r in reports.items() if key != "clean"]}
        groups.update({family: [r for key, r in reports.items() if key.rsplit("_s", 1)[0] == family]
                       for family in families})
        outcomes = {}
        for objective, regime in selection["regimes"].items():
            vqc = regime["winners"]["vqc"]
            classical = regime["winners"]["classical"]
            main = {key: paired(rows, vqc, classical, self.seeds) for key, rows in groups.items()}
            fixed = {role: {key: {rule: paired(rows, name, rule, self.seeds) for rule in FIXED}
                            for key, rows in groups.items()}
                     for role, name in (("vqc", vqc), ("classical", classical))}
            matched = {key: {subset: paired(groups[key], choices["vqc"], choices["mlp"], self.seeds)
                             for subset, choices in regime["matched"].items()} for key in OBJECTIVES}
            by_size = {key: {family: {size: paired(groups[key], winners["4"], winner, self.seeds)
                                      for size, winner in winners.items() if size != "4"}
                             for family, winners in regime["by_size"].items()} for key in OBJECTIVES}
            outcomes[objective] = {"vqc_vs_classical": main, "fixed_rule_comparisons": fixed,
                                   "matched_subset_vqc_vs_mlp": matched, "full_vs_reduced": by_size}
        contract = {"plan": self.id, "stage": "joint-report", "selection": digest(marker), "test_scores": digest(reports)}
        with tuning.publish(self.output / "results", contract) as staging:
            if staging is not None:
                atomic_write_json(staging / "summary.json", {"regimes": selection["regimes"], "test": outcomes,
                    "timing_artifacts": ["timings/cpu/report.json", "timings/a100/report.json"],
                    "interpretation": "Follow-up sensitivity analysis on a previously examined benchmark.",
                    "interval_scope": "Paired sequence bootstrap, conditional on fitted seeds."})


def load_run(output, *, check_version=True):
    plan = tuning.load_plan(BASE_RUN) if check_version else read_json(BASE_RUN / "tuning-plan.json")
    if plan["id"] != BASE_PLAN or digest(plan["body"]) != BASE_PLAN:
        raise ValueError("Unexpected archived tuning plan")
    frozen = digest(tuning.selected_marker(BASE_RUN, plan))
    if frozen != BASE_SELECTION:
        raise ValueError("Unexpected archived selected checkpoints")
    return JointSearch(BASE_RUN, output, plan, frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("preflight-val", "fit", "val", "freeze", "preflight-test", "test", "report"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        run = load_run(args.output.resolve())
        limits = {"fit": len(run.new_trials), "val": len(run.conditions("val")) * run.shards,
                  "test": len(run.conditions("test"))}
        if args.stage in limits:
            if args.index is None or not 0 <= args.index < limits[args.stage]:
                parser.error("Task index outside the sealed design")
            {"fit": run.fit, "val": run.validation, "test": run.test}[args.stage](args.index)
        elif args.stage.startswith("preflight-"):
            run.preflight(args.stage.removeprefix("preflight-"))
            if args.stage == "preflight-val":
                for record in run.trials:
                    if record["archived"]:
                        tuning.completed(*run.joint_fit_location(record))
                run.classical_candidates()
                print(f"Sealed {len(run.new_trials)} new fit tasks and {limits['val']} validation tasks.", flush=True)
        else:
            {"freeze": run.freeze, "report": run.report}[args.stage]()


if __name__ == "__main__":
    main()
