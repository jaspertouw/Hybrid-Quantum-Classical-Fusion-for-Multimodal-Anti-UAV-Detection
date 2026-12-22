"""Fit, validate, freeze and evaluate the extended box-selector comparison."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from itertools import combinations, product
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from scripts.successor.run_box_selection_pilot import selector_training_data
from scripts.successor.score_main_selectors import load_predictors
from scripts.successor.summarize_main_selectors import summarize
from src.thesis_experiments.box_selection import NeuralBoxSelector
from src.thesis_experiments.detector_cache import digest, iter_cache
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.jobs import task_lock, verify_files
from src.thesis_experiments.models import ClassicalModel
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.selector_evaluation import evaluate


NEURAL = ("mlp", "vqc")
CLASSICAL = ("mlp", "svm", "forest")
FAMILIES = (*NEURAL, "svm", "forest")


def trials(protocol):
    for family in FAMILIES:
        grid = protocol["grids"][family]
        for index, values in enumerate(product(*grid.values())):
            yield {"id": f"{family}-{index:02}", "family": family, "settings": dict(zip(grid, values))}


def checkpoints(trial, protocol):
    return protocol["epochs"] if trial["family"] in NEURAL else [None]


def fit_name(trial, epoch, seed):
    suffix = f"-e{epoch}" if epoch is not None else ""
    return f"{trial['id']}{suffix}_s{seed}"


def load_plan(root):
    plan = read_json(root / "tuning-plan.json")
    if digest(plan["body"]) != plan["id"]:
        raise ValueError("Tuning plan hash mismatch")
    body = plan["body"]
    verify_files(root, {"files": body.get("source_hashes", {})})
    membership = [set(body["sequences"][split]) for split in ("train", "val", "test")]
    if any(a & b for a, b in combinations(membership, 2)):
        raise ValueError("Sequence IDs overlap across splits")
    versions = {"numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__.split("+")[0]}
    if body.get("versions", versions) != versions:
        raise ValueError(f"Expected {body['versions']}; found {versions}")
    return plan


def completed(path, contract):
    marker = read_json(path / "COMPLETED.json")
    if marker["contract"] != contract:
        raise ValueError(f"Completion contract differs: {path}")
    verify_files(path, marker)
    return marker


@contextmanager
def publish(path, contract):
    """Reuse a completed stage or publish all outputs in one directory rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with task_lock(path.with_name(path.name + ".lock"), contract["plan"]):
        if path.exists():
            completed(path, contract)
            yield None
            return
        with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as tmp:
            staging = Path(tmp)
            yield staging
            files = {str(p.relative_to(staging)): sha256_file(p) for p in staging.rglob("*") if p.is_file()}
            atomic_write_json(staging / "COMPLETED.json", {"contract": contract, "files": files})
            staging.rename(path)


def cache_path(record):
    path = Path(record["cache"])
    if record["split"] == "test" and os.environ.get("TUNING_TEST_CACHE_ROOT"):
        return Path(os.environ["TUNING_TEST_CACHE_ROOT"]) / record["condition"]
    return path


def cached_rows(record, body):
    path = cache_path(record)
    if sha256_file(path / "COMPLETED.json") != record["hash"]:
        raise ValueError(f"Cache hash differs: {path}")
    # Rehearsal plans can use one indexed cache containing several conditions.
    rows = [row for row in iter_cache(path, expected_split=record["split"])
            if row["condition"] == record["condition"]]
    if (len(rows) != record["rows"]
            or {row["sequence"] for row in rows} != set(body["sequences"][record["split"]])):
        raise ValueError(f"Cache coverage differs: {path}")
    return rows


def prepare(root, plan):
    body = plan["body"]
    with publish(root / "training", {"plan": plan["id"], "stage": "training"}) as staging:
        if staging is None:
            return
        rows = cached_rows(body["train"], body)
        if {row["context_id"] for row in rows} != set(body["features"]["fit_context_ids"]):
            raise ValueError("Training rows differ from the frozen feature transform")
        x, y, sample, groups = selector_training_data(rows, body["features"], with_groups=True)
        if sample != body["sample"]:
            raise ValueError("Training sample differs from the original study")
        np.savez_compressed(staging / "sample.npz", features=x, labels=y, groups=groups)
        atomic_write_json(staging / "sample.json", sample)
    print(f"Verified the {body['sample']['sampled_pairs']:,}-pair clean training sample.", flush=True)


def neural_fit(trial, seed, protocol, x, y, staging):
    settings = trial["settings"]
    config = {"kind": trial["family"], **{key: value for key, value in settings.items() if key != "learning_rate"}}
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = NeuralBoxSelector(**config)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    inputs = torch.as_tensor(x, dtype=torch.float64)
    labels = torch.as_tensor(y, dtype=torch.float64)
    history, times = [], {}
    started = perf_counter()
    for epoch in range(1, max(protocol["epochs"]) + 1):
        loss_sum = 0.0
        for indices in torch.randperm(len(inputs), generator=generator).split(protocol["batch_size"]):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(inputs[indices]), labels[indices])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
        history.append(loss_sum / len(inputs))
        if epoch in protocol["epochs"]:
            times[str(epoch)] = perf_counter() - started
            torch.save(model.state_dict(), staging / f"{fit_name(trial, epoch, seed)}.pt")
    if not np.isfinite(history).all():
        raise ValueError(f"Nonfinite training loss for {trial['id']} seed {seed}")
    return {"architecture": model.config, "parameters": sum(p.numel() for p in model.parameters()),
            "training_loss": history, "seconds_at_checkpoint": times, "fit_seconds": perf_counter() - started}


def classical_fit(trial, seed, x, y, groups, staging):
    start = perf_counter()
    model = ClassicalModel(trial["family"], seed=seed, **trial["settings"]).fit(x, y, groups)
    model.save(staging / f"{fit_name(trial, None, seed)}.joblib")
    size = ({"support_vectors": int(model.estimator[-1].n_support_.sum()), "calibration_folds": model.fold_support}
            if trial["family"] == "svm" else
            {"trees": len(model.estimator.estimators_),
             "nodes": sum(tree.tree_.node_count for tree in model.estimator.estimators_)})
    return {"fit_seconds": perf_counter() - start, **size}


def fit(root, plan, index):
    trial = list(trials(plan["body"]["protocol"]))[index]
    protocol = plan["body"]["protocol"]
    trained = completed(root / "training", {"plan": plan["id"], "stage": "training"})
    contract = {"plan": plan["id"], "trial": trial, "sample": digest(trained)}
    with publish(root / "fits" / trial["id"], contract) as staging:
        if staging is None:
            return
        with np.load(root / "training" / "sample.npz", allow_pickle=False) as data:
            x, y, groups = (data[key] for key in ("features", "labels", "groups"))
        results = {}
        for seed in protocol["seeds"]:
            results[str(seed)] = (neural_fit(trial, seed, protocol, x, y, staging) if trial["family"] in NEURAL
                                  else classical_fit(trial, seed, x, y, groups, staging))
            print(f"{trial['id']} / {seed}: {results[str(seed)]['fit_seconds']:.1f} s", flush=True)
        atomic_write_json(staging / "fit.json", results)


def verified_fits(root, plan):
    trained = completed(root / "training", {"plan": plan["id"], "stage": "training"})
    fits = {}
    catalog = list(trials(plan["body"]["protocol"]))
    for trial in catalog:
        folder = root / "fits" / trial["id"]
        contract = {"plan": plan["id"], "trial": trial, "sample": digest(trained)}
        fits[trial["id"]] = completed(folder, contract)
    return digest(fits), catalog


def prediction_catalog(root, plan, catalog):
    """Load each model lazily so full-validation scoring uses bounded memory."""
    protocol = plan["body"]["protocol"]

    def predict_neural(inputs, path, config):
        model = NeuralBoxSelector(**config)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return model.predict_proba(inputs)[:, 1]

    def predict_classical(inputs, path):
        return ClassicalModel.load(path).predict(inputs)[0]

    for trial in catalog:
        folder = root / "fits" / trial["id"]
        stats = read_json(folder / "fit.json")
        for epoch, seed in product(checkpoints(trial, protocol), protocol["seeds"]):
            name = fit_name(trial, epoch, seed)
            if trial["family"] in NEURAL:
                yield name, lambda x, p=folder / f"{name}.pt", c=stats[str(seed)]["architecture"]: predict_neural(x, p, c)
            else:
                yield name, lambda x, p=folder / f"{name}.joblib": predict_classical(x, p)


def condition_contract(plan, task, artifact):
    return {"plan": plan["id"], "task": task, "model_artifacts": artifact}


def condition_tasks(plan, split):
    return [task for task in plan["body"]["conditions"] if task["split"] == split]


def validation(root, plan, index):
    task = condition_tasks(plan, "val")[index]
    fit_digest, catalog = verified_fits(root, plan)
    contract = condition_contract(plan, task, fit_digest)
    with publish(root / "validation" / task["condition"], contract) as staging:
        if staging is None:
            return
        start = perf_counter()
        rows = cached_rows(task, plan["body"])
        predictors = dict(prediction_catalog(root, plan, catalog))
        report, _ = evaluate(rows, plan["body"]["features"], predictors, keep_predictions=False)
        report["seconds"] = perf_counter() - start
        atomic_write_json(staging / "scores.json", report)
        print(f"{task['condition']}: {len(predictors)} fits, {len(rows):,} pairs, {report['seconds']:.1f} s", flush=True)


def read_conditions(root, plan, split, artifact):
    stage = "validation" if split == "val" else "test"
    reports = {}
    for task in condition_tasks(plan, split):
        path = root / stage / task["condition"]
        completed(path, condition_contract(plan, task, artifact))
        reports[task["condition"]] = read_json(path / "scores.json")
    return reports


def edtc_effects(values, factors):
    """Decompose a balanced grid's empirical EDTC variance into marginal effects."""
    centered = values - values.mean()
    total = float(np.mean(centered ** 2))
    if total == 0:
        return {"total_variance": 0, "variance_share": {}}
    parts = {}
    axes = tuple(range(values.ndim))
    for size in range(1, len(axes) + 1):
        for subset in combinations(axes, size):
            marginal = centered.mean(axis=tuple(a for a in axes if a not in subset))
            explained = sum(v for smaller, v in parts.items() if set(smaller) < set(subset))
            parts[subset] = max(0, float(np.mean(marginal ** 2)) - explained)
    return {"total_variance": total, "variance_share": {
        " × ".join(factors[a] for a in subset): variance / total for subset, variance in parts.items()
    }}


def select_validation(root, plan, catalog, reports):
    protocol = plan["body"]["protocol"]
    means = {condition: {name: float(np.mean(values["edtc"])) for name, values in report["methods"].items()}
             for condition, report in reports.items()}
    degraded = [result for condition, result in means.items() if condition != "clean"]
    if not degraded:
        raise ValueError("Model selection requires degraded validation conditions")
    chosen, results, effects = {}, {}, {}
    for family in FAMILIES:
        candidates = []
        family_trials = [trial for trial in catalog if trial["family"] == family]
        for trial in family_trials:
            for epoch in checkpoints(trial, protocol):
                names = [fit_name(trial, epoch, seed) for seed in protocol["seeds"]]
                seed_scores = {name: float(np.mean([score[name] for score in degraded])) for name in names}
                candidates.append({"trial": trial, "epoch": epoch, "degraded_edtc": float(np.mean(list(seed_scores.values()))),
                                   "clean_edtc": float(np.mean([means["clean"][name] for name in names])),
                                   "per_fit_degraded_edtc": seed_scores})
        results[family] = candidates
        # The grid order, then the earliest checkpoint, break exact ties.
        chosen[family] = max(candidates, key=lambda candidate: candidate["degraded_edtc"])
        grid = protocol["grids"][family]
        factors, shape = list(grid), [len(grid[key]) for key in grid]
        if family in NEURAL:
            factors.append("epochs")
            shape.append(len(protocol["epochs"]))
        effects[family] = edtc_effects(np.array([c["degraded_edtc"] for c in candidates]).reshape(shape), factors)
    compare = max(CLASSICAL, key=lambda family: chosen[family]["degraded_edtc"])
    training_costs = {trial["id"]: read_json(root / "fits" / trial["id"] / "fit.json") for trial in catalog}
    for family in FAMILIES:
        for candidate in results[family]:
            candidate["validation_edtc_by_condition"] = {
                condition: float(np.mean([scores[name] for name in candidate["per_fit_degraded_edtc"]]))
                for condition, scores in means.items()
            }
    return {"selected": chosen, "primary_classical": compare, "trials": results,
            "sensitivity": effects, "fit_records": training_costs,
            "validation_conditions": list(means), "metric": protocol["selection_metric"]}


def original_parity(body, catalog, clean):
    """Replay the original fits as candidates and check their recorded validation scores."""
    protocol = body["protocol"]
    parity = {}
    for family, expected in body.get("original_clean", {}).items():
        trial, = [trial for trial in catalog if trial["family"] == family and trial["settings"] == protocol["original"][family]]
        epoch = protocol["original_epochs"] if family in NEURAL else None
        names = [fit_name(trial, epoch, seed) for seed in expected["seeds"]]
        actual_edtc = float(np.mean([clean["methods"][name]["edtc"] for name in names]))
        actual_accuracy = float(np.mean([sum(clean["methods"][name]["correct"]) for name in names])
                                / sum(clean["support"]["informative"]))
        for key, actual in (("edtc", actual_edtc), ("accuracy", actual_accuracy)):
            if abs(expected[key] - actual) > body["original_tolerance"]:
                raise ValueError(f"Original {family} {key} replay differs: {actual} vs {expected[key]}")
        parity[family] = {"expected": expected, "actual_edtc": actual_edtc, "actual_accuracy": actual_accuracy}
    return parity


def freeze(root, plan):
    fit_digest, catalog = verified_fits(root, plan)
    reports = read_conditions(root, plan, "val", fit_digest)
    contract = {"plan": plan["id"], "stage": "freeze", "fits": fit_digest, "validation": digest(reports)}
    with publish(root / "selected", contract) as staging:
        if staging is None:
            return
        selection = select_validation(root, plan, catalog, reports)
        selection["original_clean_parity"] = original_parity(plan["body"], catalog, reports["clean"])
        selection["test_used_for_selection"] = False
        configs, frozen_files, classical_files, aliases = {}, {}, {}, {}
        for folder in ("models", "frozen"):
            (staging / folder).mkdir()
        for family in FAMILIES:
            choice = selection["selected"][family]
            trial, epoch = choice["trial"], choice["epoch"]
            saved = root / "fits" / trial["id"]
            aliases[family] = []
            for seed in plan["body"]["protocol"]["seeds"]:
                original_name, selected_name = fit_name(trial, epoch, seed), f"{family}_{seed}"
                aliases[family].append(selected_name)
                if family in NEURAL:
                    name = f"{selected_name}.pt"
                    destination = staging / "frozen" / name
                    shutil.copyfile(saved / f"{original_name}.pt", destination)
                    frozen_files[name] = sha256_file(destination)
                    configs[selected_name] = selection["fit_records"][trial["id"]][str(seed)]["architecture"]
                else:
                    name = f"{selected_name}.joblib"
                    destination = staging / "models" / name
                    shutil.copyfile(saved / f"{original_name}.joblib", destination)
                    classical_files[name] = sha256_file(destination)
        features = plan["body"]["features"]
        atomic_write_json(staging / "frozen" / "FROZEN.json", {
            "features": features, "selectors": list(configs), "configurations": configs, "files": frozen_files,
        })
        atomic_write_json(staging / "models" / "fit.json", {"features": features, "files": classical_files})
        atomic_write_json(staging / "plan.json", plan["body"]["conditions"])
        atomic_write_json(staging / "selection.json", {**selection, "families": {"spatial_rule": ["spatial_rule"], **aliases}})
        print(f"Primary comparison: VQC vs {selection['primary_classical']}", flush=True)


def selected_marker(root, plan):
    path = root / "selected"
    marker = read_json(path / "COMPLETED.json")
    if marker["contract"]["plan"] != plan["id"] or marker["contract"]["stage"] != "freeze":
        raise ValueError("Invalid frozen selection")
    verify_files(path, marker)
    return marker


def test(root, plan, index):
    marker = selected_marker(root, plan)  # Check the selection before opening the test cache.
    task = condition_tasks(plan, "test")[index]
    contract = condition_contract(plan, task, digest(marker))
    with publish(root / "test" / task["condition"], contract) as staging:
        if staging is None:
            return
        features, predictors = load_predictors(root / "selected" / "frozen", root / "selected" / "models")
        report, predictions = evaluate(cached_rows(task, plan["body"]), features, predictors, heldout=True)
        atomic_write_json(staging / "scores.json", report)
        np.savez_compressed(staging / "frames.npz", **predictions)


def report(root, plan):
    marker = selected_marker(root, plan)
    reports = read_conditions(root, plan, "test", digest(marker))
    selection = read_json(root / "selected" / "selection.json")
    families = selection["families"]

    def estimate(conditions):
        return summarize(conditions, families=families, include_fits=True)

    corruptions = {key: value for key, value in reports.items() if key != "clean"}
    degraded = estimate(list(corruptions.values()))
    classical = selection["primary_classical"]
    primary = degraded["metrics"]["sequence_mean_edtc"]["vqc_minus"][classical]
    ci = primary["ci95"]
    summary = {
        "primary": {"classical_selected_on_validation": classical, **primary,
                    "nominal_95_percent_interval_excludes_zero": bool(ci and (ci[0] > 0 or ci[1] < 0))},
        "test": {"per_condition": {key: estimate([value]) for key, value in reports.items()},
                 "corruption_mean": degraded,
                 "families": {family: estimate([r for key, r in corruptions.items() if key.rsplit("_s", 1)[0] == family])
                              for family in sorted({key.rsplit("_s", 1)[0] for key in corruptions})}},
        "interval_scope": "Paired sequence bootstrap conditional on fitted seeds, already-examined benchmark.",
        "frozen_selection": digest(marker),
    }
    contract = {"plan": plan["id"], "stage": "report", "selection": digest(marker), "test_scores": digest(reports)}
    with publish(root / "results", contract) as staging:
        if staging is not None:
            atomic_write_json(staging / "summary.json", summary)


def preflight(root, plan, *, heldout=False):
    if heldout:
        selected_marker(root, plan)
        records = condition_tasks(plan, "test")
    else:
        records = [plan["body"]["train"], *condition_tasks(plan, "val")]
    for task in records:
        path = cache_path(task)
        if sha256_file(path / "COMPLETED.json") != task["hash"]:
            raise ValueError(f"Cache hash differs: {path}")
    print(f"Verified {len(records)} {'test' if heldout else 'development'} cache manifests.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("fit", "validation", "test"):
        commands.add_parser(name).add_argument("index", type=int)
    for name in ("prepare", "freeze", "report", "preflight", "preflight-test", "check-selection"):
        commands.add_parser(name)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = load_plan(root)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        if args.stage in ("preflight", "preflight-test"):
            preflight(root, plan, heldout=args.stage == "preflight-test")
        elif args.stage == "check-selection":
            selected_marker(root, plan)
        elif args.stage in ("fit", "validation", "test"):
            limit = (len(list(trials(plan["body"]["protocol"]))) if args.stage == "fit"
                     else len(condition_tasks(plan, "val" if args.stage == "validation" else "test")))
            if not 0 <= args.index < limit:
                parser.error("Task index outside the sealed plan")
            {"fit": fit, "validation": validation, "test": test}[args.stage](root, plan, args.index)
        else:
            {"prepare": prepare, "freeze": freeze, "report": report}[args.stage](root, plan)


if __name__ == "__main__":
    main()
