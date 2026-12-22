"""Supervisor follow-up: fixed rules, oracle, feature diagnostics and VQC ablations."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from feature_subsets import BASE_RUN, BASE_SELECTION, Experiment, FULL, mask_features
from joint_search import JointSearch, load_run
from scripts.successor import box_selection_tuning as tuning
from scripts.successor.summarize_main_selectors import summarize
from src.thesis_experiments.detector_cache import digest
from src.thesis_experiments.features import transform_features
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.jobs import verify_files
from src.thesis_experiments.metrics import edtc_by_sequence
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.selector_evaluation import evaluate


BASE = BASE_RUN
SUBSETS = BASE.with_name("box-selection-feature-subsets-v1")
JOINT = BASE.with_name("box-selection-joint-search-v1")
EXPECTED_SELECTIONS = {
    "original": BASE_SELECTION,
    "subsets": "0dbdcbf11464979e04e53882d10acb8e71fc0f3e94ab2daf2276da1b08c754ac",
    "joint": "935bd9aa4e519e3136ee2b22e81423ec79f24c63fd15898b731dadd1ea6c8e50",
}
RULES = ("spatial_rule", "rgb_priority", "thermal_priority", "objectness_rule", "oracle")
VARIANTS = ("no_cnot", "reverse_encoding")
REFERENCES = ("full_vqc", "joint_clean_vqc", "joint_degraded_vqc")


def native_input(inputs, groups, reverse=False):
    """Mask in the original modality order, then exchange the two encoding angles."""
    masked = mask_features(inputs, groups)
    return np.concatenate((masked[:, 4:], masked[:, :4]), axis=1) if reverse else masked


def add_rule_scores(report, arrays, name, preference):
    """Apply a deterministic two-box preference to the shared candidate routing."""
    group = arrays["sequence_index"]
    nseq = len(report["sequences"])
    r, t = arrays["rgb_available"], arrays["thermal_available"]
    both = r & t
    informative = both & (arrays["rgb_iou"] != arrays["thermal_iou"])
    present = arrays["present"]
    choice = r & ~t
    choice[both] = preference[both]
    selected = np.where(choice, arrays["rgb_iou"], arrays["thermal_iou"])
    def counts(values):
        return np.bincount(group, weights=values, minlength=nseq).tolist()
    report["methods"][name] = {
        "correct": counts(informative & (choice == (arrays["rgb_iou"] > arrays["thermal_iou"]))),
        "two_box_iou": counts(both * selected), "present_iou": counts(present * selected),
        "edtc": edtc_by_sequence({"label": present, "inverse": group}, selected, r | t).tolist(),
    }
    arrays["rgb_" + name] = choice


def add_baselines(rows, report, arrays):
    scores = np.asarray([[row[s]["candidate"]["objectness"] if row[s]["candidate"] is not None else -1
                          for s in ("rgb", "thermal")] for row in rows])
    add_rule_scores(report, arrays, "rgb_priority", np.ones(len(rows), dtype=bool))
    add_rule_scores(report, arrays, "thermal_priority", np.zeros(len(rows), dtype=bool))
    # Exact raw-objectness ties go to thermal.
    add_rule_scores(report, arrays, "objectness_rule", scores[:, 0] > scores[:, 1])
    add_rule_scores(report, arrays, "oracle", arrays["rgb_iou"] > arrays["thermal_iou"])
    oracle = np.asarray(report["methods"]["oracle"]["edtc"])
    for name, method in report["methods"].items():
        if np.any(np.asarray(method["edtc"]) > oracle + 1e-12):
            raise ValueError(f"{name} exceeds the same-candidate oracle")


def distribution(values):
    if not len(values):
        return {"n": 0}
    return {"n": len(values), "quantiles": dict(zip(("min", "p10", "median", "p90", "p95", "max"),
                                                    np.percentile(values, [0, 10, 50, 90, 95, 100]).tolist()))}


def rank_correlation(x, y):
    if len(x) < 2:
        return None
    a, b = rankdata(x), rankdata(y)
    if a.min() == a.max() or b.min() == b.max():
        return None
    return float(np.corrcoef(a, b)[0, 1])


def auc(y, x):
    if not len(y) or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, x))


def feature_diagnostics(rows, features, arrays, heldout):
    _, scaled, _ = transform_features(rows, features, heldout=heldout)
    both = arrays["rgb_available"] & arrays["thermal_available"]
    eligible = both & (arrays["rgb_iou"] != arrays["thermal_iou"])
    y = arrays["rgb_iou"][eligible] > arrays["thermal_iou"][eligible]
    sensors, raw_scores = {}, {}
    for offset, sensor in ((0, "rgb"), (4, "thermal")):
        present = arrays["present"] & arrays[f"{sensor}_available"]
        raw = np.asarray([[row[sensor]["candidate"][field] if row[sensor]["candidate"] is not None else 0
                           for field in ("objectness", "spatial_uncertainty_corrected")] for row in rows])
        raw_scores[sensor] = raw
        overlap = arrays[f"{sensor}_iou"][present]
        statistic = {"present_candidates": int(present.sum())}
        for feature, column, index, direction in (("objectness", 0, offset + 2, 1),
                                                   ("spatial", 1, offset + 3, -1)):
            values = raw[present, column]
            normalized = scaled[present, index]
            item = {"raw": distribution(values), "scaled": distribution(normalized),
                    "scaled_at_zero": int((normalized == 0).sum()), "scaled_at_one": int((normalized == 1).sum()),
                    "spearman_raw_iou": rank_correlation(values, overlap),
                    "spearman_scaled_iou": rank_correlation(normalized, overlap),
                    "failure_auroc_raw": auc(overlap < 0.5, -direction * values)}
            if feature == "spatial":
                item["above_training_cap"] = int((values > features["caps"][sensor]).sum())
                item["training_cap"] = features["caps"][sensor]
            statistic[feature] = item
        sensors[sensor] = statistic

    pair = {"eligible": int(eligible.sum()), "rgb_better": int(y.sum())}
    for feature, column, idx, direction in (("objectness", 0, 2, 1), ("spatial", 1, 3, -1)):
        raw_margin = direction * (raw_scores["rgb"][eligible, column] - raw_scores["thermal"][eligible, column])
        scaled_margin = direction * (scaled[eligible, idx] - scaled[eligible, idx + 4])
        pair[feature] = {"raw_margin": distribution(raw_margin), "scaled_margin": distribution(scaled_margin),
                         "raw_margin_auroc": auc(y, raw_margin), "scaled_margin_auroc": auc(y, scaled_margin),
                         "raw_preference_accuracy": float(np.mean((raw_margin > 0) == y)) if len(y) else None,
                         "raw_ties": int((raw_margin == 0).sum())}
    return {"sensors": sensors, "paired": pair}, scaled


def changed_choices(arrays, reference, reduced):
    original = arrays["rgb_" + reference]
    new = arrays["rgb_" + reduced]
    both = arrays["rgb_available"] & arrays["thermal_available"]
    old_iou = np.where(original, arrays["rgb_iou"], arrays["thermal_iou"])
    new_iou = np.where(new, arrays["rgb_iou"], arrays["thermal_iou"])
    delta = new_iou - old_iou
    result = {}
    for label, mask in (("thermal_to_rgb", ~original & new), ("rgb_to_thermal", original & ~new)):
        mask &= both
        d = delta[mask]
        result[label] = {"switches": int(mask.sum()), "improved": int((d > 0).sum()),
                         "worsened": int((d < 0).sum()), "tied": int((d == 0).sum()),
                         "net_iou": float(d.sum()),
                         "zero_overlap_resolved": int((mask & (old_iou == 0) & (new_iou > 0)).sum()),
                         "zero_overlap_introduced": int((mask & (old_iou > 0) & (new_iou == 0)).sum())}
    return result


def case_candidates(rows, arrays, scaled, condition, vqc, mlp):
    r, t = arrays["rgb_available"], arrays["thermal_available"]
    both = r & t
    indices = np.flatnonzero(both)
    v, m = arrays["rgb_" + vqc], arrays["rgb_" + mlp]
    v_iou = np.where(v, arrays["rgb_iou"], arrays["thermal_iou"])
    m_iou = np.where(m, arrays["rgb_iou"], arrays["thermal_iou"])
    pool = {}
    for label, sign in (("vqc_better", 1), ("mlp_better", -1)):
        delta = sign * (v_iou - m_iou)
        eligible = np.flatnonzero(both & (v != m) & (delta > 0))
        meaningful = eligible[delta[eligible] >= 0.05]
        candidates = meaningful if len(meaningful) else eligible
        if not len(candidates):
            continue
        median = float(np.median(delta[candidates]))
        # Keep several central cases to select distinct sequences later.
        order = sorted(candidates, key=lambda i: (abs(delta[i] - median), rows[i]["key"]))[:12]
        records = []
        for i in order:
            row = rows[i]
            offset = int(np.searchsorted(indices, i))
            records.append({
                "condition": condition, "key": row["key"], "sequence": row["sequence"],
                "frame": row["frame"], "ground_truth": row["ground_truth"],
                "candidates": {s: row[s]["candidate"] for s in ("rgb", "thermal")},
                "scaled_features": scaled[i].tolist(),
                "native_iou": {s: float(arrays[f"{s}_iou"][i]) for s in ("rgb", "thermal")},
                "vqc": {"fit": vqc, "sensor": "rgb" if v[i] else "thermal", "iou": float(v_iou[i]),
                        "probability_rgb": float(arrays["p_" + vqc][offset])},
                "mlp": {"fit": mlp, "sensor": "rgb" if m[i] else "thermal", "iou": float(m_iou[i]),
                        "probability_rgb": float(arrays["p_" + mlp][offset])},
                "absolute_iou_difference": float(delta[i]), "median_group_difference": median,
            })
        pool[label] = {"eligible_disagreements": len(eligible), "meaningful_disagreements": len(meaningful),
                       "records": records}
    return pool


def choose_cases(pools):
    """Two clean cases and up to four degraded cases, balanced by winner, unique sequences."""
    selected, used, families = [], set(), set()
    for context in ("clean", "degraded", "degraded"):
        for direction in ("vqc_better", "mlp_better"):
            records = [row for condition, pool in pools.items() if (condition == "clean") == (context == "clean")
                       for row in pool.get(direction, {}).get("records", []) if row["sequence"] not in used]
            if not records:
                continue
            def rank(row):
                family = row["condition"].rsplit("_s", 1)[0]
                return (family in families, row["absolute_iou_difference"] < 0.05,
                        abs(row["absolute_iou_difference"] - row["median_group_difference"]),
                        row["condition"], row["key"])
            chosen = min(records, key=rank)
            selected.append({"direction": direction, **chosen})
            used.add(chosen["sequence"])
            if context == "degraded":
                families.add(chosen["condition"].rsplit("_s", 1)[0])
    return selected


def candidate_file(folder, file, marker):
    return {"path": str(folder / file), "sha256": marker["files"][file]}


def archive_selection(path, expected):
    marker = read_json(path / "selected" / "COMPLETED.json")
    if digest(marker) != expected:
        raise ValueError(f"Archived selection mismatch: {path}")
    verify_files(path / "selected", marker)
    return read_json(path / "selected" / "selection.json")


def load_reference_models(joint):
    original = joint.archive
    baseline_dir = joint.base / "selected" / "frozen"
    frozen = joint.frozen
    models = {}
    for family in ("mlp", "vqc"):
        choice = original["selected"][family]
        models[f"full_{family}"] = {"family": family, "settings": choice["trial"]["settings"], "epoch": choice["epoch"],
                                    "groups": list(FULL[1]), "architecture": frozen["configurations"][f"{family}_11"],
                                    "files": {str(seed): candidate_file(baseline_dir, f"{family}_{seed}.pt", frozen)
                                              for seed in joint.seeds}}
    subsets = Experiment(joint.base, SUBSETS, joint.plan, BASE_SELECTION)
    marker, selection = subsets.selection()
    if digest(marker) != EXPECTED_SELECTIONS["subsets"]:
        raise ValueError("Subset archive mismatch")
    for family in ("mlp", "vqc"):
        name = "belief-semantic-objectness"
        groups = selection["scores"][family][name]["groups"]
        folder, contract = subsets.fit_location(family, name, tuple(groups))
        fit_marker = tuning.completed(folder, contract)
        trial = subsets.trial(family, name)
        epoch = subsets.baseline[family]["epoch"]
        models[f"masked_{family}"] = {**models[f"full_{family}"], "groups": groups,
                                      "files": {str(seed): candidate_file(folder,
                                          tuning.fit_name(trial, epoch, seed) + ".pt", fit_marker) for seed in joint.seeds}}
    marker, selected = joint.selection()
    if digest(marker) != EXPECTED_SELECTIONS["joint"]:
        raise ValueError("Joint selection mismatch")
    for objective, regime in selected["regimes"].items():
        for family in ("vqc", "mlp"):
            models[f"joint_{objective}_{family}"] = selected["models"][regime["winners"][family]]
    return models


def ablation_tasks(models):
    return [(reference, variant) for reference, variant in product(REFERENCES, VARIANTS) if reference in models]


class Followup:
    def __init__(self, base, output, plan, training, models, *, archive_paths=None):
        self.base, self.output, self.plan = base, output, plan
        self.body, self.models = plan["body"], models
        self.seeds = self.body["protocol"]["seeds"]
        self.tasks = ablation_tasks(models)
        self.archive_paths = archive_paths or {}
        self.id = digest({"plan": plan["id"], "training": digest(training), "models": models,
                          "variants": self.tasks, "code": sha256_file(Path(__file__)),
                          "archives": {name: EXPECTED_SELECTIONS[name] for name in self.archive_paths}})

    def conditions(self, split):
        return tuning.condition_tasks(self.plan, split)

    def fit_location(self, reference, variant):
        name = f"{reference}-{variant}"
        model = self.models[reference]
        settings = {**model["settings"]}
        if variant == "no_cnot":
            settings["layout"] = "none"
        trial = {"id": name, "family": "vqc", "settings": settings}
        contract = {"plan": self.id, "trial": trial, "reference": reference, "variant": variant,
                    "groups": model["groups"], "epoch": model["epoch"], "seeds": self.seeds}
        return self.output / "fits" / name, contract

    def fit(self, index):
        reference, variant = self.tasks[index]
        folder, contract = self.fit_location(reference, variant)
        with tuning.publish(folder, contract) as staging:
            if staging is None:
                return
            with np.load(self.base / "training" / "sample.npz", allow_pickle=False) as data:
                inputs = native_input(data["features"], contract["groups"], variant == "reverse_encoding")
                labels = data["labels"]
            protocol = {**self.body["protocol"], "epochs": [contract["epoch"]]}
            results = {}
            for seed in self.seeds:
                results[str(seed)] = tuning.neural_fit(contract["trial"], seed, protocol, inputs, labels, staging)
                print(f"{contract['trial']['id']} seed {seed}: {results[str(seed)]['fit_seconds']:.1f} s", flush=True)
            atomic_write_json(staging / "fit.json", results)

    def fitted(self):
        models = dict(self.models)
        for reference, variant in self.tasks:
            folder, contract = self.fit_location(reference, variant)
            marker = tuning.completed(folder, contract)
            info = read_json(folder / "fit.json")
            trial = contract["trial"]
            model = {"family": "vqc", "settings": trial["settings"], "groups": contract["groups"],
                     "epoch": contract["epoch"], "architecture": info[str(self.seeds[0])]["architecture"],
                     "variant": variant, "reference": reference,
                     "files": {str(seed): candidate_file(folder, tuning.fit_name(trial, contract["epoch"], seed) + ".pt",
                                                        marker) for seed in self.seeds}}
            models[trial["id"]] = model
        return models

    @staticmethod
    def load_predictor(model, seed):
        if model.get("variant") != "reverse_encoding":
            return JointSearch.load_predictor(model, seed)
        # Reuse the canonical model loader with all input slots enabled. Reverse only
        # after applying the reference's feature mask in its original sensor order.
        predict = JointSearch.load_predictor({**model, "groups": list(FULL[1])}, seed)
        return lambda x: predict(native_input(x, model["groups"], reverse=True))

    def preflight(self, split):
        if split == "test":
            self.frozen()
        for task in self.conditions(split):
            if sha256_file(tuning.cache_path(task) / "COMPLETED.json") != task["hash"]:
                raise ValueError(f"Cache manifest differs for {task['condition']}")
        print(f"Verified {len(self.conditions(split))} {split} cache manifests.", flush=True)

    def score_location(self, task, model_hash):
        return self.output / task["split"] / task["condition"], {"plan": self.id, "task": task, "models": model_hash}

    def score(self, split, index):
        if split == "test":
            marker, models = self.frozen()
            model_hash = digest(marker)
        else:
            models = self.fitted()
            model_hash = digest(models)
        task = self.conditions(split)[index]
        with tuning.publish(*self.score_location(task, model_hash)) as staging:
            if staging is None:
                return
            start = perf_counter()
            rows = tuning.cached_rows(task, self.body)
            # Load each distinct checkpoint once for this condition.
            loaded, predictors = {}, {}
            for name, model in models.items():
                for seed in self.seeds:
                    key = digest({"file": model["files"][str(seed)]["sha256"], "groups": model["groups"],
                                  "variant": model.get("variant"), "architecture": model["architecture"]})
                    if key not in loaded:
                        loaded[key] = self.load_predictor(model, seed)
                    predictors[f"{name}_{seed}"] = loaded[key]
            report, arrays = evaluate(rows, self.body["features"], predictors, heldout=(split == "test"))
            add_baselines(rows, report, arrays)
            diagnostic, normalized = feature_diagnostics(rows, self.body["features"], arrays, split == "test")
            diagnostic["switches"] = {family: {str(seed): changed_choices(arrays, f"full_{family}_{seed}",
                                                                         f"masked_{family}_{seed}")
                                              for seed in self.seeds} for family in ("mlp", "vqc")
                                      if f"full_{family}" in models and f"masked_{family}" in models}
            atomic_write_json(staging / "scores.json", report)
            atomic_write_json(staging / "diagnostics.json", diagnostic)
            if split == "test":
                objective = "clean" if task["condition"] == "clean" else "degraded"
                cases = case_candidates(rows, arrays, normalized, task["condition"], f"joint_{objective}_vqc_11",
                                        f"joint_{objective}_mlp_11")
                atomic_write_json(staging / "cases.json", cases)
            print(f"{split} {task['condition']}: scored {len(predictors)} fits and fixed rules in "
                  f"{perf_counter() - start:.1f}s", flush=True)

    def read_reports(self, split, model_hash):
        scores, diagnostics = {}, {}
        for task in self.conditions(split):
            folder, contract = self.score_location(task, model_hash)
            tuning.completed(folder, contract)
            scores[task["condition"]] = read_json(folder / "scores.json")
            diagnostics[task["condition"]] = read_json(folder / "diagnostics.json")
        return scores, diagnostics

    def freeze(self):
        models = self.fitted()
        report, _ = self.read_reports("val", digest(models))
        contract = {"plan": self.id, "stage": "freeze-ablations", "models": digest(models), "validation": digest(report)}
        with tuning.publish(self.output / "selected", contract) as staging:
            if staging is not None:
                atomic_write_json(staging / "models.json", models)
                print("Frozen matched ablations before new test scoring.", flush=True)

    def frozen(self):
        folder = self.output / "selected"
        marker = read_json(folder / "COMPLETED.json")
        if marker["contract"]["stage"] != "freeze-ablations" or marker["contract"]["plan"] != self.id:
            raise ValueError("Frozen experiment mismatch")
        verify_files(folder, marker)
        models = read_json(folder / "models.json")
        if marker["contract"]["models"] != digest(models):
            raise ValueError("Frozen model digest mismatch")
        return marker, models

    def report(self):
        marker, models = self.frozen()
        validation, val_diag = self.read_reports("val", digest(models))
        test, test_diag = self.read_reports("test", digest(marker))
        archive_families = merge_archives(self.plan, test, self.archive_paths, self.seeds)
        families = {name: [f"{name}_{seed}" for seed in self.seeds] for name in models}
        families.update({rule: [rule] for rule in RULES})
        test_families = {**families, **archive_families}
        outcomes = {"validation": summarize_conditions(validation, families, models),
                    "test": summarize_conditions(test, test_families, models)}
        pools = {task["condition"]: read_json(self.output / "test" / task["condition"] / "cases.json")
                 for task in self.conditions("test")}
        contract = {"plan": self.id, "stage": "report", "selection": digest(marker), "test_scores": digest(test)}
        with tuning.publish(self.output / "results", contract) as staging:
            if staging is None:
                return
            atomic_write_json(staging / "summary.json", outcomes)
            atomic_write_json(staging / "feature_diagnostics.json", {"validation": val_diag, "test": test_diag})
            atomic_write_json(staging / "visual_cases.json", choose_cases(pools))
            atomic_write_json(staging / "case_pool.json", pools)
            print(f"Published {len(choose_cases(pools))} visual cases and all comparisons.", flush=True)


def merge_archives(plan, reports, paths, seeds):
    """Reuse previously verified scores; check replayed methods before adding unique models."""
    families = {}
    if not paths:
        return families
    subset_state = archive_selection(paths["subsets"], EXPECTED_SELECTIONS["subsets"])
    joint_state = archive_selection(paths["joint"], EXPECTED_SELECTIONS["joint"])
    mappings = {
        "original": {f"full_{family}": family for family in ("mlp", "vqc", "svm", "forest")},
        "subsets": {f"fixed_subset_{family}_{name}": f"{family}-{name}" for family in ("mlp", "vqc")
                    for name in subset_state["winners"][family].values()},
        "joint": {f"joint_search_{name}": name for name in joint_state["test_catalog"]},
    }
    # The three-group subset and actual joint winners must replay the earlier scores.
    for family in ("mlp", "vqc"):
        mappings["subsets"][f"masked_{family}"] = f"{family}-belief-semantic-objectness"
        for objective in ("clean", "degraded"):
            mappings["joint"][f"joint_{objective}_{family}"] = joint_state["regimes"][objective]["winners"][family]

    for task in tuning.condition_tasks(plan, "test"):
        condition = task["condition"]
        current = reports[condition]
        for archive, aliases in mappings.items():
            folder = paths[archive] / "test" / condition
            marker = read_json(folder / "COMPLETED.json")
            contract = marker["contract"]
            artifact = contract.get("models", contract.get("model_artifacts"))
            if contract["task"] != task or artifact != EXPECTED_SELECTIONS[archive]:
                raise ValueError(f"Different condition or selection in {folder}")
            path = folder / "scores.json"
            if sha256_file(path) != marker["files"][path.name]:
                raise ValueError(f"Archived score checksum differs: {path}")
            old = read_json(path)
            if old["sequences"] != current["sequences"] or old["support"] != current["support"]:
                raise ValueError(f"Archived support differs: {folder}")

            def verify(previous, replay):
                for metric in ("edtc", "correct", "two_box_iou", "present_iou"):
                    np.testing.assert_allclose(previous[metric], replay[metric], atol=1e-8, rtol=0,
                                               err_msg=f"{archive} / {condition} / {metric}")
            verify(old["methods"]["spatial_rule"], current["methods"]["spatial_rule"])
            if archive == "joint":
                for rule in ("rgb_priority", "thermal_priority"):
                    verify(old["methods"][rule], current["methods"][rule])

            for alias, original in aliases.items():
                names = []
                for seed in seeds:
                    old_method, method = f"{original}_{seed}", f"{alias}_{seed}"
                    previous = old["methods"][old_method]
                    if method in current["methods"]:
                        verify(previous, current["methods"][method])
                    else:
                        current["methods"][method] = previous
                    names.append(method)
                families[alias] = names
    return families


def summary_ready(reports):
    """Supply ignored Brier slots for deterministic rules to the common metric aggregator."""
    ready = []
    for report in reports:
        methods = {name: method if "squared_error" in method else {
            **method, "squared_error": [0] * len(report["sequences"])}
            for name, method in report["methods"].items()}
        ready.append({**report, "methods": methods})
    return ready


def paired_metrics(reports, families, reference):
    aliases = {"vqc": families[reference], **{name: members for name, members in families.items() if name != reference}}
    result = summarize(summary_ready(reports), families=aliases, include_fits=True)
    del result["metrics"]["brier"]
    for row in result["metrics"].values():
        row["means"][reference] = row["means"].pop("vqc")
        row["reference_minus_selector"] = row.pop("vqc_minus")
    return result


def point_estimates(report, families):
    result = {}
    for family, members in families.items():
        methods = [report["methods"][name] for name in members]
        def metric(name, denominator=None):
            if denominator is None:
                return float(np.mean([m[name] for m in methods]))
            total = sum(report["support"][denominator])
            return float(np.mean([sum(m[name]) / total for m in methods])) if total else None
        result[family] = {"edtc": metric("edtc"), "better_box_accuracy": metric("correct", "informative"),
                          "two_box_iou": metric("two_box_iou", "both"), "all_present_iou": metric("present_iou", "present")}
    for row in result.values():
        row["oracle_gap_pp"] = 100 * (result["oracle"]["edtc"] - row["edtc"])
        if row["oracle_gap_pp"] < -1e-8:
            raise ValueError("Archived selector exceeds oracle")
    return result


def summarize_conditions(reports, families, models):
    per_condition = {name: point_estimates(report, families) for name, report in reports.items()}
    degraded = [score for name, score in reports.items() if name != "clean"]
    groups = {"clean": [reports["clean"]], "degraded": degraded}
    groups.update({family: [r for key, r in reports.items() if key != "clean" and key.rsplit("_s", 1)[0] == family]
                   for family in sorted({key.rsplit("_s", 1)[0] for key in reports if key != "clean"})})
    results = {}
    for condition, group in groups.items():
        oracle = paired_metrics(group, families, "oracle")
        edtc = oracle["metrics"]["sequence_mean_edtc"]
        if any(item["difference"] < -1e-8 for item in edtc["reference_minus_selector"].values()):
            raise ValueError("Oracle gap is negative")
        contrasts = {}
        for reference in REFERENCES:
            variants = [f"{reference}-{v}" for v in VARIANTS]
            if reference in families and all(name in families for name in variants):
                contrasts[reference] = paired_metrics(group, {name: families[name] for name in [reference, *variants]},
                                                       reference)
        feature_contrasts = {}
        for family in ("mlp", "vqc"):
            reference, reduced = f"full_{family}", f"masked_{family}"
            if reference in families and reduced in families:
                feature_contrasts[family] = paired_metrics(group, {name: families[name] for name in (reference, reduced)},
                                                           reference)
        results[condition] = {"oracle": oracle, "ablations": contrasts, "without_spatial": feature_contrasts}
    return {"by_condition": per_condition, "aggregated": results,
            "interval_scope": "Paired sequence bootstrap conditional on the frozen fits; EDTC intervals in native units."}


def production(output):
    joint = load_run(JOINT)
    # Pin all three selections and reuse the exact archived clean training sample.
    paths = {"original": BASE, "subsets": SUBSETS, "joint": JOINT}
    for name, path in paths.items():
        archive_selection(path, EXPECTED_SELECTIONS[name])
    models = load_reference_models(joint)
    return Followup(BASE, output, joint.plan, joint.training, models, archive_paths=paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("preflight-val", "fit", "val", "freeze", "preflight-test", "test", "report"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        run = production(args.output.resolve())
        limits = {"fit": len(run.tasks), "val": len(run.conditions("val")), "test": len(run.conditions("test"))}
        if args.stage in limits:
            if args.index is None or not 0 <= args.index < limits[args.stage]:
                parser.error("Task index outside the sealed design")
            if args.stage == "fit":
                run.fit(args.index)
            else:
                run.score(args.stage, args.index)
        elif args.stage.startswith("preflight-"):
            run.preflight(args.stage.removeprefix("preflight-"))
            if args.stage == "preflight-val":
                for model in run.models.values():
                    for seed in run.seeds:
                        item = model["files"][str(seed)]
                        if sha256_file(Path(item["path"])) != item["sha256"]:
                            raise ValueError("Archived checkpoint differs")
                print(f"Sealed {len(run.tasks)} matched ablation configurations, {len(run.tasks)*len(run.seeds)} fits.",
                      flush=True)
        else:
            {"freeze": run.freeze, "report": run.report}[args.stage]()


if __name__ == "__main__":
    main()
