"""Rehearse the joint search using real model fits and tiny detector-format caches."""
from pathlib import Path

import numpy as np
import pytest
import torch

from feature_subsets import FAMILIES, FULL, REDUCED
from joint_search import JointSearch, OPTIONS, selection_table
from scripts.successor import box_selection_tuning as tuning
from scripts.successor.run_box_selection_pilot import selector_training_data
from src.thesis_experiments.detector_cache import digest, iter_cache
from src.thesis_experiments.features import fit_features
from src.thesis_experiments.io import atomic_write_json, read_json
from test_box_selection_tuning import BLUR, CLEAN, create_cache
from timing import benchmark, summarize_timings


def test_rehearsal(tmp_path):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base, output = tmp_path / "baseline", tmp_path / "run"
    membership = {s: [f"{s}-{i}" for i in range(2)] for s in ("train", "val", "test")}
    train = create_cache(tmp_path / "train", "train", CLEAN, membership["train"])
    conditions = [create_cache(tmp_path / s / c["id"], s, c, membership[s])
                  for s in ("val", "test") for c in (CLEAN, BLUR)]
    rows = list(iter_cache(Path(train["cache"]), expected_split="train"))
    features = fit_features(rows)
    inputs, labels, _ = selector_training_data(rows, features)
    protocol = {"seeds": [11, 22, 33], "batch_size": 24}
    body = {"conditions": conditions, "sequences": membership, "features": features, "protocol": protocol}
    plan = {"body": body, "id": digest(body)}
    with tuning.publish(base / "training", {"plan": plan["id"], "stage": "training"}) as staging:
        np.savez_compressed(staging / "sample.npz", features=inputs, labels=labels)
    (base / "selected" / "frozen").mkdir(parents=True)
    atomic_write_json(base / "selected" / "selection.json", {"selected": {}})
    atomic_write_json(base / "selected" / "frozen" / "FROZEN.json", {})
    run = JointSearch(base, output, plan, "fixture", options={family: OPTIONS[family][:1] for family in FAMILIES},
                      epochs=(1, 2), reuse=False)
    assert len(run.new_trials) == 30
    run.preflight("val")
    with pytest.raises(FileNotFoundError):
        run.preflight("test")
    with pytest.raises(FileNotFoundError):
        run.test(0)
    for index in range(len(run.new_trials)):
        run.fit(index)
    run.fit(0)
    for index in range(len(run.conditions("val")) * run.shards):
        run.validation(index)
    run.freeze()
    run.freeze()
    marker, frozen = run.selection()
    assert len(frozen["models"]) == 60
    assert frozen["test_used_for_selection"] is False
    for objective, regime in frozen["regimes"].items():
        assert regime["winners"]["classical"] == regime["winners"]["mlp"]
        for family in FAMILIES:
            assert len(regime["by_subset"][family]) == 15
            assert set(regime["by_size"][family]) == {"1", "2", "3", "4"}
            assert all(frozen["validation"][regime["winners"][family]][objective] >=
                       frozen["validation"][winner][objective] for winner in regime["by_subset"][family].values())
        for subset, pair in regime["matched"].items():
            assert all(frozen["models"][name]["subset"] == subset for name in pair.values())
    run.preflight("test")
    for index in range(len(run.conditions("test"))):
        run.test(index)
    run.report()
    report = read_json(output / "results" / "summary.json")
    for objective, regime in report["test"].items():
        assert set(regime["vqc_vs_classical"]) == {"clean", "degraded", "thermal_gaussian_blur"}
        assert "brier" not in regime["fixed_rule_comparisons"]["vqc"]["clean"]["spatial_rule"]["metrics"]
        assert "brier" not in regime["fixed_rule_comparisons"]["vqc"]["clean"]["rgb_priority"]["metrics"]
        metric = regime["vqc_vs_classical"]["degraded"]["metrics"]["sequence_mean_edtc"]
        names = frozen["regimes"][objective]["winners"]
        contrast = metric["reference_minus_comparator"]
        assert contrast["difference"] == pytest.approx(metric["means"][names["vqc"]] -
                                                       metric["means"][names["classical"]])
        assert len(contrast["ci95"]) == 2
    benchmark(run, pipeline=False, project=tmp_path)
    timings = read_json(output / "timings" / "cpu" / "report.json")
    assert set(timings["roles"]) == {"clean-vqc", "clean-classical", "degraded-vqc", "degraded-classical"}
    assert timings["selector_seed"] == 11
    assert all(timing["median_ms"] > 0 for timing in timings["methods"].values())


def test_independent_selection_objectives_and_size_tie():
    candidates = {}
    scores = {}
    for family in FAMILIES:
        for index, (subset, groups) in enumerate((*REDUCED, FULL)):
            name = f"{family}-{subset}"
            candidates[name] = {"family": family, "subset": subset, "groups": groups}
            scores[name] = {"clean": -index, "degraded": index}
    candidates["svm-clean"] = {"family": "svm"}
    scores["svm-clean"] = {"clean": 10, "degraded": 1}
    choices = selection_table(candidates, scores)
    assert choices["clean"]["winners"]["classical"] == "svm-clean"
    assert choices["clean"]["winners"]["vqc"] == "vqc-belief"
    assert choices["degraded"]["winners"]["vqc"] == "vqc-full"
    assert choices["degraded"]["winners"]["classical"] == "mlp-full"


def test_gpu_deadline_summary():
    samples = [((3, 5, 6, 39_999_000), True), ((3, 5, 6, 40_001_000), True),
               ((3, 5, 1, 31_000_000), False)]
    result = summarize_timings(samples, pipeline=True)
    assert result["two_candidate_selector"]["decisions"] == 2
    assert result["two_candidate_within_40ms_percent"] == 50
    assert result["within_40ms_percent"] == pytest.approx(200/3)


def test_archived_classical_references_have_verified_identities(tmp_path):
    base = tmp_path / "baseline"
    plan = {"id": "test-plan", "body": {"protocol": {"seeds": [11, 22, 33]}}}
    with tuning.publish(base / "training", {"plan": plan["id"], "stage": "training"}) as staging:
        (staging / "sample.npz").write_bytes(b"fixture")
    training = tuning.completed(base / "training", {"plan": plan["id"], "stage": "training"})
    archive = {}
    for family in ("svm", "forest"):
        archive[family] = []
        for index, (clean, degraded) in enumerate(((0.81, 0.76), (0.80, 0.77))):
            trial = {"id": f"{family}-{index:02}", "family": family, "settings": {}}
            contract = {"plan": plan["id"], "trial": trial, "sample": digest(training)}
            with tuning.publish(base / "fits" / trial["id"], contract) as staging:
                for seed in plan["body"]["protocol"]["seeds"]:
                    (staging / (tuning.fit_name(trial, None, seed) + ".joblib")).write_bytes(b"test artifact")
            archive[family].append({"trial": trial, "clean_edtc": clean, "degraded_edtc": degraded})
    (base / "selected" / "frozen").mkdir(parents=True)
    atomic_write_json(base / "selected" / "selection.json", {"selected": {}, "trials": archive})
    atomic_write_json(base / "selected" / "frozen" / "FROZEN.json", {})
    run = JointSearch(base, tmp_path / "run", plan, "fixture", reuse=False)
    candidates, scores = run.classical_candidates()
    for family in ("svm", "forest"):
        assert scores[f"{family}-clean"]["clean"] == 0.81
        assert scores[f"{family}-degraded"]["degraded"] == 0.77
        assert candidates[f"{family}-clean"]["files"]["11"]["path"].endswith("-00_s11.joblib")
        assert len(candidates[f"{family}-degraded"]["files"]["11"]["sha256"]) == 64
