"""Rehearse the full supervisor follow-up and verify deterministic rule routing."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import followup
from followup import Followup, FULL, RULES, add_baselines, choose_cases, native_input, merge_archives
from followup_timing import benchmark
from scripts.successor import box_selection_tuning as tuning
from scripts.successor.run_box_selection_pilot import selector_training_data
from src.thesis_experiments.box_selection import NeuralBoxSelector
from src.thesis_experiments.detector_cache import digest, iter_cache
from src.thesis_experiments.features import fit_features
from src.thesis_experiments.io import atomic_write_json, read_json
from src.thesis_experiments.provenance import sha256_file
from test_box_selection_tuning import BLUR, CLEAN, create_cache


def test_rule_routing_and_oracle():
    # Higher raw objectness, tie, RGB-only, thermal-only, neither, absent with a box.
    rgb = [0.8, 0.8, 0.6, None, None, 0.9]
    thermal = [0.9, 0.8, None, 0.7, None, None]
    rows = [{s: {"candidate": None if value is None else {"objectness": value}}
             for s, value in zip(("rgb", "thermal"), pair)} for pair in zip(rgb, thermal)]
    arrays = {"rgb_available": np.array([x is not None for x in rgb]),
              "thermal_available": np.array([x is not None for x in thermal]),
              "rgb_iou": np.array([.9, .8, .7, 0, 0, 0]),
              "thermal_iou": np.array([.2, .5, 0, .6, 0, 0]),
              "present": np.array([True, True, True, True, True, False]),
              "sequence_index": np.array([0] * 6)}
    report = {"sequences": ["seq"], "methods": {}}
    add_baselines(rows, report, arrays)
    np.testing.assert_array_equal(arrays["rgb_objectness_rule"], [False, False, True, False, False, True])
    np.testing.assert_array_equal(arrays["rgb_rgb_priority"], [True, True, True, False, False, True])
    np.testing.assert_array_equal(arrays["rgb_thermal_priority"], [False, False, True, False, False, True])
    np.testing.assert_array_equal(arrays["rgb_oracle"], [True, True, True, False, False, True])
    assert report["methods"]["oracle"]["edtc"][0] > report["methods"]["objectness_rule"]["edtc"][0]
    assert report["methods"]["oracle"]["correct"] == [2.0]


def test_reverse_encoding_and_no_entanglement():
    x = np.arange(16).reshape(2, 8) / 16
    masked = native_input(x, ["objectness"])
    reversed_inputs = native_input(x, ["objectness"], True)
    np.testing.assert_array_equal(reversed_inputs, masked[:, [4, 5, 6, 7, 0, 1, 2, 3]])
    torch.manual_seed(11)
    model = NeuralBoxSelector("vqc", depth=3, layout="none")
    with torch.inference_mode():
        p = model.basis_probabilities(torch.as_tensor(x, dtype=torch.float64)).numpy().reshape(2, 2, 2, 2, 2)
    for index in range(len(x)):
        marginals = [p[index].sum(axis=tuple(j for j in range(4) if j != i)) for i in range(4)]
        product = np.einsum("a,b,c,d->abcd", *marginals)
        np.testing.assert_allclose(p[index], product, atol=1e-12)


def test_full_rehearsal(tmp_path):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base, output = tmp_path / "baseline", tmp_path / "followup"
    membership = {s: [f"{s}-{i}" for i in range(2)] for s in ("train", "val", "test")}
    train = create_cache(tmp_path / "train", "train", CLEAN, membership["train"])
    conditions = [create_cache(tmp_path / s / c["id"], s, c, membership[s])
                  for s in ("val", "test") for c in (CLEAN, BLUR)]
    rows = list(iter_cache(Path(train["cache"]), expected_split="train"))
    features = fit_features(rows)
    inputs, labels, _ = selector_training_data(rows, features)
    protocol = {"seeds": [11, 22, 33], "batch_size": 24, "epochs": [1]}
    plan = {"body": {"conditions": conditions, "sequences": membership, "features": features, "protocol": protocol}}
    plan["id"] = digest(plan["body"])
    with tuning.publish(base / "training", {"plan": plan["id"], "stage": "training"}) as staging:
        np.savez_compressed(staging / "sample.npz", features=inputs, labels=labels)
    training = tuning.completed(base / "training", {"plan": plan["id"], "stage": "training"})
    models = {}
    folder = base / "models"
    folder.mkdir()
    for family, settings in (("mlp", {"widths": [8], "learning_rate": 0.03}),
                             ("vqc", {"depth": 3, "learning_rate": 0.03})):
        trial = {"family": family, "id": family, "settings": settings}
        files = {}
        for seed in protocol["seeds"]:
            info = tuning.neural_fit(trial, seed, protocol, inputs, labels, folder)
            path = folder / (tuning.fit_name(trial, 1, seed) + ".pt")
            files[str(seed)] = {"path": str(path), "sha256": sha256_file(path)}
        model = {"family": family, "settings": settings, "epoch": 1, "groups": list(FULL[1]),
                 "architecture": info["architecture"], "files": files}
        models[f"full_{family}"] = model
        models[f"masked_{family}"] = {**model, "groups": ["belief", "semantic", "objectness"]}
        models[f"joint_clean_{family}"] = {**model, "groups": ["objectness", "spatial"]}
        models[f"joint_degraded_{family}"] = {**model, "groups": ["objectness"]}
    run = Followup(base, output, plan, training, models)
    assert len(run.tasks) == 6
    run.preflight("val")
    with pytest.raises(FileNotFoundError):
        run.score("test", 0)
    for index in range(len(run.tasks)):
        run.fit(index)
    all_models = run.fitted()
    assert len(all_models) == len(models) + 6
    for reference, variant in run.tasks:
        current = all_models[f"{reference}-{variant}"]
        assert current["architecture"]["layout"] == ("none" if variant == "no_cnot" else "ring")
        # Reloading the trained reverse model must reproduce manual masked-and-swapped inference.
        if variant == "reverse_encoding":
            from joint_search import JointSearch
            manual = JointSearch.load_predictor({**current, "groups": list(FULL[1])}, 11)
            np.testing.assert_array_equal(run.load_predictor(current, 11)(inputs),
                                          manual(native_input(inputs, current["groups"], True)))
    for index in range(len(conditions)//2):
        run.score("val", index)
    run.freeze()
    run.freeze()
    marker, frozen = run.frozen()
    run.preflight("test")
    for index in range(len(conditions)//2):
        run.score("test", index)
    run.report()
    report = read_json(output / "results" / "summary.json")
    scores = report["test"]["by_condition"]["clean"]
    assert all(rule in scores for rule in RULES)
    assert min(x["oracle_gap_pp"] for x in scores.values()) >= -1e-8
    for regime in ("validation", "test"):
        ag = report[regime]["aggregated"]["degraded"]
        assert len(ag["ablations"]) == 3
        assert set(ag["without_spatial"]) == {"mlp", "vqc"}
        assert "brier" not in ag["oracle"]["metrics"]
    diag = read_json(output / "results" / "feature_diagnostics.json")
    assert diag["test"]["clean"]["sensors"]["rgb"]["present_candidates"] == 24
    benchmark(run, pairs=12, passes=1, warmup=2)
    timing = read_json(output / "timings" / "report.json")
    assert timing["methods"]["objectness_rule"]["decisions"] == 12


def test_case_selection_and_visual_export(tmp_path, monkeypatch):
    import visual_inputs
    rows = [{"sequence": f"s{i}", "frame": 1, "key": f"test/s{i}/000001", "ground_truth": {},
             "candidates": {}, "absolute_iou_difference": .1, "median_group_difference": .1}
            for i in range(6)]
    pools = {"clean": {d: {"records": [{**rows[i], "condition": "clean"}]}
                      for i,d in enumerate(("vqc_better", "mlp_better"))},
             "rgb_gaussian_blur_s3": {d: {"records": [{**rows[i+2], "condition": "rgb_gaussian_blur_s3"}]}
                      for i,d in enumerate(("vqc_better", "mlp_better"))},
             "thermal_gaussian_blur_s3": {d: {"records": [{**rows[i+4], "condition": "thermal_gaussian_blur_s3"}]}
                      for i,d in enumerate(("vqc_better", "mlp_better"))}}
    chosen = choose_cases(pools)
    assert len(chosen) == len({row["sequence"] for row in chosen}) == 6
    assert sum(row["direction"] == "vqc_better" for row in chosen) == 3
    assert visual_inputs.parse_condition("rgb_gaussian_blur_s3").severity == 3
    blank = np.zeros((3, 32, 32), dtype=np.float32)
    mock = SimpleNamespace(pixels_chw=blank, geometry=((16, 16), ((2, 2), (0, 0))), noise_seed_hex=None)
    monkeypatch.setattr(visual_inputs, "prepare_conditioned_sensor", lambda *args, **kwargs: mock)
    case = chosen[0]
    for sensor in ("rgb", "thermal"):
        case["candidates"][sensor] = {"box_xywh_native": [1, 2, 4, 4]}
        case["ground_truth"][sensor] = {"present": True, "box_valid": True, "box_xywh": [1, 2, 4, 4]}
        path = tmp_path / sensor / "test" / case["sequence"] / "images"
        path.mkdir(parents=True)
        (path / "000001.jpg").write_bytes(b"fixture")
    out = tmp_path / "out"
    out.mkdir()
    rendered = visual_inputs.prepare_case(case, out, tmp_path)
    assert rendered["images"]["rgb"]["candidate_xyxy"] == [2, 4, 10, 12]
    assert (out / "rgb-input.png").is_file()
    assert (out / "thermal-annotated.png").is_file()


def test_archive_replay_and_reuse(tmp_path, monkeypatch):
    task = {"condition": "clean", "split": "test", "rows": 1}
    plan = {"body": {"conditions": [task]}}
    method = {"edtc": [0.73], "correct": [1], "two_box_iou": [0.73], "present_iou": [0.73]}
    current = {"sequences": ["test-seq"], "support": {"frames": [1]}, "methods":
               {"spatial_rule": method, "rgb_priority": method, "thermal_priority": method}}
    for family in ("mlp", "vqc"):
        for prefix in ("full", "masked", "joint_clean", "joint_degraded"):
            current["methods"][f"{prefix}_{family}_11"] = method
    paths = {}
    subset_winners = {f: {"3": "belief-semantic-objectness"} for f in ("mlp", "vqc")}
    joint_winners = {f: f"{f}-test" for f in ("mlp", "vqc")}
    joint_selection = {"test_catalog": list(joint_winners.values()),
                       "regimes": {objective: {"winners": joint_winners} for objective in ("clean", "degraded")}}
    original_names = ["mlp", "vqc", "svm", "forest"]
    subset_names = [f"{f}-belief-semantic-objectness" for f in ("mlp", "vqc")]
    for name, selection, names in (("original", {}, original_names),
                                   ("subsets", {"winners": subset_winners}, subset_names),
                                   ("joint", joint_selection, list(joint_winners.values()))):
        root = tmp_path / name
        paths[name] = root
        with tuning.publish(root / "selected", {"plan": name}) as staging:
            atomic_write_json(staging / "selection.json", selection)
        selection_hash = digest(read_json(root / "selected" / "COMPLETED.json"))
        monkeypatch.setitem(followup.EXPECTED_SELECTIONS, name, selection_hash)
        archived = {**current, "methods": {"spatial_rule": method, "rgb_priority": method, "thermal_priority": method,
                                           **{f"{n}_11": method for n in names}}}
        with tuning.publish(root / "test" / "clean", {"plan": name, "task": task, "models": selection_hash}) as staging:
            atomic_write_json(staging / "scores.json", archived)
    output = {"clean": current}
    aliases = merge_archives(plan, output, paths, [11])
    assert aliases["full_forest"] == ["full_forest_11"]
    assert aliases["joint_search_mlp-test"] == ["joint_search_mlp-test_11"]
    assert output["clean"]["methods"]["full_svm_11"] == method
