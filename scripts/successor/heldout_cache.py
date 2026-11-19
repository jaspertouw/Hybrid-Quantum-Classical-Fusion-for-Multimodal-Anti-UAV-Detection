#!/usr/bin/env python3
"""Prepare and extract held-out detector caches, or rehearse on validation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.successor.build_detector_cache import Engine, descriptor, detector_contracts, select_frames
from scripts.successor.prepare_detector_data import prepare_sequence
from src.thesis_experiments import detector_cache as cache
from src.thesis_experiments.corruptions import conditions
from src.thesis_experiments.detector_contract import EXPECTED_PROTOCOL_SHA256
from src.thesis_experiments.manifest import _build_manifest
from src.thesis_experiments.provenance import sha256_file


def require_release(a):
    if a.release is None or a.release_sha256 is None:
        raise ValueError("Held-out mode requires the reviewed release and its SHA-256")
    if sha256_file(a.release) != a.release_sha256:
        raise ValueError("Held-out release hash mismatch")
    release = json.loads(a.release.read_text())
    if release["protocol_sha256"] != EXPECTED_PROTOCOL_SHA256 or release["status"] != "frozen_for_heldout":
        raise ValueError("Held-out release is not frozen")
    for name, digest in release["files"].items():
        path = (a.release.parent / name).resolve()
        if not path.is_relative_to(a.release.parent.resolve()) or sha256_file(path) != digest:
            raise ValueError(f"Release artifact mismatch: {name}")
    for name, digest in release["source_files"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha256_file(path) != digest:
            raise ValueError(f"Release source mismatch: {name}")
    if "selection-draft.json" not in release["files"]:
        raise ValueError("Release is missing its selection manifest")
    selection = json.loads((a.release.parent / "selection-draft.json").read_text())
    if ("high_disagreement" not in selection or len(selection["models"]) != 21
            or len(selection["ablation_models"]) != 30
            or selection["conditions"] != [c.identifier for c in conditions()]):
        raise ValueError("Incomplete frozen selection")
    for fit in selection["models"] + selection["ablation_models"]:
        if release["files"].get(fit["path"]) != fit["sha256"]:
            raise ValueError("Unbound model checkpoint in frozen selection")
    return release


def prepare(a, protocol):
    if a.rehearsal:
        raise ValueError("Rehearsal uses the existing validation JPEGs")
    dataset, derived = a.dataset.resolve(), a.derived.resolve()
    if not dataset.is_relative_to(Path("/scratch-shared").resolve()) or not derived.is_relative_to(Path("/scratch-shared").resolve()):
        raise ValueError("Large held-out inputs and derived files must use shared scratch")
    names = sorted(path.name for path in (dataset / "test").iterdir() if path.is_dir())
    expected = protocol["dataset"]["expected_sequence_counts"]["test"]
    membership = hashlib.sha256("".join(name + "\n" for name in names).encode()).hexdigest()
    if len(names) != expected or membership != protocol["dataset"]["membership_sha256"]["test"]:
        raise ValueError("Held-out sequence membership differs from protocol")
    tasks = [(str(dataset), str(derived), "test", name) for name in names]
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        for result in executor.map(prepare_sequence, tasks):
            print("Prepared", result["sequence"], flush=True)
    _build_manifest(dataset, a.manifest, a.manifest.with_suffix(".summary.json"),
                    derived_root=derived, selected_splits=("test",), check_images=False,
                    sequence_counts={"test": expected})


def extract(a, pair, corruption_path):
    split = "val" if a.rehearsal else "test"
    manifest = pair.development_manifest_path if a.rehearsal else a.manifest
    if not a.rehearsal:
        summary = json.loads(manifest.with_suffix(".summary.json").read_text())
        if (summary["manifest_sha256"] != sha256_file(manifest)
                or Path(summary["derived_root"]) != a.derived.resolve()):
            raise ValueError("Held-out manifest/derived root mismatch")
    grouped = select_frames(manifest, split, pilot=a.rehearsal, per_sequence=3,
                            sequence_limit=2 if a.rehearsal else None)
    descriptors = list(conditions())
    if not 0 <= a.index < len(descriptors):
        raise ValueError("Condition index outside the protocol")
    condition = descriptors[a.index]
    desc = descriptor(condition)
    keys = {row["key"] for frames in grouped.values() for row in frames}
    context = {"split": split, "mode": "rehearsal" if a.rehearsal else "heldout",
               "manifest_sha256": sha256_file(manifest), "release_sha256": a.release_sha256,
               "phase2_sha256": sha256_file(a.phase2), "corruption_sha256": sha256_file(corruption_path),
               "source_sha256": sha256_file(Path(__file__)),
               "cache_source_sha256": sha256_file(Path(cache.__file__)),
               "engine_source_sha256": sha256_file(ROOT / "scripts/successor/build_detector_cache.py"),
               "conditions": [desc], "selected_keys_sha256": cache.digest(sorted(keys))}
    clean = {}
    if a.index:
        parent = a.output / "clean"
        metadata = json.loads((parent / "CACHE.json").read_text())
        expected_parent = {**context, "conditions": [descriptor(descriptors[0])]}
        parent_context = metadata["context"]
        if any(parent_context.get(k) != v for k, v in expected_parent.items()):
            raise ValueError("Clean parent contract differs")
        context["clean_parent_context_id"] = metadata["context_id"]
        context["clean_parent_completion_sha256"] = sha256_file(parent / "COMPLETED.json")
        clean = {r["key"]: r for r in cache.iter_cache(parent, expected_split=split)}
        if set(clean) != keys:
            raise ValueError("Clean parent lacks paired frames")
    root = a.output / condition.identifier
    identifier = cache.initialize(root, context)
    engine = None
    for index, (sequence, frames) in enumerate(grouped.items(), 1):
        shard = cache.shard_path(root, desc, sequence)
        if shard.exists():
            cache.read_shard(shard, desc, identifier, frames, expected_split=split)
            continue
        sensors = {}
        for sensor in cache.SENSORS:
            if a.index and condition.sensor != sensor:
                sensors[sensor] = {f["key"]: clean[f["key"]][sensor] for f in frames}
            elif condition.corruption == "dropout":
                sensors[sensor] = {f["key"]: cache.sensor_record(
                    None, omitted=True, source_condition=condition.identifier) for f in frames}
            else:
                if engine is None:
                    engine = Engine(pair, a.derived.resolve(), a.workers)
                sensors[sensor] = engine.infer(frames, sensor, condition)
        rows = [cache.make_row(f, desc, {s: sensors[s][f["key"]] for s in cache.SENSORS},
                               identifier, expected_split=split) for f in frames]
        cache.write_shard(shard, rows, desc, identifier, frames, expected_split=split)
        print(f"{condition.identifier}: {index}/{len(grouped)} sequences", flush=True)
    cache.finalize(root, identifier, grouped, [desc], expected_split=split)


def verify(a):
    split = "val" if a.rehearsal else "test"
    selected = list(conditions())
    if a.rehearsal:
        selected = [selected[i] for i in (0, 1, len(selected) - 1)]
    marks = {}
    clean = {}
    for condition in selected:
        root = a.output / condition.identifier
        metadata = json.loads((root / "CACHE.json").read_text())
        context = metadata["context"]
        if (context["release_sha256"] != a.release_sha256
                or context["conditions"] != [descriptor(condition)]):
            raise ValueError(f"Cache contract mismatch for {condition.identifier}")
        rows = {r["key"]: r for r in cache.iter_cache(root, expected_split=split)}
        if condition.corruption == "clean":
            clean = rows
        else:
            other = "thermal" if condition.sensor == "rgb" else "rgb"
            if context["clean_parent_completion_sha256"] != marks["clean"]:
                raise ValueError(f"Clean parent changed for {condition.identifier}")
            if rows.keys() != clean.keys():
                raise ValueError(f"Paired coverage mismatch for {condition.identifier}")
            for key, row in rows.items():
                parent = clean[key]
                if any(row[k] != parent[k] for k in (other, "attributes", "ground_truth", "paired_presence")):
                    raise ValueError(f"Parent data changed for {key}")
        marks[condition.identifier] = sha256_file(root / "COMPLETED.json")
        print(condition.identifier, len(rows), "verified", flush=True)
    cache.immutable_json(a.output / "VERIFIED.json",
                         {"split": split, "pairs": len(clean), "conditions": marks,
                          "release_sha256": a.release_sha256})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "extract", "verify"))
    for name in ("dataset", "derived", "manifest", "phase2", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--rehearsal", action="store_true")
    p.add_argument("--release", type=Path)
    p.add_argument("--release-sha256")
    a = p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    protocol_path = ROOT / "experiments/protocol/v1.json"
    if sha256_file(protocol_path) != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("Frozen protocol identity mismatch")
    if not a.rehearsal:
        require_release(a)
    elif (a.dataset / "test").exists():
        raise ValueError("Rehearsal requires a development-only dataset")
    _, pair, corruption_path = detector_contracts(a.phase2, ROOT)
    if a.stage == "prepare":
        prepare(a, json.loads(protocol_path.read_text()))
    elif a.stage == "extract":
        extract(a, pair, corruption_path)
    else:
        verify(a)


if __name__ == "__main__":
    main()
