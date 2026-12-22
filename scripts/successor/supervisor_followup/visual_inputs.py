"""Reproduce the exact resized RGB/thermal detector input for selected test cases."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.thesis_experiments.corruptions import Condition, FrameKey
from src.thesis_experiments.degraded_inputs import prepare_conditioned_sensor
from src.thesis_experiments.provenance import sha256_file

from src.thesis_experiments.io import atomic_write_json


def xyxy_on_input(box, geometry, width, height):
    x, y, w, h = box
    _, (ratio, pad) = geometry
    return [int(np.clip(round(value), 0, limit - 1)) for value, limit in
            ((x * ratio[0] + pad[0], width), (y * ratio[1] + pad[1], height),
             ((x + w) * ratio[0] + pad[0], width), ((y + h) * ratio[1] + pad[1], height))]


def parse_condition(name):
    if name == "clean":
        return Condition()
    sensor, corruption = name.rsplit("_s", 1)[0].split("_", 1)
    return Condition(corruption, sensor, int(name.rsplit("_s", 1)[1]))


def draw_box(image, coords, color):
    cv2.rectangle(image, tuple(coords[:2]), tuple(coords[2:]), color, 1, lineType=cv2.LINE_8)


def prepare_case(case, output, derived):
    frame = FrameKey("test", case["sequence"], case["frame"])
    condition = parse_condition(case["condition"])
    results = {}
    for sensor in ("rgb", "thermal"):
        original = derived / sensor / "test" / frame.sequence / "images" / f"{frame.frame:06d}.jpg"
        prepared = prepare_conditioned_sensor(original, sensor, frame, condition, imgsz=640, stride=32)
        pixels = np.ascontiguousarray(np.rint(prepared.pixels_chw.transpose(1, 2, 0)[:, :, ::-1] * 255).astype(np.uint8))
        height, width = pixels.shape[:2]
        native_box = case["candidates"][sensor]["box_xywh_native"]
        candidate = xyxy_on_input(native_box, prepared.geometry, width, height)
        gt = case["ground_truth"][sensor]
        truth = xyxy_on_input(gt["box_xywh"], prepared.geometry, width, height) if gt["present"] and gt["box_valid"] else None
        raw = output / f"{sensor}-input.png"
        annotated = output / f"{sensor}-annotated.png"
        if not cv2.imwrite(str(raw), pixels):
            raise OSError(f"Could not write {raw}")
        draw_box(pixels, candidate, (0, 170, 255))
        if truth is not None:
            draw_box(pixels, truth, (0, 255, 0))
        if not cv2.imwrite(str(annotated), pixels):
            raise OSError(f"Could not write {annotated}")
        results[sensor] = {"candidate_xyxy": candidate, "ground_truth_xyxy": truth,
                           "source_sha256": sha256_file(original), "noise_seed": prepared.noise_seed_hex,
                           "input_sha256": sha256_file(raw), "annotated_sha256": sha256_file(annotated)}
    return {**case, "images": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("derived", type=Path)
    args = parser.parse_args()
    source = args.run / "results" / "visual_cases.json"
    manifest = json.loads((source.parent / "COMPLETED.json").read_text())
    if sha256_file(source) != manifest["files"][source.name]:
        raise ValueError("Visual case selection checksum differs")
    output = args.run / "visual_inputs"
    if (output / "COMPLETED.json").exists():
        record = json.loads((output / "COMPLETED.json").read_text())
        if record["cases_sha256"] != sha256_file(source):
            raise ValueError("Existing visual inputs refer to different cases")
        for name, checksum in record["files"].items():
            if sha256_file(output / name) != checksum:
                raise ValueError(f"Existing image checksum differs: {name}")
        return
    output.mkdir(exist_ok=True)
    records = []
    for index, case in enumerate(json.loads(source.read_text()), start=1):
        folder = output / f"case-{index:02}"
        folder.mkdir(exist_ok=True)
        records.append({"folder": folder.name, **prepare_case(case, folder, args.derived)})
    atomic_write_json(output / "cases.json", records)
    files = {path.relative_to(output).as_posix(): sha256_file(path) for path in output.rglob("*") if path.is_file()}
    atomic_write_json(output / "COMPLETED.json", {"cases_sha256": sha256_file(source), "files": files})
    print(f"Exported {len(records)} visual cases without detector inference.", flush=True)


if __name__ == "__main__":
    main()
