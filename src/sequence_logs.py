"""Frame-aligned readers shared by the EDTC uncertainty analyses."""

import csv
import json
from pathlib import Path


def load_seq_log(csv_path: Path):
    """Read one detector or tracker log in frame order, retaining the CSV headers."""
    with open(csv_path, newline="") as handle:
        return list(csv.DictReader(handle))


def load_predictions(txt_path: Path):
    """Read native xywh boxes, keeping a zero box for each blank frame."""
    predictions = []
    with open(txt_path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                fields = line.replace("\t", ",").split(",")
                predictions.append([float(value) for value in fields[:4]])
            else:
                predictions.append([0.0, 0.0, 0.0, 0.0])
    return predictions


def load_labels(seq_dir: Path):
    """Return thermal visibility and boxes followed by RGB visibility and boxes."""
    with (seq_dir / "IR_label.json").open() as handle:
        thermal = json.load(handle)
    with (seq_dir / "visible_label.json").open() as handle:
        rgb = json.load(handle)
    return thermal["exist"], thermal["gt_rect"], rgb["exist"], rgb["gt_rect"]
