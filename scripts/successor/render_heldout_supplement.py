#!/usr/bin/env python3
"""Render presentation tables for the supplementary held-out analyses."""
import argparse
import json
from pathlib import Path
from statistics import median


def render(summary, accounting):
    groups = summary["conditions"]["clean"]["subgroups"]
    models = ("vqc", "mlp", "svm", "forest", "abf", "dbf")
    titles = ("VQC", "MLP", "RBF-SVM", "Forest", "ABF", "DBF")
    tags = {"LI": "Low illumination", "OC": "Occlusion", "FM": "Fast motion", "TC": "Thermal crossover"}
    text = ["# Held-out diagnostic and cost results", "",
            "Natural tags describe overlapping whole sequences. EDTC averages the sequences in each subset.",
            "", "## Natural difficulty on clean test", "",
            "| Subset | Sequences | Pairs | Present | " + " | ".join(titles) + " |",
            "|---|---:|---:|---:|" + "---:|" * len(titles)]
    for tag, name in tags.items():
        row = groups[tag]
        support = row["support"]
        scores = [row["models"][model]["edtc_sequence_mean"]["mean"] for model in models]
        text.append(f"| {name} | {support['sequences']} | {support['pairs']} | {support['present']} | "
                    + " | ".join("—" if s is None else f"{s:.6f}" for s in scores) + " |")

    text += ["", "## Validation-frozen disagreement cutoff", "",
             "High disagreement uses the strict cutoff d > 0.9904208779335022. "
             "Missing candidates and cross-class conflict are separate diagnostics.", "",
             "| Test coverage | Condition-pairs | High disagreement | High with either sensor missing | Positive inherited C | Positive DC |",
             "|---|---:|---:|---:|---:|---:|"]
    conditions = summary["conditions"]
    for label, names in (("Clean", ["clean"]), ("30 corruptions", [c for c in conditions if "_s" in c]),
                         ("Sensor dropouts", ["rgb_dropout", "thermal_dropout"])):
        counts = [conditions[name]["conflict"] for name in names]
        values = [sum(x["all"]["rows"] for x in counts),
                  sum(x["high_disagreement"]["rows"] for x in counts),
                  sum(x["high_disagreement"]["rgb_missing"]["positive"] +
                      x["high_disagreement"]["thermal_missing"]["positive"] for x in counts),
                  sum(x["all"]["inherited_conflict"]["positive"] for x in counts),
                  sum(x["all"]["degree_of_conflict"]["positive"] for x in counts)]
        # When both candidates are missing, d is zero and the frame cannot belong to the high group.
        text.append("| " + label + " | " + " | ".join(f"{v:,}" for v in values) + " |")

    text += ["", "## Fusion-only inference cost", "",
             "CPU partition rome, two threads, 128 pairs, three warm-ups and 20 timed calls. "
             "The medians exclude detectors, cache loading and metric computation.",
             "", "| Model | Median ms per 128 pairs | Fitted seeds |", "|---|---:|---:|"]
    for name, title in zip(models + ("gate",), titles + ("Learned gate",)):
        samples = [r["seconds_per_batch"] * 1000 for key, r in summary["inference_cost"]["models"].items()
                   if not key.startswith("ablation/") and r["kind"] == name]
        text.append(f"| {title} | {median(samples):.3f} | {len(samples)} |")
    train = summary["training_cost"]
    text += ["", "## Recorded fitting and cluster time", "",
             "| Training phase | Model | Fits | Summed seconds | Median seconds per fit |",
             "|---|---|---:|---:|---:|"]
    for phase, item in train.items():
        for name, model in item.get("models", {}).items():
            text.append(f"| {phase} | {name} | {model['fits']} | {model['sum_training_seconds']:.1f} | {model['median_training_seconds']:.1f} |")
    text += ["", f"The combined classical grid and loss pilot took {train['classical_grid_and_loss_pilot']['combined_seconds']:.1f} seconds locally. "
             f"The five local gate fits took {sum(train['gate_fits']['seconds_per_seed']):.1f} seconds in total. "
             "Neural fitting time includes the validation pass during early stopping. "
             "All five SVM fits contribute to measured development cost. Only seed 11 enters the final comparison.", "",
             "| Snellius stage | Tasks | Sum of task elapsed minutes |", "|---|---:|---:|"]
    for name, item in accounting["slurm"].items():
        text.append(f"| {name} | {item['jobs']} | {item['summed_task_elapsed_seconds']/60:.1f} |")
    text += ["", "Task times sum across parallel workers. Circuit timing measures CPU simulator cost.",
             "", "The JSON supplement retains subgroup metrics per condition, support counts and fitted-model sizes. "
             "Individual condition reports preserve undefined metrics."]
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    summary = json.loads((a.results / "supplement-summary.json").read_text())
    accounting = json.loads((a.results / "recorded-costs.json").read_text())
    (a.results / "METHOD_DIAGNOSTICS.md").write_text(render(summary, accounting))
