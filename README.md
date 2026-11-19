# Quantum and Classical Decision-Level Fusion for Multimodal Anti-UAV Detection

MSc thesis research building on the multimodal evidential-fusion work of
Suttorp et al. The research studies whether variational quantum representations improve
RGB--thermal decision-level fusion under clean, degraded, and missing-sensor conditions.

This repository is a successor to Suttorp's
[`mm-uav-threat-detection`](https://github.com/sharandaa/mm-uav-threat-detection) repository. A
substantial part of the detector, tracker, fusion, training, and evaluation code is reproduced
from that project and retained here to provide the experimental baseline. New contributions for
this thesis will be kept clearly distinguishable from the inherited implementation.

> **Project status:** the original experiment is complete through the 33 held-out
> conditions, circuit ablations, simulated circuit noise, subgroup diagnostics,
> and computational-cost comparison. This workspace remains active for follow-up
> experiments.

## Current thesis scope

The project uses a frozen RGB–thermal detector pair trained with Suttorp et al.'s released
procedure. Fusion operates on detector beliefs and uncertainty features. The completed comparison includes a variational quantum classifier,
an evidential MLP, an RBF-SVM, a random forest, and the inherited naive/ABF/DBF/gated fusion
baselines. The thesis manuscript and its experiment-design chapter are maintained privately.

## Repository map

- `src/thesis_experiments/` contains the current models, cache contracts and metrics.
- `scripts/successor/` contains the experiment entry points and Snellius jobs.
- `src/edtc_fusion/`, `resources/` and most top-level `scripts/` entries contain
  inherited baseline code and launchers.
- `experiments/protocol/` contains the frozen experiment contracts. Use a new
  version and run directory for follow-up experiments.

See [the experiment guide](docs/SUCCESSOR_EXPERIMENTS.md) for the workflow,
tests and locations of the completed results.
