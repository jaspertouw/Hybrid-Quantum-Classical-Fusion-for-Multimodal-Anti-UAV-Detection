# Extended box selection on Snellius

The bundle contains the sealed search plan, worker code, submission scripts and checksums. It refers to the original detector caches by path and digest. The bundle contains no images, test labels or test predictions.

## Search and evaluation

The search uses 15 MLP configurations and 12 each for the VQC, RBF-SVM and random forest. Each configuration uses three seeds. Neural training runs once to 100 epochs per seed and saves checkpoints at 30, 60 and 100. This yields 153 final training runs and 315 configuration–checkpoint–seed candidates scored per validation condition. The search stays on the original clean 20,000-pair sample. SVM scaling and calibration use training only, with calibration based on sequence-disjoint folds.

The job sequence is preflight, sample preparation, model fits, clean and degraded validation, then selection. Mean sequence EDTC across all 30 degraded validation conditions selects one configuration and, where applicable, one common checkpoint per family. An exact tie uses the grid order in the sealed plan and then the earlier checkpoint. The highest-scoring classical family on the same validation metric becomes the primary comparator. The analysis logs per-condition scores, fit times, model sizes and an empirical factorial variance breakdown, including interactions. Importance describes variation across this grid.

Selection seals the fits before the evaluation stage can read any test cache. Evaluation scores clean and degraded test once per selected fit, saves frame predictions and per-sequence scores, and reports paired 95% intervals and per-fit metrics. The primary comparison is aggregate degraded-test EDTC for the VQC versus the named classical comparator. The 2,000 bootstrap replicates resample whole sequences with the conditions and model fits paired. The original test results informed this follow-up, so it remains a sensitivity check on the same benchmark.

## Commands after staging

Stage the archive and its checksum in a **new** Snellius project directory. Verify and extract from there.

```bash
sha256sum -c bundle.tar.gz.sha256
tar -xzf bundle.tar.gz
sha256sum -c checksums.txt
bash scripts/successor/submit_box_selection_tuning.sh development
```

The development preflight checks the code and the 32 development cache manifests. The CPU jobs use the existing pinned fusion environment on the Rome partition. Arrays allow eight simultaneous fit tasks and six simultaneous validation tasks. Planned wall-time limits are 20 minutes per fit task and two hours per validation condition. Those are job limits, not measured durations for the extended run.

Review `selected/selection.json` after the freeze job succeeds. It records the frozen settings, the original clean-validation replay, and the primary comparator. Then submit evaluation.

```bash
bash scripts/successor/submit_box_selection_tuning.sh evaluation
```

The evaluation preflight verifies the frozen selection and the 31 test cache manifests. The default test path is the original shared-scratch location. If an exact copy has moved, set `TUNING_TEST_CACHE_ROOT` to the directory containing the condition folders before submission. Each cache must match the original manifest SHA-256. If the scratch copies have expired and no exact copy is available, restage the verified detector outputs before evaluation. Keep the chosen model settings sealed if test inputs need to be restored.

Results appear in `results/summary.json`, with raw test outputs under `test/`. The CPU selector benchmark times all fitted seeds on the matched clean validation sample. The GPU full-pipeline benchmark uses seed 11 for each learned family and the same A100 measurement protocol as the original run. Timing outputs are `timings/selector-cpu.json` and `timings/a100-pipeline.json`. The latter requires the existing detector environment and frozen extraction checkout.

The launcher records job IDs in `jobs/`. Re-running it reuses recorded submission IDs. For a failed task, check its log and Slurm state before retrying. Completed task outputs are reused after hash verification. If a timeout left a lock, inspect its recorded owner and verify that job is inactive before clearing the lock. Use a fresh bundle if the sealed search plan or input hashes change.
