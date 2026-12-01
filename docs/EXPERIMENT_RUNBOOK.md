# Computational runbook

Start with `scripts/reproduce.py` and the aggregate-supported figure replay. These are the only experiment-related commands exercised for this release candidate.

For a new authorized data-dependent rerun, first materialize a new workspace and supply the prerequisites described in `DATA_ACQUISITION.md`. Resolve every original manifest/hash/environment gate; do not remove a gate to make a rerun appear historical. Run commands from that workspace. Original entry points and required inputs/outputs can be read from the path constants and `provenance/source_map.csv`.

| Workflow | Entry points in materialized workspace | Major inputs | Outputs |
|---|---|---|---|
| Build data | `scripts/01_build_dataset.py`, `06_multicity_dataset_integration.py`, `09a_external_dataset_audit.py` | Label/annual export CSVs with string IDs | Processed Parquets, quality summaries |
| Development models | `scripts/07_multicity_transfer_matrix.py` | Five-city data, config and spatial split contract | Same/cross-city matrices, paired gaps, support summaries |
| Adaptation/support | `04_fewshot_adaptation.py`, `05_transfer_asymmetry_analysis.py`, `07b_transfer_decomposition.py` in `scripts/` | Frozen partitions, predictions and embeddings | Adaptation/support/QAP outputs |
| Risk/pooling | `scripts/08_label_free_transfer_risk.py` | Development features and calibration outcomes | Calibrators, source/pool/ensemble summaries |
| Original external | `scripts/09b_phaseA_freeze_external_predictions.py`, then separate Phase B | Frozen sources/features; target labels withheld in A | Frozen probabilities/risk; later outcome/gap evaluation |
| Equal-budget | `scripts/20c2_equal_budget_pooled.py`; `outputs/ijde_revision/stage21b_r1/E3_REPRODUCE.py` | Original A/C, source-only whole-block allocations and binding protocols | Original 100/new 200 B fits; independent result directories |
| Source reconstruction | R2 pilot and R3 worker/reload programs under `outputs/ijde_revision/` | Exact original data/config/order and CD/HZ individual predictions | Native model, selected iterations, equivalence/reload records |
| International targets | Target-specific inference/reference/ensemble/pool programs under `outputs/ijde_revision/` | Frozen 192 features, splits, reconstructed weights and phase contracts | Separate predictions, metrics, paired gaps and equal-weight sensitivity |
| E1 statistics | Two-version comparison program under `outputs/ijde_revision/e1_final_author_revision_20261125_v1/scripts/` | Frozen readings, consensus linkage and documented nine state-cell amendments | Preserved first pass, amended summaries and expanded matrices |

Some original programs have top-level execution and strict Windows resource/DLL checks. Do not import them to inspect functions. The safe reproduction runner compiles selected function definitions only. Full model workflows are supplied for method transparency, not scheduled or executed here. The historical hash chain refers to original code bytes; sanitized code has a separate hash and must never be represented as the same archived file.

No target test label selects a hyperparameter, seed, source member or stopping iteration. The original local-minus-transfer gap uses identical seed-specific target test IDs. Negative Beijing and Johannesburg results remain in the released aggregates. Training and allocation repeats are not independent geographic replication.
