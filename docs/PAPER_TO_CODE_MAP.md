# Paper-to-code map

Research implementations are under scripts/research/; final plotting entry points are under scripts/plotting/. Current results are under results/final_figures/.

| Experiment | Paper location | Implementation | Scope |
|---|---|---|---|
| Development benchmark and directed transfer | 3.1; 4.1.1; Figure 3; Tables 1–2 | scripts/07_multicity_transfer_matrix.py | Original processed Parquet/splits required |
| Support mismatch, QAP and source selection | 3.2; 4.2.1; Figure 5; Table 7 | scripts/07b_transfer_decomposition.py | QAP arithmetic replay from released pair table; raw support distances require embeddings |
| Few-shot target adaptation | 3.3; 4.1.2 | scripts/04_fewshot_adaptation.py | Authorized sample-level data required |
| R1/R4 calibration and original external validation | 3.4; 3.8; 4.2.2; Figure 6; Table 8 | scripts/08_label_free_transfer_risk.py; scripts/09b_phaseA_freeze_external_predictions.py; scripts/09b_phaseB_reveal_external_outcomes.py | Original phase order and calibration fixed; no risk refitting in reproduction tests |
| Full-data pooling and ensemble | 3.5; 4.1.3; Figure 4; Table 3 | scripts/08_label_free_transfer_risk.py; scripts/09b_phaseA_freeze_external_predictions.py | Raw inputs/weights required for predictions; aggregate charts supplied |
| Repeated equal-budget robustness | 3.6; 4.1.4; Table 4; Supplementary S14–S16 and S23–S24 | scripts/20c2_equal_budget_pooled.py; outputs/ijde_revision/stage21b_r1/E3_REPRODUCE.py | 300 run contrasts and figures replay from aggregates; no retraining |
| Hypothetical class priors | 3.7; 4.2.4; Supplementary S13 and S21–S22 | outputs/ijde_revision/stage21b/E2_REPRODUCE.py | All 3,200 scenario rows checked using original functions |
| Johannesburg international comparison | 3.9; 4.1.5; 4.2.3; Figure 7; Tables 5 and 9 | outputs/ijde_revision/stage21c_e4_johannesburg_target_reference_execution_v1/; outputs/ijde_revision/stage21c_e4_johannesburg_pooled5_comparison_v1/; analysis/johannesburg_predicted_class_distance.py | Completed R1/R4 results; R1 uses the original calibrator and saved predictions after target-reference outcomes were available. Current tables: results/final_figures/. |
| Fort Worth Phase A/B | 3.9; 4.1.5; 4.2.3; Tables 5 and 9 | outputs/ijde_revision/stage21c_e4_fort_worth_phase_a_v1/; outputs/ijde_revision/stage21c_e4_fort_worth_phase_b_v1/ | Predictions/risk frozen before label reveal; individual files not redistributed |
| Source/POOLED5 reconstruction equivalence | 3.9; Supplementary S19 | outputs/ijde_revision/stage21c_e4_r3/; outputs/ijde_revision/stage21c_e4_pooled5_reconstruction_all5_v1/ | Saved summaries supplied; exact historical-input prediction equivalence, not recovered original bytes |
| Two reference-review versions | 3.10; 4.1.6; Table 6; Supplementary S17–S18 | outputs/ijde_revision/e1_final_author_revision_20261125_v1/scripts/01_apply_author_revision_and_summarize.py | Original rules and aggregate two-version checks supplied; observations/screenshots withheld |
| Main Figure 2 | 2.1; Figure 2 | ../plotting/framework_and_geographic_context.py | Final layout; separately authorized real rasters and sample positions required |
| Main/supplementary figure programs | Figures 1–7 and supplementary materials | scripts/paper_figures/; ../plotting/framework_and_geographic_context.py; ../plotting/international_validation_and_prior_sensitivity.py; outputs/ijde_revision/stage21b/E2_POSTPROCESS.py; outputs/ijde_revision/stage21b_r1/E3_FIGURES.py | Final plotting entry points and historical scientific functions; Figure 2 requires authorized imagery/sample inputs |

Historical scientific module names and hash-bound strings are retained. See docs/CURRENT_RESULTS_INDEX.md for current versus historical result files.
