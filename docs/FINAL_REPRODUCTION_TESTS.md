# Reproduction checks for the submission-review candidate

An isolated Python 3.10 environment was used for six unit tests, the 95-file historical aggregate check,
the current risk-table contract check, and current Figure 1 / Figure 7 / Figure S21 replay.
All passed. Current Figure 1, Figure 7 and S21 raster output matched the executed manuscript-source
output pixel for pixel; all 300 S21 cell values and Figure 7 performance summaries were unchanged.
Figure 2's formal artwork was retained byte for byte; its authorized imagery and sample inputs are
not included in this package and were not reacquired in these tests.

The aggregate checks cover E1 first-pass and amended results, hypothetical class priors, exact QAP,
repeated equal-budget allocations, recorded confusion-matrix metrics, international risk and
historical model-output-equivalence summaries. The current check verifies completed Johannesburg
predicted-class-distance results and the original saved calibration coefficients.

The final archive is also extracted to a new directory for unit, aggregate and contract tests.
Machine-generated results and the tested environment are recorded in provenance/.
These are aggregate and drawing tests, without classifier training, target inference, imagery
download or calibration refitting. Full retraining and probability replay require separately
obtained sample-level inputs, model files and provenance manifests.
