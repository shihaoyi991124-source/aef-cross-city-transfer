# Reproduction tests — 26 November 2026

The candidate was checked in a newly created, isolated Python 3.10.11 environment. Core and full computational dependencies installed successfully; `pip check`, syntax and entry-point tests are recorded separately. No training, model inference, Earth Engine query or source-data download occurred. Optional rasterio/geopandas and data-dependent Figure 2 rendering were not exercised.

| Check | Result |
|---|---|
| Lightweight unit tests | 6 passed |
| Unique released CSVs | 95, all readable with recorded SHA |
| E1 arithmetic/rules | Both agreement versions and all 64 stratified groups reproduced from aggregates; 420 retained |
| E2 | 3200 rows / 76800 metric cells; maximum error 5e-11, tolerance 1e-9 |
| Exact QAP | Five original tests, 120 node permutations each, original functions |
| E3 | Original 100 plus additional 200 contrasts; three allocation means and negative Beijing pattern reproduced |
| Confusion-matrix arithmetic | 690 matrices; maximum metric error 5e-11 |
| Foreign risk validation | Frozen point/equal-weight aggregate errors recomputed without recalibration |
| Historical reconstruction summaries | 25 source and 5 pooled records checked; pooled 80,283 probability components match in saved summaries |
| Figure replay | Existing programs for main Figures 1,3–6 and supplementary S21–S24 ran successfully in a new workspace |

These are aggregate/function/figure checks, not end-to-end benchmark reconstruction. Individual predictions, training and imagery/reference qualification are not revalidated. Figure replay preserves frozen values and plot methods; PDF timestamps/font environments need not yield identical image bytes. The first packaging test exposed a missing output directory; the workspace preparation was corrected without changing figure data or scientific code.
