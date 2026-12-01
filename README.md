# Cross-city transfer with frozen AlphaEarth embeddings

Research code and selected aggregate results for *Cross-City Transfer Risk and Pooled-Source Training with Frozen AlphaEarth Foundations Embeddings for Urban Expansion Mapping*.

**Version 1.1.0.** This source tree extends the original five-development/two-external-city package with the completed reference review, class-prior sensitivity, repeated equal-budget allocations, and Johannesburg/Fort Worth evaluations. The final figure inputs include the completed Johannesburg predicted-class distance calculation, using the unchanged original calibrator and saved predictions.

## Quick start: aggregate reproduction

Use Python 3.10 or 3.11 in a new environment:

```bash
python -m venv .venv
# Activate .venv using the command for your operating system.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/reproduce.py --output generated/checks
python scripts/plotting/replay_frozen_figures.py --workspace generated/figure_workspace
```

These commands read released aggregates, check the original mathematical functions and regenerate supported figures. They do not train a classifier, run model inference, reveal new labels, refit risk calibration, or download imagery. `generated/figure_workspace` must be new or empty.

## Contents

| Directory | Purpose |
|---|---|
| `scripts/research/` | Executed project implementations, with machine/asset locations parameterized or removed and original function names retained |
| `scripts/reproduce.py` | Safe entry point for aggregate numerical checks |
| `scripts/plotting/` | Entry point for existing frozen-input figure programs |
| `configs/` | Original classifier configuration, fixed seeds/features, sensitivity specifications |
| `results/frozen/` | Deduplicated aggregate CSVs with unchanged scientific cells; no individual benchmark records |
| `provenance/` | Original-to-packaged hashes, result paths, historical execution/environment and file manifest |
| `docs/` | Experimental commands, data prerequisites, paper mapping and reproduction boundaries |
| `tests/` | Lightweight scientific and input/output contract checks |
| `third_party/` | Four MIT-licensed plotting utilities with the original copyright notice |

See [the paper/code map](docs/PAPER_TO_CODE_MAP.md), [reproduction scope](docs/REPRODUCTION_SCOPE.md) and [data prerequisites](docs/DATA_ACQUISITION.md). Original CSVs in results/frozen have one physical copy per hash; `provenance/result_manifest.csv` maps all original locations to that copy.

## Full computational workflows

Install `requirements-full.txt` for the original computational dependencies. Figure 2 additionally needs rasterio/geopandas and separately acquired authorized rasters, sample positions and Natural Earth context. Materialize the original relative layout without running it:

```bash
python scripts/prepare_workspace.py --destination generated/research_workspace
```

The research code keeps original filenames and scientific function names because later programs import them and historical manifests bind their contents. New entry points and configurations provide a common interface; cosmetic renaming of scientific functions was avoided. Read `docs/EXPERIMENT_RUNBOOK.md` before running any data-dependent workflow. Missing inputs and unchanged historical hash gates deliberately stop an incomplete replay.

## Scientific contracts

The original class definitions, 2020/2022/2024 features, five seeds, spatial partitions, classifier settings and paired target-test gap definition are retained. Entropy was selected post hoc during development; original external predictions then preceded outcome reveal. Johannesburg and Fort Worth have distinct documented post-review sequences. Pooled models were reconstructed after review and matched checked historical prediction outputs; original model bytes were not recovered. Native-pixel equal weighting is an evaluation sensitivity analysis and does not replace the original label-point analysis. Equal-budget training/allocation repetitions share five development targets.

## Sharing and attribution

The [MIT License](LICENSE) covers project code. Third-party plotting utility notices are retained separately. It does not grant rights in provider imagery, embedding matrices or result tables. `results/` contains selected project-derived aggregates; no separate Creative Commons data license is asserted. Upstream provider terms continue to apply.

Raw imagery, Google Earth Pro screenshots, sample-level benchmark/annotation tables, coordinates and prediction probabilities, processed embedding Parquets, private assets, model binaries, credentials, chat/session records and Git history are excluded. See [sharing terms](docs/LICENSE_AND_DATA_TERMS.md).

OpenAI Codex assisted with research-code implementation and figure-drawing code; the authors reviewed scientific definitions, inputs, outputs and interpretations. The manuscript's truthful AI-assistance disclosure is retained; see [the disclosure note](docs/AI_ASSISTANCE.md).

This is an identified research-code repository, **not an anonymous review link**. Required copyright notices and scholarly authorship remain. Version-specific archival identifiers are supplied with the verified release record.

The E1 implementation retains the six documented amendment rules (nine year-state changes), also described in Supplementary Table S18. The 420-point annotation workbook, original consensus linkage and point coordinates are not distributed.


## Final manuscript figure entry points

~~~bash
python scripts/plotting/international_validation_and_prior_sensitivity.py --data-dir results/final_figures --output-dir generated/final_figures
python scripts/plotting/framework_and_geographic_context.py --figure 1 --output-dir generated/framework
~~~

Figure 2 uses the same entry point with --figure 2 --data-root PATH and requires pip install -r requirements-figures.txt plus separately acquired authorized rasters and sample inputs. Final figure aliases are in results/final_figures; provenance/final_aggregate_map.csv records their hashes. See docs/FINAL_FIGURE_AND_RESULT_MAP.md for the final seven-figure numbering and docs/FINAL_REPRODUCTION_TESTS.md for the actual tested scope. The original entry point still regenerates the historical frozen-input figures.

## Current result tables

See docs/CURRENT_RESULTS_INDEX.md. Live tables under results/final_figures/ include completed Johannesburg R1. Historical unexecuted placeholders remain only in clearly identified snapshots and execution records. The source/metadata maps distinguish them. signed_error_pred_minus_actual is the single signed-error field in current risk tables.

Check current risk-table schemas and metrics with python scripts/validate_current_results.py --output generated/current_results_checks.json. This reads saved aggregates and does not refit calibration.
