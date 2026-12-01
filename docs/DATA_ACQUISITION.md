# Data prerequisites

Obtain products from their respective providers, under their terms:

- Annual embeddings: `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 2020/2022/2024, bands A00–A63 in year-major order.
- Dynamic World: `GOOGLE/DYNAMICWORLD/V1`; ESRI/Impact Observatory annual 10-m product: `ESRI_Global-LULC_10m_TS`.
- GHSL: `JRC/GHSL/P2023A/GHS_BUILT_S/2020`; T15 constrains Class 0 only. Class 1/2 retain the original full-ROI rules.
- Sentinel-2 context: `COPERNICUS/S2_SR_HARMONIZED`, Q4 2020/2024 RGB, identical fixed 6×6 km city windows, common reflectance stretch.
- Licensed boundaries and Natural Earth context must be acquired separately. Google Earth Pro historical imagery was inspected manually; no screenshot/imagery redistribution permission is inferred.

The executed label and annual extraction implementations are in `scripts/research/gee/`; the actual Fort Worth extraction implementation is also retained. Replace placeholder private assets with your own authorized resources. No tasks are submitted by the reproduction entry points. Original label thresholds, sampling projection/scale, drop-null semantics and sample seed must not be changed to achieve a sample target.

Point labels are fixed before annual feature extraction. Do not prefilter joint AEF validity and resample. Preserve IDs as strings, including leading zeros. AEF-192 excludes class/label, coordinates, IDs, block fields and provenance. Original Stage09A-2 and Fort Worth extraction differ in native projection and image ordering; the latter is not a pointwise historical-extraction reproduction.

Exact historical reruns additionally require the retained sample-level input hashes, row order, splits and comparison outputs. Publicly downloading the same product does not establish byte identity with the frozen local files. No automatic source-data download is provided.
