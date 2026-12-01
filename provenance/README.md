# Provenance record index

Current tables and their hashes are indexed by final_aggregate_map.csv.
submission_review_current_checks.json validates the current completed international results.
submission_review_extracted_tests.json records execution from a newly extracted candidate.

aggregate_reproduction_checks.json, final_reproduction_checks.json and
submission_review_aggregate_checks.json evaluate the unchanged results/frozen historical
snapshot. Their Johannesburg_R1 NOT_EXECUTED entry reports that historical input state,
not the current calculation. scripts/reproduce.py generates this historical-input check;
scripts/validate_current_results.py checks the current completed values separately.
historical_execution.md likewise records the earlier timeline.
Current Johannesburg predicted-class-distance results are in results/final_figures/.
All earlier numerical records remain preserved.

FILE_MANIFEST.csv covers every package file except itself. Original programs and their
original-to-packaged hashes are in source_map.csv; final_revision_source_map.csv covers
the current drawing wrappers and aggregate validator. No private sessions are included.
