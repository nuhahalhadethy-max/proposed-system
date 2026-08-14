KIBA FULL-PRECISION PREDICTION PROVENANCE
=========================================

The original completed KIBA run saved checkpoints, training histories, logs, and the
unrounded validation/test metric report, but it did not save per-sample predictions.
These CSV/NPZ files were therefore produced by inference-only reevaluation of the exact
stored Best-RMSE, Best-CI, and Best-Pearson checkpoints plus the train-only entity prior.
No model training or test-based selection was performed during this export.

The authoritative originally recorded result remains:
outputs/artifacts_kiba/exact_4b14ce9839dc/config_15477670093d/
validation_selected_test_report.json

GPU reduction order produced differences below 0.00001 in aggregate metrics during
reevaluation. Exact reevaluated values, weights, and calibration are preserved in
prediction_export_manifest.json; no value was silently substituted or manually entered.
