# BindingDB Kd GCN — completed run analysis

## Execution integrity

- Notebook format: 4.5; kernel: `bindingdb-gcn` from the project `.venv`.
- All seven code cells executed in order with counts 1–7.
- Error outputs: **0**.
- Finish marker: **present**.
- Automatic runner status: **complete** in 1,905.85 seconds (31.76 minutes).
- Full executed notebook and a self-contained HTML rendering are in `notebooks/`.
- Exact cell sources, text streams, raw output JSON, and display HTML are in `cell_outputs/` and `ordered_all_cell_outputs.md`.

## New run data and split

- Final aggregated pairs: **55,916**.
- Unique drugs: **17,546**; unique proteins: **1,475**.
- Split: **44,732 / 5,592 / 5,592** train/validation/test.
- Mean pKd is balanced across splits: 6.0543 / 6.0587 / 6.0510.
- This is a warm split: 74.18% of test drugs and 99.20% of test proteins were seen in training. It is not evidence of cold-drug or cold-target performance.

## Predictive results

| selected_checkpoint | test_RMSE | test_MSE | test_CI | test_Pearson |
| ------------------- | --------- | -------- | ------- | ------------ |
| Best RMSE           | 0.6929    | 0.48     | 0.8821  | 0.8973       |
| Best CI             | 0.6941    | 0.4817   | 0.8822  | 0.898        |
| Best Pearson        | 0.6929    | 0.4801   | 0.8821  | 0.8973       |

The surviving pre-shutdown checkpoint remained best for validation RMSE (0.6815) and Pearson (0.8973). The first resumed epoch improved validation CI from 0.8789 to 0.8798, but its RMSE was worse. Seven resumed epochs were run; early stopping correctly halted further fine-tuning after no RMSE improvement.

## Comparison with the original stored notebook

| metric  | original_best_RMSE_checkpoint | new_best_RMSE_checkpoint | new_minus_original | direction        |
| ------- | ----------------------------- | ------------------------ | ------------------ | ---------------- |
| RMSE    | 0.6653                        | 0.6929                   | 0.0276             | lower is better  |
| MSE     | 0.4427                        | 0.48                     | 0.0373             | lower is better  |
| CI      | 0.8704                        | 0.8821                   | 0.0117             | higher is better |
| Pearson | 0.865                         | 0.8973                   | 0.0323             | higher is better |

This is **not a controlled model-only comparison**: the private original Kaggle file was inaccessible, so the new run uses a validated public BindingDB-for-DTA Kd archive. The new cleaned set has 22.85% more pairs and 65.73% more unique drugs. Consequently, the higher RMSE cannot be attributed solely to code changes.

On the available warm-split tests, the new run has stronger ranking/correlation (CI +0.0117; Pearson +0.0323) but worse absolute error (RMSE +0.0276; MSE +0.0373) versus the original best-RMSE checkpoint. This suggests representation quality/ranking improved while absolute calibration on the larger, more diverse data remains the main weakness.

## Runtime and engineering changes

The original stored run reported 34,691 seconds for 70 epochs (~495.6 s/epoch). Resumed fine-tuning averaged ~255.3 s/epoch, about **1.94× faster per epoch**, despite using more pairs. The strongest causes are the in-memory LRU protein cache, length-bucketed batches, and O(n log n) CI calculation. The crash-safe checkpoint, progress log, deterministic local environment, relative paths, early stopping, and one-click runner materially improve reliability.

## Explainability

| example    | sample_index | kinase | protein_length | causal_ratio | attribution_gate_correlation | active_gate_residues | active_gate_percent |
| ---------- | ------------ | ------ | -------------- | ------------ | ---------------------------- | -------------------- | ------------------- |
| Original A | 90           | True   | 1374           | 49.1         | 0.5954                       | 13                   | 0.95                |
| Original B | 30           | False  | 416            | 82.54        | 0.2633                       | 329                  | 79.09               |
| New A      | 2            | True   | 645            | 31.78        | 0.652                        | 69                   | 10.7                |
| New B      | 3            | True   | 648            | 7.24         | 0.5981                       | 91                   | 14.04               |

The new examples deliberately select two compact kinase-like held-out targets. Their attribution–gate correlations (0.6520 and 0.5981) are consistent and both causal masking ratios remain strong (31.78× and 7.24×). Gate activation is also much less pathological across examples (10.70% and 14.04%) than the original examples (0.95% and 79.09%), although sample differences prevent a causal claim.

The smaller causal ratios are not automatically worse: the original very large ratios can arise when the random-mask denominator is extremely small. These remain single-example diagnostics, not population-level explainability validation.

## Important remaining issue

`gate_entropy` is NaN in all seven history rows. This is a monitoring-only FP16 precision issue: `1 - 1e-6` rounds to 1.0 in float16, so the entropy expression can encounter `0 * log(0)`. It did **not** participate in the loss and did not affect training, checkpoints, predictions, RMSE, CI, Pearson, or attribution outputs. Future runs should cast gates to float32 before the entropy calculation.

## Overall judgment

The revised pipeline is substantially better engineered, reproducible, restart-safe, and about twice as fast per epoch. The predictive outcome is mixed rather than universally better: ranking and Pearson correlation improved, while absolute pKd calibration worsened on a much larger and more drug-diverse public dataset. Early stopping shows that more fine-tuning of the same architecture is unlikely to solve that calibration gap. The next high-value experiments are a calibration-aware objective/ensemble and a true cold-drug or cold-target split.
