SYSTEM-EXECUTION REPRODUCIBILITY PACKAGE
========================================

This directory contains the exact code, processed interactions, fixed split membership,
stored checkpoints, logs, histories, configurations, predictions, metrics and plots for
the three main DTA experiments and the unified Davis ablation study.

Authoritative experiments
-------------------------
1. code1_bindingdb_kd: first-code.ipynb + first_code_experiments.py;
   final case 08_calibrated_checkpoint_ensemble.
2. code2_davis: gcn-drug-encoder -divse.ipynb; final adaptive-gate neural checkpoint
   and separately reported validation-selected Matrix x5 post-hoc ensemble.
3. code3_kiba: kiba-gcn-esm2.ipynb; validation-selected calibrated checkpoint ensemble.
4. code4_davis_ablation: davis-unified-ablation-final.ipynb; concatenation, bilinear,
   and bidirectional-cross-attention baselines.

The large immutable ESM2 residue cache and torch pretrained-model cache are kept once
under shared-resources. They are not duplicated into each code folder.

Reproduction
------------
- Run reproduction\regenerate_reported_results.py to regenerate metric tables,
  rankings, and stored-result percentage improvements without manually entered values.
- Run reproduction\verify_system_execution.py --write-checksums to verify predictions,
  dataset hashes, split counts, and generate SHA256SUMS.csv.
- Run reproduction\prepare_system_execution_runtime.py once to create a hard-linked
  compatibility view, allowing the exact unmodified notebooks to run from the package root.
- Full-precision KIBA predictions are exported by deterministic reevaluation of the
  exact stored checkpoints; the export manifest explicitly records this provenance.

The untouched test labels were never used for checkpoint, ensemble-weight, calibration,
or hyperparameter selection. See each run manifest and configuration directory.
