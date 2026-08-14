# BindingDB Kd — portable GCN + ESM2 pipeline

This repaired notebook uses the project-local `.venv`, `data/BindingDB_Kd.csv`,
and `artifacts/` directory. Package installation is deliberately kept outside
the notebook in `requirements.txt` so a clean kernel is deterministic.

Optional environment variables include `DTI_EPOCHS`, `DTI_PATIENCE`,
`DTI_BATCH_SIZE`, `DTI_MAX_ROWS` (smoke tests only), `DTI_MAX_PROTEIN_LEN`,
`DTI_LOGIT_SHIFT`, and `DTI_COMPILE=1`.
