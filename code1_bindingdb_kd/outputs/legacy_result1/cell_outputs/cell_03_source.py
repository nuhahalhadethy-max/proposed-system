import pandas as pd

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"Missing {DATA_PATH}. Run `.venv\Scripts\python prepare_bindingdb.py` first."
    )
preview = pd.read_csv(DATA_PATH, nrows=5)
expected_columns = {"Drug", "Target", "Y"}
if not expected_columns.issubset(preview.columns):
    raise ValueError(f"Dataset must contain {sorted(expected_columns)}; found {preview.columns.tolist()}")
print("Dataset schema validated:", preview.shape, preview.columns.tolist())
display(preview.head(2))
