"""Build the audited KIBA GCN+ESM2 notebook and retain its original."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "kiba-gcn-esm2.ipynb"
BACKUP = ROOT / "kiba-gcn-esm2.original.ipynb"
TEMPLATE = ROOT / "gcn-drug-encoder -divse.ipynb"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main() -> None:
    if not BACKUP.exists():
        shutil.copy2(NOTEBOOK, BACKUP)
    if not TEMPLATE.is_file():
        raise FileNotFoundError(f"Audited model template is missing: {TEMPLATE}")
    notebook = nbformat.read(TEMPLATE, as_version=4)

    notebook.cells[0] = nbformat.v4.new_markdown_cell(
        """# KIBA — portable GCN + ESM2 drug–target affinity pipeline

This audited notebook uses the existing project `.venv` and the exact dataset
at `heret/KIBA_data.csv`. It keeps all **117,657 observed KIBA pairs**, including
the single legitimate zero score. Long proteins are retained through deterministic
kinase-aware windows instead of deleting 1,124 pairs. Outputs are isolated under
`artifacts/kiba/` by exact dataset and training configuration.

The full-quality configuration is the default. Environment overrides are accepted
only when `KIBA_ALLOW_OVERRIDES=1`, preventing stale settings from another open
Jupyter server from silently changing this experiment.
"""
    )
    notebook.cells[1] = nbformat.v4.new_code_cell(
        """from pathlib import Path
import hashlib
import os
import platform
import sys

PROJECT_ROOT = Path.cwd().resolve()
ALLOW_ENV_OVERRIDES = os.environ.get("KIBA_ALLOW_OVERRIDES", "0") == "1"
default_data = PROJECT_ROOT / "heret" / "KIBA_data.csv"
DATA_PATH = Path(os.environ["KIBA_DATA"] if
                 ALLOW_ENV_OVERRIDES and "KIBA_DATA" in os.environ
                 else default_data).resolve()
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"KIBA dataset not found: {DATA_PATH}")

def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

DATASET_SHA256 = sha256_file(DATA_PATH)
EXPECTED_DATASET_SHA256 = "4b14ce9839dcfbd7120229e045896edc63d3c67bbc290c897c478d73a1c5c437"
if DATASET_SHA256.lower() != EXPECTED_DATASET_SHA256:
    raise RuntimeError(
        "KIBA_data.csv does not match the file validated for this notebook. "
        f"Expected {EXPECTED_DATASET_SHA256}, found {DATASET_SHA256}."
    )

ARTIFACT_BASE = Path(os.environ.get("DTI_ARTIFACT_DIR", PROJECT_ROOT / "artifacts")).resolve()
KIBA_RUN_ROOT = ARTIFACT_BASE / "kiba" / f"exact_{DATASET_SHA256[:12]}"
TORCH_HOME = Path(os.environ.get("TORCH_HOME", ARTIFACT_BASE / "torch"))
PROTEIN_CACHE_DIR = Path(os.environ.get(
    "PROTEIN_CACHE_DIR", ARTIFACT_BASE / "protein_embeddings_esm2_t30"))
for path in (KIBA_RUN_ROOT, TORCH_HOME, PROTEIN_CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("Project:", PROJECT_ROOT)
print("Data:", DATA_PATH)
print("Dataset SHA-256:", DATASET_SHA256, "(exact KIBA file verified)")
print("KIBA artifact root:", KIBA_RUN_ROOT)
"""
    )
    notebook.cells[2] = nbformat.v4.new_code_cell(
        """required_packages = {
    "torch": "torch", "torch-geometric": "torch_geometric", "fair-esm": "esm",
    "rdkit": "rdkit", "numpy": "numpy", "pandas": "pandas",
    "scipy": "scipy", "scikit-learn": "sklearn", "entmax": "entmax",
}
missing = []
for distribution, module in required_packages.items():
    try:
        __import__(module)
    except Exception as exc:
        missing.append(f"{distribution}: {exc}")
if missing:
    raise RuntimeError(
        "Environment is incomplete; install requirements.txt into .venv: " +
        "; ".join(missing))

import torch
print("All required libraries are already available; no installation was needed.")
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA runtime:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
"""
    )
    notebook.cells[3] = nbformat.v4.new_code_cell(
        """import pandas as pd

preview = pd.read_csv(DATA_PATH, nrows=5)
expected_columns = {"Drug_ID", "Drug", "Target_ID", "Target", "Y"}
if set(preview.columns) != expected_columns:
    raise ValueError(
        f"Expected exactly {sorted(expected_columns)}; found {preview.columns.tolist()}")
row_count = sum(len(chunk) for chunk in pd.read_csv(DATA_PATH, usecols=["Y"], chunksize=20000))
if row_count != 117657:
    raise ValueError(f"Expected 117,657 KIBA observations; found {row_count:,}")
print("Exact KIBA schema and row count validated:", row_count, preview.columns.tolist())
display(preview.head(2))
"""
    )
    notebook.cells[4] = nbformat.v4.new_markdown_cell(
        """## Full KIBA model training

The following cell cleans every observed pair, creates kinase-aware protein
windows, caches ESM2 embeddings, uses label-stratified 80/10/10 warm splits,
trains with crash-safe checkpoints and early stopping, selects models using
validation data only, evaluates the untouched test split, and defines the
explainability API used later.
"""
    )

    code = "".join(notebook.cells[5].source)
    code = code.replace("DAVIS_DATA", "KIBA_DATA")
    code = code.replace("DAVIS_ALLOW_OVERRIDES", "KIBA_ALLOW_OVERRIDES")
    code = code.replace("DAVIS_RUN_ROOT", "KIBA_RUN_ROOT")
    code = code.replace('PROJECT_ROOT / "heret" / "DAVIS.csv"',
                        'PROJECT_ROOT / "heret" / "KIBA_data.csv"')
    code = code.replace('ARTIFACT_BASE / "davis" / "manual"',
                        'ARTIFACT_BASE / "kiba" / "manual"')

    old_data_start = code.index("file_path = DATA_PATH")
    old_data_end = code.index("# ===============================================================\n# ESM2 + FP16 CACHE")
    new_data = '''file_path = DATA_PATH
if not file_path.is_file():
    raise FileNotFoundError(f"KIBA input not found: {file_path}")

required_columns = ["Drug_ID", "Drug", "Target_ID", "Target", "Y"]
df = pd.read_csv(file_path, usecols=required_columns)
if len(df) != 117657:
    raise ValueError(f"Expected all 117,657 observed KIBA pairs; found {len(df):,}")
if df[required_columns].isna().any().any():
    raise ValueError("KIBA input contains unexpected missing values")
df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
if not np.isfinite(df["Y"]).all():
    raise ValueError("KIBA labels contain non-finite values")
print("Raw full KIBA observations:", len(df), "pairs")

valid_aa = set("ACDEFGHIKLMNPQRSTVWY")

def clean_smiles(s):
    if not isinstance(s, str): return None
    mol = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(mol) if mol else None

def clean_protein(seq):
    if not isinstance(seq, str): return None
    cleaned = "".join(c for c in seq.upper() if c in valid_aa)
    return cleaned or None

def kinase_aware_window(seq, max_len):
    """Keep the kinase-domain context of long targets without dropping a pair."""
    if len(seq) <= max_len:
        return seq, 0
    h_motifs = ("HRD", "HCD", "HGD")
    d_motifs = ("DFG", "DYG", "DLG")
    k_motifs = ("VAIK", "VAVK")
    h_pos = [i for motif in h_motifs for i in range(len(seq)) if seq.startswith(motif, i)]
    d_pos = [i for motif in d_motifs for i in range(len(seq)) if seq.startswith(motif, i)]
    k_pos = [i for motif in k_motifs for i in range(len(seq)) if seq.startswith(motif, i)]
    coherent = [(h, d) for h in h_pos for d in d_pos if 10 <= d - h <= 140]
    if coherent:
        h, d = min(coherent, key=lambda pair: abs((pair[1] - pair[0]) - 25))
        center = (h + d) // 2
    else:
        kd = [(k, d) for k in k_pos for d in d_pos if 30 <= d - k <= 180]
        if kd:
            k, d = min(kd, key=lambda pair: abs((pair[1] - pair[0]) - 115))
            center = (k + d) // 2
        elif d_pos:
            center = d_pos[-1]
        elif h_pos:
            center = h_pos[-1]
        else:
            center = len(seq) // 2
    start = max(0, min(center - max_len // 2, len(seq) - max_len))
    return seq[start:start + max_len], start

# Clean each unique entity once: much faster than 117,657 repeated RDKit parses.
drug_map = {s: clean_smiles(s) for s in df["Drug"].unique()}
target_map = {s: clean_protein(s) for s in df["Target"].unique()}
df["Drug"] = df["Drug"].map(drug_map)
df["Target"] = df["Target"].map(target_map)
if df[["Drug", "Target"]].isna().any().any():
    raise ValueError("Canonicalization rejected a KIBA drug or target")
df["TargetFullLength"] = df["Target"].str.len()
window_map = {seq: kinase_aware_window(seq, MAX_TRAIN_LEN)
              for seq in df["Target"].unique()}
df["TargetWindowStart"] = df["Target"].map(
    {seq: item[1] for seq, item in window_map.items()}).astype(int)
df["Target"] = df["Target"].map(
    {seq: item[0] for seq, item in window_map.items()})

if df.duplicated(["Drug_ID", "Target_ID"]).any():
    raise ValueError("The validated KIBA entity-ID pairs unexpectedly became duplicated")
if (df["Drug_ID"].nunique() != 2068 or df["Target_ID"].nunique() != 229
        or df["Drug"].nunique() != 2068 or len(df) != 117657):
    raise ValueError("Cleaning changed the validated KIBA dimensions")
indistinguishable_inputs = int(df.duplicated(["Drug", "Target"]).sum())
if indistinguishable_inputs:
    print(f"Note: {indistinguishable_inputs} model-input collisions occur at the "
          f"requested {MAX_TRAIN_LEN}-residue limit; entity-ID pairs remain distinct")

max_rows = cfg("DTI_MAX_ROWS", 0, int)
if max_rows and max_rows < len(df):
    q = min(10, max(2, max_rows // 10))
    strata = pd.qcut(df["Y"].rank(method="first"), q=q,
                     labels=False, duplicates="drop")
    df, _ = train_test_split(df, train_size=max_rows,
                             random_state=SEED, stratify=strata)
    df = df.reset_index(drop=True)
    print(f"DTI_MAX_ROWS smoke subset: {len(df)}")

print(f"Clean pairs: {len(df)} | Drugs: {df['Drug'].nunique()} | "
      f"Target IDs: {df['Target_ID'].nunique()} | Protein windows: {df['Target'].nunique()}")
print(f"Kinase-aware windows applied to {(df['TargetWindowStart'] > 0).sum()} pair rows; "
      "all 117,657 original observations retained in full mode")
print(f"KIBA score mean={df.Y.mean():.4f} std={df.Y.std():.4f} "
      f"range=[{df.Y.min():.4f}, {df.Y.max():.4f}]")


'''
    code = code[:old_data_start] + new_data + code[old_data_end:]

    split_start = code.index("def affinity_strata(frame, bins=9):")
    split_end = code.index("class LengthBucketBatchSampler:")
    new_split = '''def affinity_strata(frame, bins=10):
    q = min(bins, max(2, len(frame) // 25))
    return pd.qcut(frame["Y"].rank(method="first"), q=q,
                   labels=False, duplicates="drop")

strata = affinity_strata(df)
train_df, temp_df = train_test_split(
    df, test_size=0.20, random_state=SEED, stratify=strata)
temp_strata = affinity_strata(temp_df)
valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")
for _name, _frame in (("train", train_df), ("valid", valid_df), ("test", test_df)):
    print(f"  {_name}: mean={_frame.Y.mean():.4f}, std={_frame.Y.std():.4f}, "
          f"range=[{_frame.Y.min():.3f}, {_frame.Y.max():.3f}]")
print("Warm-split overlap:", {
    "valid_drugs_seen": round(valid_df.Drug.isin(set(train_df.Drug)).mean(), 4),
    "valid_targets_seen": round(valid_df.Target.isin(set(train_df.Target)).mean(), 4),
    "test_drugs_seen": round(test_df.Drug.isin(set(train_df.Drug)).mean(), 4),
    "test_targets_seen": round(test_df.Target.isin(set(train_df.Target)).mean(), 4),
})

del df, temp_df
gc.collect(); torch.cuda.empty_cache()
BATCH = cfg("DTI_BATCH_SIZE", 8, int)

'''
    code = code[:split_start] + new_split + code[split_end:]

    code = code.replace('EPOCHS = cfg("DTI_EPOCHS", 80, int)',
                        'EPOCHS = cfg("DTI_EPOCHS", 60, int)')
    code = code.replace('WARMUP_EPOCHS = min(cfg("DTI_WARMUP_EPOCHS", 6, int), EPOCHS)',
                        'WARMUP_EPOCHS = min(cfg("DTI_WARMUP_EPOCHS", 4, int), EPOCHS)')
    code = code.replace('PATIENCE = cfg("DTI_PATIENCE", 14, int)',
                        'PATIENCE = cfg("DTI_PATIENCE", 10, int)')
    code = code.replace('MIN_EPOCHS = min(cfg("DTI_MIN_EPOCHS", 35, int), EPOCHS)',
                        'MIN_EPOCHS = min(cfg("DTI_MIN_EPOCHS", 25, int), EPOCHS)')
    code = code.replace('"split": "warm_stratified_80_10_10_censor_aware_v1"',
                        '"split": "warm_label_stratified_80_10_10_v1"')
    code = code.replace('SAVE_DIR = str(Path(KIBA_RUN_ROOT) / f"config_{RUN_SIGNATURE[:12]}")',
                        'SAVE_DIR = str(Path(KIBA_RUN_ROOT) / f"config_{RUN_SIGNATURE[:12]}")')
    code = code.replace("best_rmse_v18_2_gcn_davis.pt", "best_rmse_gcn_esm2_kiba.pt")
    code = code.replace("best_ci_v18_2_gcn_davis.pt", "best_ci_gcn_esm2_kiba.pt")
    code = code.replace("best_pearson_v18_2_gcn_davis.pt", "best_pearson_gcn_esm2_kiba.pt")
    code = code.replace("training_resume_v18_2_gcn_davis.pt", "training_resume_gcn_esm2_kiba.pt")
    code = code.replace("Incompatible DAVIS resume signature", "Incompatible KIBA resume signature")
    code = code.replace("Starting a clean DAVIS training state", "Starting a clean KIBA training state")
    code = code.replace("training_curves_v18_2_gcn_davis.png", "training_curves_gcn_esm2_kiba.png")
    code = code.replace("training_history_v18_2_gcn_davis.json", "training_history_gcn_esm2_kiba.json")
    code = code.replace('print("Raw full DAVIS matrix:"', 'print("Raw full KIBA observations:"')
    notebook.cells[5].source = code

    notebook.cells[6] = nbformat.v4.new_markdown_cell(
        """## Trained-gate diagnostic

This single held-out batch check reports tensor shapes and finite gate statistics.
It is read-only: it does not train the model or change the selected checkpoint.
"""
    )
    gate_diagnostic = nbformat.v4.new_code_cell(
        """net = getattr(model, "_orig_mod", model)
net.eval()
batch = next(iter(valid_loader))
graphs, proteins, labels, px, pm, sequences, smiles = batch
with torch.inference_mode():
    predictions, info = net(graphs, proteins, prepadded=(px, pm))
gates = info["gates"].float().cpu()
valid = (~pm).cpu()
valid_gates = gates[valid]
if not torch.isfinite(predictions).all() or not torch.isfinite(valid_gates).all():
    raise RuntimeError("Non-finite value found in trained-gate diagnostic")
print("Diagnostic batch:", len(graphs))
print("Predictions shape:", tuple(predictions.shape))
print("Protein padded shape:", tuple(px.shape), "valid lengths:", valid.sum(1).tolist())
print("Gate shape:", tuple(gates.shape))
print("Valid gate min/mean/max:",
      tuple(round(float(x), 6) for x in
            (valid_gates.min(), valid_gates.mean(), valid_gates.max())))
print("Mean active fraction (gate > 0.5):",
      round(float(((gates > 0.5) & valid).sum(1).float().div(valid.sum(1)).mean()), 6))
"""
    )

    explain_markdown = nbformat.v4.new_markdown_cell(
        """## Held-out explainability checks

The next cells automatically choose two distinct, compact, higher-score kinase
examples from the untouched test split. Positions are relative to the model
window; the original sequence offset is printed when a long target was windowed.
These descriptive analyses do not alter model selection.
"""
    )
    explanation_cells = []
    for original_index, label in ((7, "A"), (8, "B")):
        source = "".join(notebook.cells[original_index].source)
        source = source.replace(f"EXPLAINER SAMPLE {label} (DAVIS GCN)",
                                f"EXPLAINER SAMPLE {label} (KIBA GCN + ESM2)")
        source = source.replace("Predicted pKd", "Predicted KIBA score")
        source = source.replace('and row["Y"] > 5.5:',
                                'and row["Y"] >= frame["Y"].quantile(0.75):')
        explanation_cells.append(nbformat.v4.new_code_cell(source))

    notebook.cells = notebook.cells[:6] + [gate_diagnostic, explain_markdown] + explanation_cells
    notebook.cells.append(nbformat.v4.new_code_cell(
        'print("barq iam finished KIBA back to codex and i will do the rest")'))

    # Repair common mojibake inherited from the source notebook without changing code.
    replacements = {
        "â€”": "—", "â€“": "–", "â˜…": "★", "Î”": "Δ",
        "Ã—": "×", "â†”": "↔", "Î±": "α", "Î²": "β",
    }
    for index, cell in enumerate(notebook.cells):
        for bad, good in replacements.items():
            cell.source = cell.source.replace(bad, good)
        cell["id"] = f"kiba-cell-{index:03d}"
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    notebook.metadata.kernelspec = {
        "display_name": "KIBA GCN (.venv)", "language": "python", "name": "kiba-gcn"}
    notebook.metadata.language_info = {"name": "python", "version": "3.11.9"}
    notebook.nbformat_minor = 5
    nbformat.write(notebook, NOTEBOOK)
    print(f"Repaired {NOTEBOOK.name}; original retained as {BACKUP.name}")


if __name__ == "__main__":
    main()
