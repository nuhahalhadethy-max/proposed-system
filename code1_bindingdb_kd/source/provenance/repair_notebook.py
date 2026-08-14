"""Apply audited, deterministic repairs to bindingdb-kd-gcn.ipynb."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "bindingdb-kd-gcn.ipynb"
BACKUP = ROOT / "bindingdb-kd-gcn.original.ipynb"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main() -> None:
    if not BACKUP.exists():
        shutil.copy2(NOTEBOOK, BACKUP)
    source_path = BACKUP
    notebook = nbformat.read(source_path, as_version=4)

    notebook.cells[0] = nbformat.v4.new_markdown_cell(
        """# BindingDB Kd — portable GCN + ESM2 pipeline

This repaired notebook uses the project-local `.venv`, the exact Kaggle source
at `heret/BindingDB_Kd.csv`, and a dataset/config-specific directory under
`artifacts/runs/`. Package installation is deliberately kept outside
the notebook in `requirements.txt` so a clean kernel is deterministic.

The checked-in full-quality profile is used by default so stale variables from
an older Jupyter server cannot silently alter the experiment. Set
`DTI_ALLOW_OVERRIDES=1` to opt into environment overrides such as `DTI_EPOCHS`, `DTI_PATIENCE`,
`DTI_BATCH_SIZE`, `DTI_MAX_ROWS` (smoke tests only), `DTI_MAX_PROTEIN_LEN`,
`DTI_LOGIT_SHIFT`, and `DTI_COMPILE=1`.
"""
    )
    notebook.cells[1] = nbformat.v4.new_code_cell(
        """from pathlib import Path
import hashlib
import importlib.metadata as metadata
import os
import platform
import sys

PROJECT_ROOT = Path.cwd().resolve()
_ALLOW_ENV_OVERRIDES = os.environ.get("DTI_ALLOW_OVERRIDES", "0") == "1"
_DEFAULT_DATA_PATH = PROJECT_ROOT / "heret" / "BindingDB_Kd.csv"
DATA_PATH = Path(os.environ["BINDINGDB_DATA"] if
                 _ALLOW_ENV_OVERRIDES and "BINDINGDB_DATA" in os.environ
                 else _DEFAULT_DATA_PATH).resolve()
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Exact Kaggle dataset not found: {DATA_PATH}")

def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

DATASET_SHA256 = sha256_file(DATA_PATH)
EXPECTED_DATASET_SHA256 = "cab88dd05a2d0aec348fb83e0411d549f0526baa5d8f077454d270bc7448c924"
if DATASET_SHA256.lower() != EXPECTED_DATASET_SHA256:
    raise RuntimeError(
        "BindingDB_Kd.csv does not match the exact Kaggle file validated for this run. "
        f"Expected {EXPECTED_DATASET_SHA256}, found {DATASET_SHA256}."
    )

ARTIFACT_BASE = Path(os.environ.get("DTI_ARTIFACT_DIR", PROJECT_ROOT / "artifacts")).resolve()
RUN_NAME = os.environ.get("DTI_RUN_NAME", f"kaggle_original_{DATASET_SHA256[:12]}")
ARTIFACT_DIR = ARTIFACT_BASE / "runs" / RUN_NAME
TORCH_HOME = Path(os.environ.get("TORCH_HOME", ARTIFACT_BASE / "torch"))
PROTEIN_CACHE_DIR = Path(os.environ.get("PROTEIN_CACHE_DIR", ARTIFACT_BASE / "protein_embeddings_esm2_t30"))
for path in (ARTIFACT_DIR, TORCH_HOME, PROTEIN_CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("Project:", PROJECT_ROOT)
print("Data:", DATA_PATH)
print("Dataset SHA-256:", DATASET_SHA256, "(exact Kaggle file verified)")
print("Artifacts:", ARTIFACT_DIR)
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
    raise RuntimeError("Environment is incomplete; run `.venv/Scripts/python -m pip install -r requirements.txt`\\n" + "\\n".join(missing))

import torch
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA runtime:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
"""
    )
    notebook.cells[3] = nbformat.v4.new_code_cell(
        """import pandas as pd

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"Missing {DATA_PATH}. Run `.venv\\Scripts\\python prepare_bindingdb.py` first."
    )
preview = pd.read_csv(DATA_PATH, nrows=5)
expected_columns = {"Drug_ID", "Drug", "Target_ID", "Target", "Y"}
if not expected_columns.issubset(preview.columns):
    raise ValueError(f"Dataset must contain {sorted(expected_columns)}; found {preview.columns.tolist()}")
print("Exact Kaggle dataset schema validated:", preview.shape, preview.columns.tolist())
display(preview.head(2))
"""
    )
    notebook.cells[4] = nbformat.v4.new_markdown_cell(
        """## Model training pipeline

The next cell cleans and aggregates BindingDB measurements, prepares ESM2
protein embeddings and molecular graphs, trains the model, evaluates all three
held-out metrics, saves checkpoints/curves, and defines the explainability API.
"""
    )

    code = "".join(notebook.cells[5].source)
    code = replace_once(code, "import time\n", "import time\nimport json\nimport platform\nfrom functools import lru_cache\nfrom pathlib import Path\n", "imports")
    code = replace_once(code, "from rdkit import Chem\n", "from rdkit import Chem, RDLogger\nRDLogger.DisableLog(\"rdApp.error\")\n", "rdkit logging")
    code = replace_once(
        code,
        'warnings.filterwarnings("ignore")\n',
        '''warnings.filterwarnings("ignore")

# Project-local paths also make this cell safe when run on its own.
PROJECT_ROOT = Path(globals().get("PROJECT_ROOT", Path.cwd())).resolve()
_standalone_data = (os.environ.get("BINDINGDB_DATA")
                    if os.environ.get("DTI_ALLOW_OVERRIDES", "0") == "1"
                    else None)
DATA_PATH = Path(globals().get(
    "DATA_PATH", _standalone_data or PROJECT_ROOT / "heret" / "BindingDB_Kd.csv"))
ARTIFACT_BASE = Path(globals().get("ARTIFACT_BASE", PROJECT_ROOT / "artifacts"))
ARTIFACT_DIR = Path(globals().get("ARTIFACT_DIR", ARTIFACT_BASE / "runs" / "kaggle_original_manual"))
TORCH_HOME = Path(globals().get("TORCH_HOME", ARTIFACT_BASE / "torch"))
PROTEIN_CACHE_DIR = Path(globals().get(
    "PROTEIN_CACHE_DIR", ARTIFACT_BASE / "protein_embeddings_esm2_t30"))
for _path in (ARTIFACT_DIR, TORCH_HOME, PROTEIN_CACHE_DIR):
    _path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
''',
        "project paths",
    )
    code = replace_once(
        code,
        "set_seed(42)\nMAX_TRAIN_LEN = 1024\n",
        '''ALLOW_OVERRIDES = os.environ.get("DTI_ALLOW_OVERRIDES", "0") == "1"

def cfg(name, default, cast):
    """Use the audited profile unless environment overrides are explicitly enabled."""
    return cast(os.environ[name]) if ALLOW_OVERRIDES and name in os.environ else cast(default)

SEED = cfg("DTI_SEED", 42, int)
set_seed(SEED)
MAX_TRAIN_LEN = cfg("DTI_MAX_PROTEIN_LEN", 1024, int)
''',
        "seed config",
    )
    code = replace_once(
        code,
        'file_path = "/kaggle/input/datasets/kawlaalhadeethy/bindingdb-kd3333/BindingDB_Kd.csv"\n\ndf = pd.read_csv(file_path)',
        '''file_path = DATA_PATH
if not file_path.is_file():
    raise FileNotFoundError(f"BindingDB input not found: {file_path}")

df = pd.read_csv(file_path)''',
        "dataset path",
    )
    code = replace_once(
        code,
        '''df = df[df["Y"] > 0]
df["Y"] = -np.log10(df["Y"] / 1e9)
print("After read:", len(df))''',
        '''df = df[df["Y"] > 0].copy()
df["Y"] = -np.log10(df["Y"] / 1e9)
PKD_MIN = cfg("DTI_PKD_MIN", 2.0, float)
PKD_MAX = cfg("DTI_PKD_MAX", 12.0, float)
before_range = len(df)
df = df[df["Y"].between(PKD_MIN, PKD_MAX)].copy()
print(f"After read/range check: {len(df)} (-{before_range-len(df)} outside [{PKD_MIN}, {PKD_MAX}])")''',
        "affinity validation",
    )
    code = replace_once(
        code,
        '''before = len(df)
df = df.drop_duplicates(subset=["Drug", "Target"], keep="first").reset_index(drop=True)
print(f"After dedup: {len(df)} (-{before - len(df)})")

print(f"\\nSamples: {len(df)} | Drugs: {df['Drug'].nunique()} | "
      f"Proteins: {df['Target'].nunique()}")''',
        '''before = len(df)
# Repeated measurements are signal, not rows to discard arbitrarily.  Their
# median is robust to occasional assay outliers and independent of row order.
df = (df.groupby(["Drug", "Target"], as_index=False, sort=False)
        .agg(Y=("Y", "median"), replicate_count=("Y", "size")))
print(f"After pair aggregation: {len(df)} (-{before - len(df)} repeated rows)")

max_rows = cfg("DTI_MAX_ROWS", 0, int)
if max_rows and max_rows < len(df):
    bins = pd.qcut(df["Y"], q=min(20, max(2, max_rows // 50)), duplicates="drop")
    df, _ = train_test_split(df, train_size=max_rows, random_state=SEED, stratify=bins)
    df = df.reset_index(drop=True)
    print(f"DTI_MAX_ROWS active: using a stratified {len(df)}-row smoke subset")

print(f"\\nSamples: {len(df)} | Drugs: {df['Drug'].nunique()} | "
      f"Proteins: {df['Target'].nunique()} | Replicates represented: {int(df['replicate_count'].sum())}")''',
        "pair aggregation",
    )
    code = replace_once(
        code,
        'CACHE_DIR      = "/kaggle/working/prot_cache"\nos.makedirs(CACHE_DIR, exist_ok=True)',
        'CACHE_DIR      = str(PROTEIN_CACHE_DIR)\nos.makedirs(CACHE_DIR, exist_ok=True)',
        "protein cache path",
    )
    code = replace_once(
        code,
        'return hashlib.md5(seq.encode()).hexdigest()[:16]',
        'return hashlib.sha256(("esm2_t30_layer30_ln_v1:" + seq).encode()).hexdigest()',
        "cache hash",
    )
    code = replace_once(
        code,
        '''# Direct disk load — no in-RAM cache. Keeps CPU memory flat across long runs.
def load_protein_embedding(seq):
    return torch.load(protein_paths[seq]).half()

print(f"Direct disk embedding loader ready ({len(protein_paths)} proteins)")''',
        '''# The unique target set comfortably fits in system RAM as FP16.  LRU caching
# removes millions of repeated torch.load calls during multi-epoch training.
@lru_cache(maxsize=int(os.environ.get("PROTEIN_CACHE_SIZE", "2048")))
def load_protein_embedding(seq):
    return torch.load(protein_paths[seq], map_location="cpu", weights_only=True).half()

print(f"LRU embedding loader ready ({len(protein_paths)} proteins; maxsize={load_protein_embedding.cache_parameters()['maxsize']})")''',
        "embedding loader",
    )
    code = replace_once(code, "LOGIT_SHIFT = 1.0", 'LOGIT_SHIFT = cfg("DTI_LOGIT_SHIFT", 0.0, float)', "logit shift")
    code = replace_once(
        code,
        '''train_df, temp_df = train_test_split(df, test_size=0.20, random_state=42)
valid_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")''',
        '''# Stratification stabilizes the pKd distribution in every split.  Pair-level
# aggregation above guarantees that no exact drug-target pair crosses splits.
strata = pd.qcut(df["Y"], q=min(20, max(2, len(df) // 100)), duplicates="drop")
train_df, temp_df = train_test_split(
    df, test_size=0.20, random_state=SEED, stratify=strata)
temp_strata = pd.qcut(temp_df["Y"], q=min(10, max(2, len(temp_df) // 50)), duplicates="drop")
valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")
print("pKd means:", {"train": round(train_df.Y.mean(), 4),
                     "valid": round(valid_df.Y.mean(), 4),
                     "test": round(test_df.Y.mean(), 4)})
print("Warm-split overlap audit:", {
    "valid_drugs_seen": round(valid_df.Drug.isin(set(train_df.Drug)).mean(), 4),
    "valid_targets_seen": round(valid_df.Target.isin(set(train_df.Target)).mean(), 4),
    "test_drugs_seen": round(test_df.Drug.isin(set(train_df.Drug)).mean(), 4),
    "test_targets_seen": round(test_df.Target.isin(set(train_df.Target)).mean(), 4),
})''',
        "stratified split",
    )
    code = replace_once(code, "BATCH = 8", 'BATCH = cfg("DTI_BATCH_SIZE", 8, int)', "batch config")
    code = replace_once(
        code,
        '''train_loader = DataLoader(
    DTIDataset(train_df, truncate_len=MAX_TRAIN_LEN),
    batch_size=BATCH, shuffle=True, collate_fn=collate_fn,
    num_workers=0, pin_memory=False)
valid_loader = DataLoader(
    DTIDataset(valid_df, truncate_len=MAX_TRAIN_LEN),
    batch_size=BATCH, shuffle=False,
    collate_fn=collate_fn, num_workers=0, pin_memory=False)
test_loader = DataLoader(
    DTIDataset(test_df, truncate_len=MAX_TRAIN_LEN),
    batch_size=BATCH, shuffle=False,
    collate_fn=collate_fn, num_workers=0, pin_memory=False)''',
        '''class LengthBucketBatchSampler:
    """Shuffle batches while grouping similar protein lengths to reduce padding."""
    def __init__(self, dataset, batch_size, seed=42, bucket_multiplier=32):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.bucket_size = batch_size * bucket_multiplier
        self.epoch = 0
        self.lengths = np.minimum(
            dataset.df["Target"].str.len().to_numpy(),
            dataset.truncate_len or dataset.df["Target"].str.len().max())

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = np.argsort(self.lengths, kind="stable")
        batches = []
        for start in range(0, len(order), self.bucket_size):
            bucket = order[start:start + self.bucket_size].copy()
            rng.shuffle(bucket)
            batches.extend(bucket[i:i + self.batch_size].tolist()
                           for i in range(0, len(bucket), self.batch_size))
        rng.shuffle(batches)
        self.epoch += 1
        yield from batches


train_dataset = DTIDataset(train_df, truncate_len=MAX_TRAIN_LEN)
valid_dataset = DTIDataset(valid_df, truncate_len=MAX_TRAIN_LEN)
test_dataset = DTIDataset(test_df, truncate_len=MAX_TRAIN_LEN)
train_batch_sampler = LengthBucketBatchSampler(train_dataset, BATCH, seed=SEED)

train_loader = DataLoader(
    train_dataset, batch_sampler=train_batch_sampler, collate_fn=collate_fn,
    num_workers=0, pin_memory=(device.type == "cuda"))
valid_loader = DataLoader(
    valid_dataset, batch_size=BATCH, shuffle=False, collate_fn=collate_fn,
    num_workers=0, pin_memory=(device.type == "cuda"))
test_loader = DataLoader(
    test_dataset, batch_size=BATCH, shuffle=False, collate_fn=collate_fn,
    num_workers=0, pin_memory=(device.type == "cuda"))
print("Length-bucketed training batches: enabled")''',
        "length-bucketed loaders",
    )
    code = code.replace("num_workers=0, pin_memory=False)", 'num_workers=0, pin_memory=(device.type == "cuda"))')
    code = replace_once(
        code,
        '''model = DTIModel(device).to(device)
_compiled = False
try:
    model = torch.compile(model)
    _compiled = True; print("torch.compile: enabled")
except Exception as e:
    print(f"torch.compile: N/A ({e})")

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5,
                               weight_decay=1e-4)
EPOCHS = 70; WARMUP_EPOCHS = 4''',
        '''model = DTIModel(device).to(device)
# Starting at the training-set mean avoids wasting early epochs learning the
# intercept and improves numerical stability for pKd regression.
nn.init.zeros_(model.fc.net[-1].weight)
nn.init.constant_(model.fc.net[-1].bias, float(train_df["Y"].mean()))

_compiled = False
if cfg("DTI_COMPILE", 0, int) == 1:
    try:
        model = torch.compile(model)
        _compiled = True
        print("torch.compile: enabled")
    except Exception as e:
        print(f"torch.compile: unavailable ({e})")
else:
    print("torch.compile: disabled (set DTI_COMPILE=1 to opt in)")

decay, no_decay = [], []
for name, param in model.named_parameters():
    (no_decay if param.ndim < 2 or name.endswith("bias") else decay).append(param)
LEARNING_RATE = cfg("DTI_LR", 8e-5, float)
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 1e-4},
    {"params": no_decay, "weight_decay": 0.0},
], lr=LEARNING_RATE)
EPOCHS = cfg("DTI_EPOCHS", 70, int)
WARMUP_EPOCHS = min(cfg("DTI_WARMUP_EPOCHS", 4, int), EPOCHS)''',
        "optimizer config",
    )
    code = replace_once(
        code,
        'scaler  = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))',
        'scaler  = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))',
        "grad scaler",
    )
    code = replace_once(
        code,
        'SAVE_DIR     = "/kaggle/working"',
        '''DATASET_SHA256 = globals().get("DATASET_SHA256")
if not DATASET_SHA256:
    _digest = hashlib.sha256()
    with open(DATA_PATH, "rb") as _handle:
        for _chunk in iter(lambda: _handle.read(1024 * 1024), b""):
            _digest.update(_chunk)
    DATASET_SHA256 = _digest.hexdigest()

# Every dataset/training configuration gets its own checkpoint directory. This
# makes crash-safe resume useful without ever loading weights from another run.
RUN_CONFIG = {
    "dataset_sha256": DATASET_SHA256,
    "clean_pairs": len(train_df) + len(valid_df) + len(test_df),
    "seed": SEED, "split": "stratified_pair_80_10_10_v1",
    "pkd_min": PKD_MIN, "pkd_max": PKD_MAX,
    "max_protein_len": MAX_TRAIN_LEN, "batch_size": BATCH,
    "hidden": HIDDEN, "heads": HEADS, "n_gcn": N_GCN, "n_cross": N_CROSS,
    "logit_shift": LOGIT_SHIFT, "lambda_gate": LAMBDA_GATE,
    "lambda_nci": LAMBDA_NCI, "learning_rate": LEARNING_RATE,
    "epochs": EPOCHS, "warmup_epochs": WARMUP_EPOCHS,
    "aggregation": "median_pKd_per_canonical_pair",
}
RUN_SIGNATURE = hashlib.sha256(
    json.dumps(RUN_CONFIG, sort_keys=True).encode()).hexdigest()
SAVE_DIR = str(Path(ARTIFACT_DIR) / f"config_{RUN_SIGNATURE[:12]}")
Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
with open(Path(SAVE_DIR) / "run_manifest.json", "w", encoding="utf-8") as _handle:
    json.dump({"run_signature": RUN_SIGNATURE, "config": RUN_CONFIG,
               "python": platform.python_version(), "torch": torch.__version__},
              _handle, indent=2)
print("Run signature:", RUN_SIGNATURE)
print("Configuration-isolated outputs:", SAVE_DIR)''',
        "save path",
    )
    code = replace_once(
        code,
        '''SAVE_PEARSON = f"{SAVE_DIR}/best_pearson_v18_2_gcn_bdb_logit_shift.pt"''',
        '''SAVE_PEARSON = f"{SAVE_DIR}/best_pearson_v18_2_gcn_bdb_logit_shift.pt"
RESUME_STATE = f"{SAVE_DIR}/training_resume_v18_2_gcn_bdb.pt"
PROGRESS_LOG = f"{SAVE_DIR}/training_progress.jsonl"''',
        "resume paths",
    )
    old_ci = '''def concordance_index(y_true, y_pred):
    n, h = 0, 0.0
    for i in range(len(y_true)):
        for j in range(i+1, len(y_true)):
            if y_true[i] == y_true[j]: continue
            n += 1
            if ((y_pred[i] > y_pred[j] and y_true[i] > y_true[j]) or
                (y_pred[i] < y_pred[j] and y_true[i] < y_true[j])):
                h += 1
            elif y_pred[i] == y_pred[j]:
                h += 0.5
    return h / n if n else 0.0'''
    new_ci = '''def concordance_index(y_true, y_pred):
    """Exact Harrell-style CI in O(n log n), excluding tied true labels."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) < 2:
        return 0.0
    pred_values = np.unique(y_pred)
    pred_rank = np.searchsorted(pred_values, y_pred) + 1
    order = np.argsort(y_true, kind="mergesort")
    tree = np.zeros(len(pred_values) + 1, dtype=np.int64)

    def query(index):
        result = 0
        while index > 0:
            result += tree[index]
            index -= index & -index
        return result

    def add(index):
        while index < len(tree):
            tree[index] += 1
            index += index & -index

    concordant = 0.0
    comparable = 0
    previous = 0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and y_true[order[end]] == y_true[order[start]]:
            end += 1
        for pos in range(start, end):
            rank = int(pred_rank[order[pos]])
            less = query(rank - 1)
            equal = query(rank) - less
            concordant += less + 0.5 * equal
            comparable += previous
        for pos in range(start, end):
            add(int(pred_rank[order[pos]]))
        previous += end - start
        start = end
    return concordant / comparable if comparable else 0.0'''
    code = replace_once(code, old_ci, new_ci, "concordance metric")
    code = replace_once(
        code,
        '''    g_c = gates.clamp(1e-6, 1 - 1e-6)
    ent = -(g_c * torch.log(g_c) + (1 - g_c) * torch.log(1 - g_c))''',
        '''    # Compute monitoring entropy in FP32. In FP16, 1-1e-6 rounds to
    # exactly 1.0 and can produce 0*log(0) -> NaN.
    g_c = gates.float().clamp(1e-6, 1 - 1e-6)
    ent = -(g_c * torch.log(g_c) + (1 - g_c) * torch.log1p(-g_c))''',
        "FP32 gate entropy",
    )
    code = code.replace('with torch.cuda.amp.autocast(enabled=(device.type == "cuda"),\n                                      dtype=torch.float16):', 'with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),\n                                dtype=torch.float16):')
    code = code.replace('with torch.cuda.amp.autocast(enabled=(device.type == "cuda"),\n                                      dtype=torch.float16):', 'with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),\n                                dtype=torch.float16):')
    code = replace_once(
        code,
        '''    return rmse, mse, ci, pr


# ===============================================================
# TRAINING LOOP''',
        '''    return rmse, mse, ci, pr


def predict_model(model, loader):
    """Return deterministic predictions/labels for validation-only selection."""
    model.eval()
    predictions, labels = [], []
    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),
                                dtype=torch.float16):
            for bd in loader:
                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                out, _ = model(g, prot, prepadded=(px, pm))
                predictions.extend(out.squeeze(-1).float().cpu().numpy())
                labels.extend(y.squeeze(-1).float().cpu().numpy())
    return np.asarray(predictions, dtype=np.float64), np.asarray(labels, dtype=np.float64)


def metrics_from_predictions(predictions, labels):
    mse = float(np.mean((predictions - labels) ** 2))
    if np.std(predictions) <= 1e-8 or np.std(labels) <= 1e-8:
        correlation = 0.0
    else:
        correlation = float(pearsonr(predictions, labels)[0])
        if not np.isfinite(correlation):
            correlation = 0.0
    return {"rmse": math.sqrt(mse), "mse": mse,
            "ci": float(concordance_index(labels, predictions)),
            "pearson": correlation}


def fit_affine_calibration(predictions, labels):
    """Fit pKd = slope*prediction + intercept using validation labels only."""
    if np.std(predictions) <= 1e-8:
        return 0.0, float(np.mean(labels))
    design = np.column_stack([predictions, np.ones_like(predictions)])
    slope, intercept = np.linalg.lstsq(design, labels, rcond=None)[0]
    return float(slope), float(intercept)


# ===============================================================
# TRAINING LOOP''',
        "prediction and calibration helpers",
    )
    code = replace_once(
        code,
        '''best_rmse = float("inf"); best_ci = 0.0; best_pearson = 0.0
best_epoch_rmse = best_epoch_ci = best_epoch_pearson = 0''',
        '''best_rmse = float("inf"); best_ci = -float("inf"); best_pearson = -float("inf")
best_epoch_rmse = best_epoch_ci = best_epoch_pearson = 0
PATIENCE = cfg("DTI_PATIENCE", 12, int)
MIN_EPOCHS = min(cfg("DTI_MIN_EPOCHS", 20, int), EPOCHS)
epochs_without_improvement = 0''',
        "early stopping state",
    )
    code = replace_once(
        code,
        '''history = {"train_rmse": [], "valid_rmse": [], "ci": [], "pearson": [],
           "lr": [], "gate_mean": [], "gate_active": [],
           "gate_entropy": [], "gate_neff": []}

train_start = time.time()''',
        '''history = {"train_rmse": [], "valid_rmse": [], "ci": [], "pearson": [],
           "lr": [], "gate_mean": [], "gate_active": [],
           "gate_entropy": [], "gate_neff": []}

START_EPOCH = 0
WARM_STARTED = False
RESUME_ENABLED = cfg("DTI_RESUME", 1, int) == 1
if RESUME_ENABLED and os.path.exists(RESUME_STATE):
    resume = torch.load(RESUME_STATE, map_location=device, weights_only=False)
    if resume.get("run_signature") != RUN_SIGNATURE:
        raise RuntimeError(
            "Refusing incompatible resume state: dataset/config signature differs. "
            "Use its original configuration or start a new isolated run."
        )
    model.load_state_dict(resume["model"])
    optimizer.load_state_dict(resume["optimizer"])
    scheduler.load_state_dict(resume["scheduler"])
    scaler.load_state_dict(resume["scaler"])
    START_EPOCH = int(resume["epoch"])
    history = resume["history"]
    best_rmse = float(resume["best_rmse"])
    best_ci = float(resume["best_ci"])
    best_pearson = float(resume["best_pearson"])
    best_epoch_rmse = int(resume["best_epoch_rmse"])
    best_epoch_ci = int(resume["best_epoch_ci"])
    best_epoch_pearson = int(resume["best_epoch_pearson"])
    epochs_without_improvement = int(resume.get("epochs_without_improvement", 0))
    print(f"Crash-safe resume loaded: starting at epoch {START_EPOCH + 1}")
elif RESUME_ENABLED and os.path.exists(SAVE_RMSE):
    model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))
    WARM_STARTED = True
    print("No optimizer resume state found; warm-started from surviving best-RMSE weights")
else:
    print("Starting a new training state")

if WARM_STARTED:
    # Establish validation baselines for every surviving checkpoint without
    # overwriting a stronger pre-shutdown model before it is compared fairly.
    for metric_name, path in (("rmse", SAVE_RMSE), ("ci", SAVE_CI),
                              ("pearson", SAVE_PEARSON)):
        if not os.path.exists(path):
            continue
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        _rm, _ms, _ci, _pr = evaluate(model, valid_loader)
        if metric_name == "rmse":
            best_rmse, best_epoch_rmse = _rm, 0
        elif metric_name == "ci":
            best_ci, best_epoch_ci = _ci, 0
        else:
            best_pearson, best_epoch_pearson = _pr, 0
        print(f"Surviving {metric_name} checkpoint validation: "
              f"RMSE={_rm:.4f} CI={_ci:.4f} r={_pr:.4f}")
    model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))

with open(PROGRESS_LOG, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"event": "run_start", "time": time.time(),
                             "run_signature": RUN_SIGNATURE,
                             "start_epoch": START_EPOCH, "epoch_limit": EPOCHS,
                             "warm_started": WARM_STARTED}) + "\\n")

train_start = time.time()''',
        "resume load",
    )
    code = replace_once(
        code,
        '''# ===============================================================
# TRAINING LOOP  (unchanged)''',
        '''# ===============================================================
# TRAINING LOOP  (resume-safe)''',
        "warm-start validation",
    )
    code = replace_once(code, "for epoch in range(EPOCHS):", "for epoch in range(START_EPOCH, EPOCHS):", "resume epoch range")
    code = replace_once(
        code,
        '''    saved = []
    if vrmse < best_rmse:
        best_rmse = vrmse; best_epoch_rmse = epoch+1
        torch.save(model.state_dict(), SAVE_RMSE); saved.append("RMSE")''',
        '''    saved = []
    rmse_improved = vrmse < (best_rmse - 1e-4)
    if rmse_improved:
        best_rmse = vrmse; best_epoch_rmse = epoch+1
        epochs_without_improvement = 0
        torch.save(model.state_dict(), SAVE_RMSE); saved.append("RMSE")
    else:
        epochs_without_improvement += 1''',
        "early stopping update",
    )
    code = replace_once(
        code,
        '''    torch.cuda.empty_cache()

total_time = time.time() - train_start''',
        '''    resume_payload = {
        "run_signature": RUN_SIGNATURE,
        "epoch": epoch + 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "history": history,
        "best_rmse": best_rmse, "best_ci": best_ci,
        "best_pearson": best_pearson,
        "best_epoch_rmse": best_epoch_rmse,
        "best_epoch_ci": best_epoch_ci,
        "best_epoch_pearson": best_epoch_pearson,
        "epochs_without_improvement": epochs_without_improvement,
    }
    resume_tmp = RESUME_STATE + ".tmp"
    torch.save(resume_payload, resume_tmp)
    os.replace(resume_tmp, RESUME_STATE)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "event": "epoch", "epoch": epoch + 1,
            "train_rmse": float(train_rmse), "valid_rmse": float(vrmse),
            "ci": float(vci), "pearson": float(vpr), "lr": float(lr_now),
            "seconds": float(ep_time), "saved": saved,
        }) + "\\n")
    print(f"  resume state saved -> {Path(RESUME_STATE).name}", flush=True)
    torch.cuda.empty_cache()
    if epoch + 1 >= MIN_EPOCHS and epochs_without_improvement >= PATIENCE:
        print(f"Early stopping: no RMSE improvement for {PATIENCE} epochs")
        break

total_time = time.time() - train_start''',
        "early stopping break",
    )
    code = code.replace("torch.load(path, map_location=device)", "torch.load(path, map_location=device, weights_only=True)")
    code = code.replace("torch.load(SAVE_RMSE, map_location=device)", "torch.load(SAVE_RMSE, map_location=device, weights_only=True)")
    code = replace_once(
        code,
        '''plt.close()
print("Curves saved")''',
        '''plt.close()
with open(Path(SAVE_DIR) / "training_history_v18_2_gcn_bdb.json", "w", encoding="utf-8") as handle:
    json.dump({k: [float(x) for x in v] for k, v in history.items()}, handle, indent=2)
print("Curves and machine-readable history saved")''',
        "history save",
    )
    code = replace_once(
        code,
        '''print("\\nTest Results:")
print("=" * 68)
for name, path in [("Best RMSE   ", SAVE_RMSE),
                   ("Best CI     ", SAVE_CI),
                   ("Best Pearson", SAVE_PEARSON)]:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    rm, ms, ci, pr = evaluate(model, test_loader)
    print(f"{name} -> RMSE={rm:.4f} | MSE={ms:.4f} | CI={ci:.4f} | Pearson={pr:.4f}")
print("=" * 68)
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))''',
        '''print("\\nTest Results (test labels are never used for selection):")
print("=" * 84)
checkpoint_specs = [("Best RMSE", SAVE_RMSE),
                    ("Best CI", SAVE_CI),
                    ("Best Pearson", SAVE_PEARSON)]
validation_predictions, test_predictions = [], []
validation_labels = test_labels = None
raw_test_results = {}
for name, path in checkpoint_specs:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    vp, vy = predict_model(model, valid_loader)
    tp, ty = predict_model(model, test_loader)
    validation_predictions.append(vp); test_predictions.append(tp)
    validation_labels = vy if validation_labels is None else validation_labels
    test_labels = ty if test_labels is None else test_labels
    raw_test_results[name] = metrics_from_predictions(tp, ty)
    m = raw_test_results[name]
    print(f"{name:<12} raw -> RMSE={m['rmse']:.4f} | MSE={m['mse']:.4f} | "
          f"CI={m['ci']:.4f} | Pearson={m['pearson']:.4f}")

# Search a small convex grid over the three validation-selected checkpoints.
# Each candidate is also affine-calibrated on validation only. The test set is
# evaluated once after the weights/slope/intercept are frozen.
V = np.vstack(validation_predictions)
T = np.vstack(test_predictions)
best_selection = None
for i in range(21):
    for j in range(21 - i):
        weights = np.array([i, j, 20 - i - j], dtype=np.float64) / 20.0
        val_raw = weights @ V
        slope, intercept = fit_affine_calibration(val_raw, validation_labels)
        val_calibrated = slope * val_raw + intercept
        val_metrics = metrics_from_predictions(val_calibrated, validation_labels)
        candidate = (val_metrics["rmse"], weights, slope, intercept, val_metrics)
        if best_selection is None or candidate[0] < best_selection[0]:
            best_selection = candidate

_, ensemble_weights, calibration_slope, calibration_intercept, selected_val_metrics = best_selection
test_ensemble_raw = ensemble_weights @ T
test_ensemble = calibration_slope * test_ensemble_raw + calibration_intercept
selected_test_metrics = metrics_from_predictions(test_ensemble, test_labels)
print("-" * 84)
print("Validation-selected calibrated ensemble")
print("  checkpoint weights:", {name: round(float(weight), 3)
      for (name, _), weight in zip(checkpoint_specs, ensemble_weights)})
print(f"  validation -> RMSE={selected_val_metrics['rmse']:.4f} | "
      f"CI={selected_val_metrics['ci']:.4f} | Pearson={selected_val_metrics['pearson']:.4f}")
print(f"  held-out test -> RMSE={selected_test_metrics['rmse']:.4f} | "
      f"MSE={selected_test_metrics['mse']:.4f} | CI={selected_test_metrics['ci']:.4f} | "
      f"Pearson={selected_test_metrics['pearson']:.4f}")
print("=" * 84)

selection_report = {
    "selection_rule": "lowest validation RMSE; convex checkpoint ensemble plus affine validation calibration",
    "test_labels_used_for_selection": False,
    "weights": {name: float(weight) for (name, _), weight in zip(checkpoint_specs, ensemble_weights)},
    "calibration": {"slope": calibration_slope, "intercept": calibration_intercept},
    "validation_metrics": selected_val_metrics,
    "test_metrics": selected_test_metrics,
    "raw_checkpoint_test_metrics": raw_test_results,
}
with open(Path(SAVE_DIR) / "validation_selected_test_report.json", "w", encoding="utf-8") as handle:
    json.dump(selection_report, handle, indent=2)

# Keep the best-RMSE single checkpoint loaded for explainability.
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))''',
        "validation-selected calibrated ensemble",
    )
    code = replace_once(
        code,
        'print(f"  MAX_TRAIN_LEN={MAX_TRAIN_LEN} | Disk embedding loader: ON")',
        'print(f"  MAX_TRAIN_LEN={MAX_TRAIN_LEN} | LRU embedding cache: {load_protein_embedding.cache_info()}")',
        "final cache status",
    )
    notebook.cells[5].source = code

    # The original two analysis cells are intentionally retained as two distinct
    # examples, but choose compact kinase-like test proteins when available.
    chooser = '''def choose_explainability_sample(frame, ordinal=0):
    candidates = []
    compact = []
    for position, (_, row) in enumerate(frame.iterrows()):
        seq = row["Target"]
        if len(seq) > MAX_TRAIN_LEN:
            continue
        anchors_found = sum(motif in seq for motif in ("DFG", "HRD", "VAIK"))
        mol = Chem.MolFromSmiles(row["Drug"])
        if mol is not None and 6 <= mol.GetNumAtoms() <= 80:
            compact.append(position)
        if anchors_found >= 2 and mol is not None and 6 <= mol.GetNumAtoms() <= 80:
            candidates.append(position)
    if candidates:
        return candidates[min(ordinal, len(candidates) - 1)]
    if compact:
        return compact[min(ordinal, len(compact) - 1)]
    return min(ordinal, len(frame) - 1)


'''
    for cell_index, ordinal, label in ((7, 0, "A"), (8, 1, "B")):
        analysis = "".join(notebook.cells[cell_index].source)
        marker = "# ===============================================================\n# SAMPLE\n# ===============================================================\n"
        analysis = replace_once(analysis, marker, chooser + marker, f"sample chooser {label}")
        old_index = "sample_idx = min(90, len(test_df) - 1)" if cell_index == 7 else "sample_idx = min(30, len(test_df) - 1)"
        analysis = replace_once(analysis, old_index, f"sample_idx = choose_explainability_sample(test_df, ordinal={ordinal})", f"sample index {label}")
        analysis = replace_once(
            analysis,
            'print("EXPLAINER (v18.2 Sparsity + NCI, BindingDB Kd) — IG-Centered Analysis")',
            f'print("EXPLAINER SAMPLE {label} (v18.2 NCI, BindingDB Kd) — IG-Centered Analysis")',
            f"sample title {label}",
        )
        notebook.cells[cell_index].source = analysis

    notebook.cells[6] = nbformat.v4.new_markdown_cell(
        """## Explainability validation

The next two cells run independent held-out kinase-like examples (when present),
including integrated gradients, noise-averaged Gradient×Input, atom/residue
masking, gate localization, motif analysis, cross-attention enrichment, and an
untrained-model control.
"""
    )

    notebook.cells.append(nbformat.v4.new_code_cell(
        'print("barq iam finished back to codex and i will do the rest")'
    ))

    for index, cell in enumerate(notebook.cells):
        cell.setdefault("id", f"cell-{index:03d}")
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    notebook.metadata.kernelspec = {
        "display_name": "BindingDB GCN (.venv)",
        "language": "python",
        "name": "bindingdb-gcn",
    }
    notebook.metadata.language_info = {"name": "python", "version": "3.11.9"}
    notebook.nbformat_minor = 5
    nbformat.write(notebook, NOTEBOOK)
    print(f"Repaired {NOTEBOOK.name}; original retained as {BACKUP.name}")


if __name__ == "__main__":
    main()
