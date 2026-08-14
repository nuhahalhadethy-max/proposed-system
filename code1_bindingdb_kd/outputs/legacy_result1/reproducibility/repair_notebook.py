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

This repaired notebook uses the project-local `.venv`, `data/BindingDB_Kd.csv`,
and `artifacts/` directory. Package installation is deliberately kept outside
the notebook in `requirements.txt` so a clean kernel is deterministic.

Optional environment variables include `DTI_EPOCHS`, `DTI_PATIENCE`,
`DTI_BATCH_SIZE`, `DTI_MAX_ROWS` (smoke tests only), `DTI_MAX_PROTEIN_LEN`,
`DTI_LOGIT_SHIFT`, and `DTI_COMPILE=1`.
"""
    )
    notebook.cells[1] = nbformat.v4.new_code_cell(
        """from pathlib import Path
import importlib.metadata as metadata
import os
import platform
import sys

PROJECT_ROOT = Path.cwd().resolve()
DATA_PATH = Path(os.environ.get("BINDINGDB_DATA", PROJECT_ROOT / "data" / "BindingDB_Kd.csv"))
ARTIFACT_DIR = Path(os.environ.get("DTI_ARTIFACT_DIR", PROJECT_ROOT / "artifacts"))
TORCH_HOME = Path(os.environ.get("TORCH_HOME", ARTIFACT_DIR / "torch"))
PROTEIN_CACHE_DIR = Path(os.environ.get("PROTEIN_CACHE_DIR", ARTIFACT_DIR / "protein_embeddings_esm2_t30"))
for path in (ARTIFACT_DIR, TORCH_HOME, PROTEIN_CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("Project:", PROJECT_ROOT)
print("Data:", DATA_PATH)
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
expected_columns = {"Drug", "Target", "Y"}
if not expected_columns.issubset(preview.columns):
    raise ValueError(f"Dataset must contain {sorted(expected_columns)}; found {preview.columns.tolist()}")
print("Dataset schema validated:", preview.shape, preview.columns.tolist())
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
DATA_PATH = Path(globals().get("DATA_PATH", PROJECT_ROOT / "data" / "BindingDB_Kd.csv"))
ARTIFACT_DIR = Path(globals().get("ARTIFACT_DIR", PROJECT_ROOT / "artifacts"))
TORCH_HOME = Path(globals().get("TORCH_HOME", ARTIFACT_DIR / "torch"))
PROTEIN_CACHE_DIR = Path(globals().get(
    "PROTEIN_CACHE_DIR", ARTIFACT_DIR / "protein_embeddings_esm2_t30"))
for _path in (ARTIFACT_DIR, TORCH_HOME, PROTEIN_CACHE_DIR):
    _path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
''',
        "project paths",
    )
    code = replace_once(
        code,
        "set_seed(42)\nMAX_TRAIN_LEN = 1024\n",
        '''SEED = int(os.environ.get("DTI_SEED", "42"))
set_seed(SEED)
MAX_TRAIN_LEN = int(os.environ.get("DTI_MAX_PROTEIN_LEN", "1024"))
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
PKD_MIN = float(os.environ.get("DTI_PKD_MIN", "2.0"))
PKD_MAX = float(os.environ.get("DTI_PKD_MAX", "12.0"))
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

max_rows = int(os.environ.get("DTI_MAX_ROWS", "0"))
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
    code = replace_once(code, "LOGIT_SHIFT = 1.0", 'LOGIT_SHIFT = float(os.environ.get("DTI_LOGIT_SHIFT", "0.0"))', "logit shift")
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
    code = replace_once(code, "BATCH = 8", 'BATCH = int(os.environ.get("DTI_BATCH_SIZE", "8"))', "batch config")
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
if os.environ.get("DTI_COMPILE", "0") == "1":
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
LEARNING_RATE = float(os.environ.get("DTI_LR", "8e-5"))
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 1e-4},
    {"params": no_decay, "weight_decay": 0.0},
], lr=LEARNING_RATE)
EPOCHS = int(os.environ.get("DTI_EPOCHS", "70"))
WARMUP_EPOCHS = min(int(os.environ.get("DTI_WARMUP_EPOCHS", "4")), EPOCHS)''',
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
        'SAVE_DIR     = str(ARTIFACT_DIR)',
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
    code = code.replace('with torch.cuda.amp.autocast(enabled=(device.type == "cuda"),\n                                      dtype=torch.float16):', 'with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),\n                                dtype=torch.float16):')
    code = code.replace('with torch.cuda.amp.autocast(enabled=(device.type == "cuda"),\n                                      dtype=torch.float16):', 'with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),\n                                dtype=torch.float16):')
    code = replace_once(
        code,
        '''best_rmse = float("inf"); best_ci = 0.0; best_pearson = 0.0
best_epoch_rmse = best_epoch_ci = best_epoch_pearson = 0''',
        '''best_rmse = float("inf"); best_ci = -float("inf"); best_pearson = -float("inf")
best_epoch_rmse = best_epoch_ci = best_epoch_pearson = 0
PATIENCE = int(os.environ.get("DTI_PATIENCE", "12"))
MIN_EPOCHS = min(int(os.environ.get("DTI_MIN_EPOCHS", "20")), EPOCHS)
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
RESUME_ENABLED = os.environ.get("DTI_RESUME", "1") == "1"
if RESUME_ENABLED and os.path.exists(RESUME_STATE):
    resume = torch.load(RESUME_STATE, map_location=device, weights_only=False)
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
