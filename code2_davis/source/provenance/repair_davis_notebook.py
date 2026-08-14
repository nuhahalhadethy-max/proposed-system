"""Create a portable, audited DAVIS GCN notebook from the retained original."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "gcn-drug-encoder -divse.ipynb"
BACKUP = ROOT / "gcn-drug-encoder -divse.original.ipynb"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main() -> None:
    if not BACKUP.exists():
        shutil.copy2(NOTEBOOK, BACKUP)
    notebook = nbformat.read(BACKUP, as_version=4)

    notebook.cells[0] = nbformat.v4.new_markdown_cell(
        """# DAVIS — portable GCN + ESM2 drug–target affinity pipeline

This audited notebook uses the existing project `.venv` and the exact dataset
at `heret/DAVIS.csv`. It keeps all 25,772 drug–target pairs. Long proteins are
retained through deterministic kinase-aware windows instead of deleting their
pairs. Outputs are isolated by dataset and configuration under `artifacts/davis/`.

The full-quality configuration is used by default. Environment overrides are
accepted only when `DAVIS_ALLOW_OVERRIDES=1`, which prevents stale variables from
another open Jupyter server from silently changing this experiment.
"""
    )
    notebook.cells[1] = nbformat.v4.new_code_cell(
        """from pathlib import Path
import hashlib
import os
import platform
import sys

PROJECT_ROOT = Path.cwd().resolve()
ALLOW_ENV_OVERRIDES = os.environ.get("DAVIS_ALLOW_OVERRIDES", "0") == "1"
default_data = PROJECT_ROOT / "heret" / "DAVIS.csv"
DATA_PATH = Path(os.environ["DAVIS_DATA"] if
                 ALLOW_ENV_OVERRIDES and "DAVIS_DATA" in os.environ
                 else default_data).resolve()
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"DAVIS dataset not found: {DATA_PATH}")

def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

DATASET_SHA256 = sha256_file(DATA_PATH)
EXPECTED_DATASET_SHA256 = "8c385c60cad7de2f7b929be3eaf8631c14e67185a0f0725e3e2e656732a0ae39"
if DATASET_SHA256.lower() != EXPECTED_DATASET_SHA256:
    raise RuntimeError(
        "DAVIS.csv does not match the file validated for this notebook. "
        f"Expected {EXPECTED_DATASET_SHA256}, found {DATASET_SHA256}."
    )

ARTIFACT_BASE = Path(os.environ.get("DTI_ARTIFACT_DIR", PROJECT_ROOT / "artifacts")).resolve()
DAVIS_RUN_ROOT = ARTIFACT_BASE / "davis" / f"exact_{DATASET_SHA256[:12]}"
TORCH_HOME = Path(os.environ.get("TORCH_HOME", ARTIFACT_BASE / "torch"))
PROTEIN_CACHE_DIR = Path(os.environ.get(
    "PROTEIN_CACHE_DIR", ARTIFACT_BASE / "protein_embeddings_esm2_t30"))
for path in (DAVIS_RUN_ROOT, TORCH_HOME, PROTEIN_CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("Project:", PROJECT_ROOT)
print("Data:", DATA_PATH)
print("Dataset SHA-256:", DATASET_SHA256, "(exact DAVIS file verified)")
print("DAVIS artifact root:", DAVIS_RUN_ROOT)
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
print("All required libraries are already available.")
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
row_count = sum(len(chunk) for chunk in pd.read_csv(DATA_PATH, usecols=["Y"], chunksize=10000))
if row_count != 25772:
    raise ValueError(f"Expected 25,772 DAVIS pairs; found {row_count:,}")
print("Exact DAVIS schema and row count validated:", row_count, preview.columns.tolist())
display(preview.head(2))
"""
    )
    notebook.cells[4] = nbformat.v4.new_markdown_cell(
        """## Full DAVIS model training

The following cell cleans the complete 68 × 379 matrix, creates kinase-aware
protein windows, caches ESM2 embeddings, trains with crash-safe checkpoints,
selects models using validation data only, evaluates the untouched test split,
and defines the explainability API used by the final two cells.
"""
    )

    code = "".join(notebook.cells[5].source)
    code = replace_once(
        code, "import time\n", "import time\nimport json\nimport platform\nfrom functools import lru_cache\nfrom pathlib import Path\n", "imports")
    code = replace_once(
        code, "from rdkit import Chem\n", "from rdkit import Chem, RDLogger\nRDLogger.DisableLog(\"rdApp.error\")\n", "rdkit logging")
    code = replace_once(
        code,
        'warnings.filterwarnings("ignore")\n',
        '''warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(globals().get("PROJECT_ROOT", Path.cwd())).resolve()
_standalone_data = (os.environ.get("DAVIS_DATA")
                    if os.environ.get("DAVIS_ALLOW_OVERRIDES", "0") == "1"
                    else None)
DATA_PATH = Path(globals().get(
    "DATA_PATH", _standalone_data or PROJECT_ROOT / "heret" / "DAVIS.csv"))
ARTIFACT_BASE = Path(globals().get("ARTIFACT_BASE", PROJECT_ROOT / "artifacts"))
DAVIS_RUN_ROOT = Path(globals().get(
    "DAVIS_RUN_ROOT", ARTIFACT_BASE / "davis" / "manual"))
TORCH_HOME = Path(globals().get("TORCH_HOME", ARTIFACT_BASE / "torch"))
PROTEIN_CACHE_DIR = Path(globals().get(
    "PROTEIN_CACHE_DIR", ARTIFACT_BASE / "protein_embeddings_esm2_t30"))
for _path in (DAVIS_RUN_ROOT, TORCH_HOME, PROTEIN_CACHE_DIR):
    _path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
''',
        "portable paths",
    )
    code = replace_once(
        code,
        "set_seed(42)\nMAX_TRAIN_LEN = 1024\n",
        '''ALLOW_OVERRIDES = os.environ.get("DAVIS_ALLOW_OVERRIDES", "0") == "1"

def cfg(name, default, cast):
    return cast(os.environ[name]) if ALLOW_OVERRIDES and name in os.environ else cast(default)

SEED = cfg("DTI_SEED", 42, int)
set_seed(SEED)
MAX_TRAIN_LEN = cfg("DTI_MAX_PROTEIN_LEN", 1024, int)
''',
        "configuration profile",
    )

    old_data = '''file_path = "/kaggle/input/datasets/nuhaalhadeethy/davis-nn/DAVIS.csv"

df = pd.read_csv(file_path)
df = df[["Drug", "Target", "Y"]].dropna()
df = df[df["Y"] > 0]
df["Y"] = -np.log10(df["Y"] / 1e9)
print("After read:", len(df))

valid_aa = set("ACDEFGHIKLMNPQRSTVWY")


def clean_smiles(s):
    if not isinstance(s, str): return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def clean_protein(seq):
    if not isinstance(seq, str): return None
    seq = "".join(c for c in seq.upper() if c in valid_aa)
    return seq if seq else None


df["Drug"]   = df["Drug"].apply(clean_smiles)
df["Target"] = df["Target"].apply(clean_protein)
df = df.dropna(subset=["Drug", "Target"])
print("After cleaning:", len(df))

MIN_PROT_LEN = 30
MAX_PROT_LEN = 2000
before = len(df)
df = df[df["Target"].str.len().between(MIN_PROT_LEN, MAX_PROT_LEN)]
print(f"After length filter: {len(df)} (-{before - len(df)})")

before = len(df)
df = df.drop_duplicates(subset=["Drug", "Target"], keep="first").reset_index(drop=True)
print(f"After dedup: {len(df)} (-{before - len(df)})")

print(f"\\nSamples: {len(df)} | Drugs: {df['Drug'].nunique()} | "
      f"Proteins: {df['Target'].nunique()}")'''
    new_data = '''file_path = DATA_PATH
if not file_path.is_file():
    raise FileNotFoundError(f"DAVIS input not found: {file_path}")

required_columns = ["Drug_ID", "Drug", "Target_ID", "Target", "Y"]
df = pd.read_csv(file_path, usecols=required_columns)
if len(df) != 25772:
    raise ValueError(f"Expected full 68x379 DAVIS matrix (25,772 rows); found {len(df):,}")
df = df.dropna(subset=["Drug", "Target", "Y"]).copy()
df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
df = df[np.isfinite(df["Y"]) & (df["Y"] > 0)].copy()
df["Y_nM"] = df["Y"]
df["Y"] = -np.log10(df["Y_nM"] / 1e9)
print("Raw full DAVIS matrix:", len(df), "pairs")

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
    """Retain all pairs while focusing long targets around a kinase-like domain."""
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
            center = sum(min(kd, key=lambda pair: abs((pair[1] - pair[0]) - 115))) // 2
        elif d_pos:
            center = d_pos[-1]
        elif h_pos:
            center = h_pos[-1]
        else:
            center = len(seq) // 2
    start = max(0, min(center - max_len // 2, len(seq) - max_len))
    return seq[start:start + max_len], start

df["Drug"] = df["Drug"].map(clean_smiles)
df["Target"] = df["Target"].map(clean_protein)
df = df.dropna(subset=["Drug", "Target"]).copy()
df["TargetFullLength"] = df["Target"].str.len()
windows = df["Target"].map(lambda seq: kinase_aware_window(seq, MAX_TRAIN_LEN))
df["Target"] = windows.map(lambda item: item[0])
df["TargetWindowStart"] = windows.map(lambda item: item[1]).astype(int)

if df.duplicated(["Drug", "Target"]).any():
    raise ValueError("Canonicalization/windowing unexpectedly created duplicate DAVIS pairs")
if df["Drug"].nunique() != 68 or df["Target"].nunique() != 379 or len(df) != 25772:
    raise ValueError("Cleaning changed the complete DAVIS matrix dimensions")

max_rows = cfg("DTI_MAX_ROWS", 0, int)
if max_rows and max_rows < len(df):
    censored = np.isclose(df["Y"], 5.0)
    strata = np.where(censored, 0, pd.qcut(df.loc[~censored, "Y"],
        q=min(8, max(2, max_rows // 50)), labels=False, duplicates="drop").reindex(df.index).fillna(-1) + 1)
    df, _ = train_test_split(df, train_size=max_rows, random_state=SEED, stratify=strata)
    df = df.reset_index(drop=True)
    print(f"DTI_MAX_ROWS smoke subset: {len(df)}")

print(f"Clean pairs: {len(df)} | Drugs: {df['Drug'].nunique()} | Proteins: {df['Target'].nunique()}")
print(f"Kinase-aware windows applied to {(df['TargetWindowStart'] > 0).sum()} pair rows; "
      f"all original pairs retained in full mode")
print(f"pKd mean={df.Y.mean():.4f} std={df.Y.std():.4f} | "
      f"censored-at-10000nM={(np.isclose(df.Y, 5.0)).mean():.2%}")'''
    code = replace_once(code, old_data, new_data, "complete DAVIS data handling")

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
        "collision-resistant embedding key",
    )
    old_load = '''print("Loading embeddings (FP16)...")
embedding_cache = {}
total_mb = 0
for seq, path in tqdm(protein_paths.items()):
    emb = torch.load(path).half()
    embedding_cache[seq] = emb
    total_mb += emb.numel() * 2 / 1024**2
print(f"Loaded {len(embedding_cache)} -> {total_mb:.1f} MB")


def load_protein_embedding(seq):
    return embedding_cache[seq]'''
    new_load = '''@lru_cache(maxsize=cfg("PROTEIN_CACHE_SIZE", 512, int))
def load_protein_embedding(seq):
    return torch.load(protein_paths[seq], map_location="cpu", weights_only=True).half()

print(f"LRU FP16 embedding loader ready: {len(protein_paths)} proteins; "
      f"maxsize={load_protein_embedding.cache_parameters()['maxsize']}")'''
    code = replace_once(code, old_load, new_load, "safe embedding loader")
    code = replace_once(
        code,
        "LOGIT_SHIFT = 1.0",
        'LOGIT_SHIFT = cfg("DTI_LOGIT_SHIFT", 0.0, float)',
        "evidence-neutral gate shift",
    )
    code = replace_once(
        code,
        '''    g_c = gates.clamp(1e-6, 1 - 1e-6)
    ent = -(g_c * torch.log(g_c) + (1 - g_c) * torch.log(1 - g_c))''',
        '''    g_c = gates.float().clamp(1e-6, 1 - 1e-6)
    ent = -(g_c * torch.log(g_c) + (1 - g_c) * torch.log1p(-g_c))''',
        "FP32 gate entropy",
    )

    old_split = '''train_df, temp_df = train_test_split(df, test_size=0.20, random_state=42)
valid_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")

BATCH = 16

train_loader = DataLoader(
    DTIDataset(train_df, truncate_len=MAX_TRAIN_LEN),
    batch_size=BATCH, shuffle=True, collate_fn=collate_fn,
    num_workers=0, pin_memory=True)
valid_loader = DataLoader(
    DTIDataset(valid_df), batch_size=BATCH, shuffle=False,
    collate_fn=collate_fn, num_workers=0, pin_memory=True)
test_loader = DataLoader(
    DTIDataset(test_df), batch_size=BATCH, shuffle=False,
    collate_fn=collate_fn, num_workers=0, pin_memory=True)

model = DTIModel(device).to(device)
_compiled = False
try:
    model = torch.compile(model)
    _compiled = True; print("torch.compile: enabled")
except Exception as e:
    print(f"torch.compile: N/A ({e})")

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5,
                               weight_decay=1e-4)
EPOCHS = 70; WARMUP_EPOCHS = 8'''
    new_split = '''def affinity_strata(frame, bins=9):
    values = frame["Y"]
    result = pd.Series(0, index=frame.index, dtype=int)
    uncensored = ~np.isclose(values, 5.0)
    if uncensored.sum() >= bins:
        result.loc[uncensored] = (pd.qcut(values.loc[uncensored], q=bins,
            labels=False, duplicates="drop").astype(int) + 1)
    return result

strata = affinity_strata(df)
train_df, temp_df = train_test_split(
    df, test_size=0.20, random_state=SEED, stratify=strata)
temp_strata = affinity_strata(temp_df)
valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")
for _name, _frame in (("train", train_df), ("valid", valid_df), ("test", test_df)):
    print(f"  {_name}: mean={_frame.Y.mean():.4f}, "
          f"censored={(np.isclose(_frame.Y, 5.0)).mean():.2%}")
print("Warm-split overlap:", {
    "valid_drugs_seen": round(valid_df.Drug.isin(set(train_df.Drug)).mean(), 4),
    "valid_targets_seen": round(valid_df.Target.isin(set(train_df.Target)).mean(), 4),
    "test_drugs_seen": round(test_df.Drug.isin(set(train_df.Drug)).mean(), 4),
    "test_targets_seen": round(test_df.Target.isin(set(train_df.Target)).mean(), 4),
})

del df, temp_df
gc.collect(); torch.cuda.empty_cache()
BATCH = cfg("DTI_BATCH_SIZE", 16, int)

class LengthBucketBatchSampler:
    def __init__(self, dataset, batch_size, seed=42, bucket_multiplier=32):
        self.dataset = dataset; self.batch_size = batch_size; self.seed = seed
        self.bucket_size = batch_size * bucket_multiplier; self.epoch = 0
        self.lengths = dataset.df["Target"].str.len().to_numpy()
    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)
    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = np.argsort(self.lengths, kind="stable"); batches = []
        for start in range(0, len(order), self.bucket_size):
            bucket = order[start:start + self.bucket_size].copy(); rng.shuffle(bucket)
            batches.extend(bucket[i:i+self.batch_size].tolist()
                           for i in range(0, len(bucket), self.batch_size))
        rng.shuffle(batches); self.epoch += 1; yield from batches

train_dataset = DTIDataset(train_df, truncate_len=MAX_TRAIN_LEN)
valid_dataset = DTIDataset(valid_df, truncate_len=MAX_TRAIN_LEN)
test_dataset = DTIDataset(test_df, truncate_len=MAX_TRAIN_LEN)
train_loader = DataLoader(
    train_dataset,
    batch_sampler=LengthBucketBatchSampler(train_dataset, BATCH, seed=SEED),
    collate_fn=collate_fn, num_workers=0, pin_memory=(device.type == "cuda"))
valid_loader = DataLoader(valid_dataset, batch_size=BATCH, shuffle=False,
    collate_fn=collate_fn, num_workers=0, pin_memory=(device.type == "cuda"))
test_loader = DataLoader(test_dataset, batch_size=BATCH, shuffle=False,
    collate_fn=collate_fn, num_workers=0, pin_memory=(device.type == "cuda"))
print("Length-bucketed batches enabled; all splits use the same protein limit")

model = DTIModel(device).to(device)
nn.init.zeros_(model.fc.net[-1].weight)
nn.init.constant_(model.fc.net[-1].bias, float(train_df["Y"].mean()))
_compiled = False
if cfg("DTI_COMPILE", 0, int) == 1:
    try:
        model = torch.compile(model); _compiled = True
        print("torch.compile: enabled")
    except Exception as exc:
        print(f"torch.compile: unavailable ({exc})")
else:
    print("torch.compile: disabled")

decay, no_decay = [], []
for name, parameter in model.named_parameters():
    (no_decay if parameter.ndim < 2 or name.endswith("bias") else decay).append(parameter)
LEARNING_RATE = cfg("DTI_LR", 5e-5, float)
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 1e-4},
    {"params": no_decay, "weight_decay": 0.0}], lr=LEARNING_RATE)
EPOCHS = cfg("DTI_EPOCHS", 80, int)
WARMUP_EPOCHS = min(cfg("DTI_WARMUP_EPOCHS", 6, int), EPOCHS)'''
    code = replace_once(code, old_split, new_split, "stratified full-matrix training setup")
    code = replace_once(
        code,
        'scaler  = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))',
        'scaler  = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))',
        "modern GradScaler",
    )

    old_save = '''SAVE_DIR     = "/kaggle/working"
SAVE_RMSE    = f"{SAVE_DIR}/best_rmse_v18_2_gcn_logit_shift.pt"
SAVE_CI      = f"{SAVE_DIR}/best_ci_v18_2_gcn_logit_shift.pt"
SAVE_PEARSON = f"{SAVE_DIR}/best_pearson_v18_2_gcn_logit_shift.pt"'''
    new_save = '''DATASET_SHA256 = globals().get("DATASET_SHA256")
if not DATASET_SHA256:
    _digest = hashlib.sha256(Path(DATA_PATH).read_bytes())
    DATASET_SHA256 = _digest.hexdigest()
RUN_CONFIG = {
    "dataset_sha256": DATASET_SHA256, "pairs": len(train_df)+len(valid_df)+len(test_df),
    "seed": SEED, "split": "warm_stratified_80_10_10_censor_aware_v1",
    "max_protein_len": MAX_TRAIN_LEN, "protein_window": "kinase_aware_v1",
    "batch_size": BATCH, "hidden": HIDDEN, "heads": HEADS,
    "n_gcn": N_GCN, "n_cross": N_CROSS, "logit_shift": LOGIT_SHIFT,
    "lambda_gate": LAMBDA_GATE, "lambda_nci": LAMBDA_NCI,
    "learning_rate": LEARNING_RATE, "epochs": EPOCHS,
    "warmup_epochs": WARMUP_EPOCHS,
}
RUN_SIGNATURE = hashlib.sha256(json.dumps(RUN_CONFIG, sort_keys=True).encode()).hexdigest()
SAVE_DIR = str(Path(DAVIS_RUN_ROOT) / f"config_{RUN_SIGNATURE[:12]}")
Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
with open(Path(SAVE_DIR) / "run_manifest.json", "w", encoding="utf-8") as handle:
    json.dump({"run_signature": RUN_SIGNATURE, "config": RUN_CONFIG,
               "python": platform.python_version(), "torch": torch.__version__}, handle, indent=2)
print("Run signature:", RUN_SIGNATURE)
print("Configuration-isolated outputs:", SAVE_DIR)
SAVE_RMSE    = f"{SAVE_DIR}/best_rmse_v18_2_gcn_davis.pt"
SAVE_CI      = f"{SAVE_DIR}/best_ci_v18_2_gcn_davis.pt"
SAVE_PEARSON = f"{SAVE_DIR}/best_pearson_v18_2_gcn_davis.pt"
RESUME_STATE = f"{SAVE_DIR}/training_resume_v18_2_gcn_davis.pt"
PROGRESS_LOG = f"{SAVE_DIR}/training_progress.jsonl"'''
    code = replace_once(code, old_save, new_save, "isolated DAVIS output paths")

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
    """Exact concordance index in O(n log n), excluding tied labels."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    if len(y_true) < 2: return 0.0
    values = np.unique(y_pred); ranks = np.searchsorted(values, y_pred) + 1
    order = np.argsort(y_true, kind="mergesort")
    tree = np.zeros(len(values) + 1, dtype=np.int64)
    def query(index):
        result = 0
        while index > 0: result += tree[index]; index -= index & -index
        return result
    def add(index):
        while index < len(tree): tree[index] += 1; index += index & -index
    concordant = 0.0; comparable = 0; previous = 0; start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and y_true[order[end]] == y_true[order[start]]: end += 1
        for pos in range(start, end):
            rank = int(ranks[order[pos]]); less = query(rank - 1)
            concordant += less + 0.5 * (query(rank) - less); comparable += previous
        for pos in range(start, end): add(int(ranks[order[pos]]))
        previous += end - start; start = end
    return concordant / comparable if comparable else 0.0'''
    code = replace_once(code, old_ci, new_ci, "fast exact concordance")
    code = code.replace(
        'with torch.cuda.amp.autocast(enabled=(device.type == "cuda"),\n                                      dtype=torch.float16):',
        'with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),\n                                dtype=torch.float16):')

    code = replace_once(
        code,
        '''    return rmse, mse, ci, pr


# ===============================================================
# TRAINING LOOP''',
        '''    return rmse, mse, ci, pr

def predict_model(model, loader):
    model.eval(); predictions, labels = [], []
    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            for bd in loader:
                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                out, _ = model(g, prot, prepadded=(px, pm))
                predictions.extend(out.squeeze(-1).float().cpu().numpy())
                labels.extend(y.squeeze(-1).float().cpu().numpy())
    return np.asarray(predictions, dtype=np.float64), np.asarray(labels, dtype=np.float64)

def metrics_from_predictions(predictions, labels):
    mse = float(np.mean((predictions-labels)**2))
    correlation = 0.0 if (np.std(predictions) <= 1e-8 or np.std(labels) <= 1e-8) else float(pearsonr(predictions, labels)[0])
    if not np.isfinite(correlation): correlation = 0.0
    return {"rmse": math.sqrt(mse), "mse": mse,
            "ci": float(concordance_index(labels, predictions)), "pearson": correlation}

def fit_affine_calibration(predictions, labels):
    if np.std(predictions) <= 1e-8: return 0.0, float(np.mean(labels))
    design = np.column_stack([predictions, np.ones_like(predictions)])
    slope, intercept = np.linalg.lstsq(design, labels, rcond=None)[0]
    return float(slope), float(intercept)


# ===============================================================
# TRAINING LOOP''',
        "validation-only selection helpers",
    )
    code = replace_once(
        code,
        '''best_rmse = float("inf"); best_ci = 0.0; best_pearson = 0.0
best_epoch_rmse = best_epoch_ci = best_epoch_pearson = 0''',
        '''best_rmse = float("inf"); best_ci = -float("inf"); best_pearson = -float("inf")
best_epoch_rmse = best_epoch_ci = best_epoch_pearson = 0
PATIENCE = cfg("DTI_PATIENCE", 14, int)
MIN_EPOCHS = min(cfg("DTI_MIN_EPOCHS", 35, int), EPOCHS)
epochs_without_improvement = 0''',
        "early stopping configuration",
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
RESUME_ENABLED = cfg("DTI_RESUME", 1, int) == 1
if RESUME_ENABLED and os.path.exists(RESUME_STATE):
    resume = torch.load(RESUME_STATE, map_location=device, weights_only=False)
    if resume.get("run_signature") != RUN_SIGNATURE:
        raise RuntimeError("Incompatible DAVIS resume signature")
    model.load_state_dict(resume["model"]); optimizer.load_state_dict(resume["optimizer"])
    scheduler.load_state_dict(resume["scheduler"]); scaler.load_state_dict(resume["scaler"])
    START_EPOCH = int(resume["epoch"]); history = resume["history"]
    best_rmse = float(resume["best_rmse"]); best_ci = float(resume["best_ci"])
    best_pearson = float(resume["best_pearson"])
    best_epoch_rmse = int(resume["best_epoch_rmse"])
    best_epoch_ci = int(resume["best_epoch_ci"])
    best_epoch_pearson = int(resume["best_epoch_pearson"])
    epochs_without_improvement = int(resume.get("epochs_without_improvement", 0))
    print(f"Crash-safe resume loaded: epoch {START_EPOCH + 1}")
else:
    print("Starting a clean DAVIS training state")
with open(PROGRESS_LOG, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"event":"run_start", "time":time.time(),
        "run_signature":RUN_SIGNATURE, "start_epoch":START_EPOCH,
        "epoch_limit":EPOCHS}) + "\\n")
train_start = time.time()''',
        "crash-safe resume load",
    )
    code = replace_once(code, "for epoch in range(EPOCHS):", "for epoch in range(START_EPOCH, EPOCHS):", "resume range")
    code = replace_once(
        code,
        '''    if vrmse < best_rmse:
        best_rmse = vrmse; best_epoch_rmse = epoch+1
        torch.save(model.state_dict(), SAVE_RMSE); saved.append("RMSE")''',
        '''    rmse_improved = vrmse < best_rmse - 1e-4
    if rmse_improved:
        best_rmse = vrmse; best_epoch_rmse = epoch+1; epochs_without_improvement = 0
        torch.save(model.state_dict(), SAVE_RMSE); saved.append("RMSE")
    else:
        epochs_without_improvement += 1''',
        "early stopping update",
    )
    code = replace_once(
        code,
        '''    torch.cuda.empty_cache()

total_time = time.time() - train_start''',
        '''    resume_payload = {"run_signature": RUN_SIGNATURE, "epoch": epoch+1,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "history": history, "best_rmse": best_rmse, "best_ci": best_ci,
        "best_pearson": best_pearson, "best_epoch_rmse": best_epoch_rmse,
        "best_epoch_ci": best_epoch_ci, "best_epoch_pearson": best_epoch_pearson,
        "epochs_without_improvement": epochs_without_improvement}
    _tmp = RESUME_STATE + ".tmp"; torch.save(resume_payload, _tmp); os.replace(_tmp, RESUME_STATE)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event":"epoch", "epoch":epoch+1,
            "train_rmse":float(train_rmse), "valid_rmse":float(vrmse),
            "ci":float(vci), "pearson":float(vpr), "lr":float(lr_now),
            "seconds":float(ep_time), "saved":saved}) + "\\n")
    torch.cuda.empty_cache()
    if epoch + 1 >= MIN_EPOCHS and epochs_without_improvement >= PATIENCE:
        print(f"Early stopping: no RMSE improvement for {PATIENCE} epochs")
        break

total_time = time.time() - train_start''',
        "resume save and early stop",
    )
    code = code.replace("torch.load(path, map_location=device)", "torch.load(path, map_location=device, weights_only=True)")
    code = code.replace("torch.load(SAVE_RMSE, map_location=device)", "torch.load(SAVE_RMSE, map_location=device, weights_only=True)")

    old_test = '''print("\\nTest Results:")
print("=" * 68)
for name, path in [("Best RMSE   ", SAVE_RMSE),
                   ("Best CI     ", SAVE_CI),
                   ("Best Pearson", SAVE_PEARSON)]:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    rm, ms, ci, pr = evaluate(model, test_loader)
    print(f"{name} -> RMSE={rm:.4f} | MSE={ms:.4f} | CI={ci:.4f} | Pearson={pr:.4f}")
print("=" * 68)
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))'''
    new_test = '''print("\\nTest results (test labels never used for selection):")
print("=" * 84)
checkpoint_specs = [("Best RMSE", SAVE_RMSE), ("Best CI", SAVE_CI),
                    ("Best Pearson", SAVE_PEARSON)]
validation_predictions, test_predictions = [], []
validation_labels = test_labels = None; raw_test_results = {}
for name, path in checkpoint_specs:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    vp, vy = predict_model(model, valid_loader); tp, ty = predict_model(model, test_loader)
    validation_predictions.append(vp); test_predictions.append(tp)
    validation_labels = vy if validation_labels is None else validation_labels
    test_labels = ty if test_labels is None else test_labels
    raw_test_results[name] = metrics_from_predictions(tp, ty); m = raw_test_results[name]
    print(f"{name:<12} raw -> RMSE={m['rmse']:.4f} MSE={m['mse']:.4f} "
          f"CI={m['ci']:.4f} Pearson={m['pearson']:.4f}")
V = np.vstack(validation_predictions); T = np.vstack(test_predictions); selected = None
for i in range(21):
    for j in range(21-i):
        weights = np.array([i,j,20-i-j], dtype=float)/20
        raw = weights @ V; slope, intercept = fit_affine_calibration(raw, validation_labels)
        vm = metrics_from_predictions(slope*raw+intercept, validation_labels)
        candidate = (vm["rmse"], weights, slope, intercept, vm)
        if selected is None or candidate[0] < selected[0]: selected = candidate
_, weights, slope, intercept, selected_validation = selected
selected_test = metrics_from_predictions(slope*(weights@T)+intercept, test_labels)
print("-"*84)
print("Validation-selected calibrated checkpoint ensemble")
print("  weights:", {name:round(float(w),3) for (name,_),w in zip(checkpoint_specs,weights)})
print(f"  validation RMSE={selected_validation['rmse']:.4f} CI={selected_validation['ci']:.4f} "
      f"Pearson={selected_validation['pearson']:.4f}")
print(f"  held-out test RMSE={selected_test['rmse']:.4f} MSE={selected_test['mse']:.4f} "
      f"CI={selected_test['ci']:.4f} Pearson={selected_test['pearson']:.4f}")
print("="*84)
with open(Path(SAVE_DIR)/"validation_selected_test_report.json", "w", encoding="utf-8") as handle:
    json.dump({"test_labels_used_for_selection":False,
        "weights":{name:float(w) for (name,_),w in zip(checkpoint_specs,weights)},
        "calibration":{"slope":slope,"intercept":intercept},
        "validation_metrics":selected_validation,"test_metrics":selected_test,
        "raw_checkpoint_test_metrics":raw_test_results}, handle, indent=2)
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))'''
    code = replace_once(code, old_test, new_test, "validation-selected ensemble")
    code = replace_once(
        code,
        '''plt.close()
print("Curves saved")''',
        '''plt.close()
with open(Path(SAVE_DIR)/"training_history_v18_2_gcn_davis.json", "w", encoding="utf-8") as handle:
    json.dump({key:[float(value) for value in values] for key,values in history.items()}, handle, indent=2)
print("Curves and machine-readable history saved")''',
        "history output",
    )
    code = code.replace(
        'training_curves_v18_2_gcn_logit_shift.png',
        'training_curves_v18_2_gcn_davis.png')
    notebook.cells[5].source = code

    notebook.cells[6] = nbformat.v4.new_markdown_cell(
        """## Held-out explainability checks

The next cells automatically choose two distinct, compact, higher-affinity
kinase examples from the untouched test split. Positions are relative to the
model window; the original sequence offset is printed when a long target was
windowed. These analyses are descriptive and do not alter model selection.
"""
    )

    coherent_detector = '''def _longest(seq, variants):
    positions = []
    for motif in variants:
        start = 0
        while True:
            position = seq.find(motif, start)
            if position < 0: break
            positions.append(position); start = position + 1
    return positions

def detect_motifs(seq):
    patterns = {"LGQGAFG":"LGQGAFG", "VAIK":"VAIK", "HRD":"HRD", "DFG":"DFG"}
    motifs_found = []
    for name, motif in patterns.items():
        start = 0
        while True:
            position = seq.find(motif, start)
            if position < 0: break
            motifs_found.append({"name":name,"start":position,"end":position+len(motif)-1})
            start = position + 1
    hrds = _longest(seq, ["HRDLAARN", "HRD"])
    dfgs = _longest(seq, ["DFGLAKL", "DFGLAK", "DFG"])
    pairs = [(h,d) for h in hrds for d in dfgs if 10 <= d-h <= 80]
    if pairs:
        hrd, dfg = min(pairs, key=lambda pair: abs((pair[1]-pair[0])-25))
    else:
        hrd = hrds[-1] if hrds else -1; dfg = dfgs[-1] if dfgs else -1
    vaiks = _longest(seq, ["VAIKEL", "VAIK"])
    anchors = {"DFG":dfg, "HRD":hrd,
               "VAIK":vaiks[-1] if vaiks else -1, "LGQGAFG":seq.find("LGQGAFG")}
    return motifs_found, anchors
'''
    chooser = '''def choose_explainability_sample(frame, ordinal=0):
    candidates = []
    for position, (_, row) in enumerate(frame.reset_index(drop=True).iterrows()):
        seq = row["Target"]; mol = Chem.MolFromSmiles(row["Drug"])
        _, anchors = detect_motifs(seq)
        coherent = anchors["HRD"] >= 0 and anchors["DFG"] > anchors["HRD"]
        if coherent and mol is not None and 6 <= mol.GetNumAtoms() <= 80 and row["Y"] > 5.5:
            candidates.append(position)
    if not candidates:
        candidates = frame.reset_index(drop=True).sort_values("Y", ascending=False).index.tolist()
    return candidates[min(ordinal, len(candidates)-1)]

'''
    for cell_index, ordinal, label in ((7, 0, "A"), (8, 1, "B")):
        analysis = "".join(notebook.cells[cell_index].source)
        old_detector_start = analysis.index("def _longest")
        old_detector_end = analysis.index("def _motif_overlap")
        analysis = analysis[:old_detector_start] + coherent_detector + "\n" + analysis[old_detector_end:]
        marker = "# ===============================================================\n# SAMPLE\n# ===============================================================\n"
        analysis = replace_once(analysis, marker, chooser + marker, f"sample chooser {label}")
        old_index = "sample_idx = min(100, len(test_df) - 1)" if cell_index == 7 else "sample_idx = min(12, len(test_df) - 1)"
        analysis = replace_once(analysis, old_index,
            f"sample_idx = choose_explainability_sample(test_df, ordinal={ordinal})", f"sample {label}")
        analysis = replace_once(
            analysis,
            'print("EXPLAINER (v18.2 Sparsity + NCI, GCN encoder) — IG-Centered Analysis")',
            f'print("EXPLAINER SAMPLE {label} (DAVIS GCN) — IG-Centered Analysis")',
            f"title {label}")
        analysis = replace_once(
            analysis,
            'print(f"Protein length : {len(prot_test)}")',
            'print(f"Protein window length : {len(prot_test)}")\nprint(f"Original coordinate offset: {int(sample_row.get(\'TargetWindowStart\', 0))}")',
            f"offset {label}")
        analysis = replace_once(
            analysis,
            'corr = float(np.corrcoef(primary_attr[:Lc], gate_map[:Lc])[0, 1])',
            'corr = float(np.corrcoef(primary_attr[:Lc], gate_map[:Lc])[0, 1]) if Lc > 1 else 0.0\nif not np.isfinite(corr): corr = 0.0',
            f"safe correlation {label}")
        notebook.cells[cell_index].source = analysis

    notebook.cells.append(nbformat.v4.new_code_cell(
        'print("barq iam finished DAVIS back to codex and i will do the rest")'))
    for index, cell in enumerate(notebook.cells):
        cell.setdefault("id", f"davis-cell-{index:03d}")
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    notebook.metadata.kernelspec = {
        "display_name": "DAVIS GCN (.venv)", "language": "python", "name": "davis-gcn"}
    notebook.metadata.language_info = {"name": "python", "version": "3.11.9"}
    notebook.nbformat_minor = 5
    nbformat.write(notebook, NOTEBOOK)
    print(f"Repaired {NOTEBOOK.name}; original retained as {BACKUP.name}")


if __name__ == "__main__":
    main()
