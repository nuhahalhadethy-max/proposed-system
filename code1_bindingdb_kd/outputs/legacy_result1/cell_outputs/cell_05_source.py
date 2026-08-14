# ===============================================================
# DTI MODEL v18.2 — BindingDB Kd  |  GCN drug encoder
#                                  |  LAMBDA_GATE=0.0, LAMBDA_NCI=0.0005
#                                  |  + LOGIT_SHIFT diagnostic
#
# Components:
#   - drug encoder      : GCN over the molecular graph (GCNConv)
#   - protein encoder   : ESM2 + linear projection
#   - drug-conditioned residue gate  ← LOGIT_SHIFT added here
#   - local protein self-attention
#   - bidirectional cross-attention
#   - sparse-attn pooling, gated fusion, MLP head
#   - explainability suite (IG, smoothgrad, gate map, masking,
#     extract_cross_attention)
#
# Auxiliary objectives:
#   1. gate_sparsity_loss   — LAMBDA_GATE = 0.0  (معطّلة)
#   2. nci_guided_loss      — LAMBDA_NCI  = 0.0005 (شغالة)
#
# Final training objective:
#   total_loss = prediction_loss
#              + LAMBDA_GATE * gate_sparsity_loss(gates, mask)   # = 0
#              + LAMBDA_NCI  * nci_guided_loss(gates, smis, seqs, mask)
#
# Change vs original BindingDB code:
#   ONE addition only — LOGIT_SHIFT diagnostic:
#     • LOGIT_SHIFT constant added to CONSTANTS section
#     • DrugConditionedResidueGate accepts logit_shift param
#     • shift applied AFTER Conv1d smoothing, BEFORE sigmoid,
#       on valid (non-padded) positions only
#   Everything else is identical to the BindingDB baseline.
#
# Memory optimizations for BindingDB (large dataset):
#   1. file_path = BindingDB_Kd.csv
#   2. EPOCHS=70, WARMUP_EPOCHS=4
#   3. BATCH=8
#   4. MAX_TRAIN_LEN=1024
#   5. DIRECT disk embedding loading (no RAM cache, no leak)
#   6. truncate_len on ALL 3 splits
#   7. del df + gc.collect after split
#   8. explicit per-step cleanup
#   9. diagnostic memory prints every 200 steps
# ===============================================================

import os
import hashlib
import warnings
import random
import math
import gc
import time
import json
import platform
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_batch
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.error")
from tqdm import tqdm
from entmax import entmax15
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import esm

warnings.filterwarnings("ignore")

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


# ===============================================================
# DEVICE + SEED + PRECISION
# ===============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True
try:
    torch.set_float32_matmul_precision("high")
    print("Float32 matmul precision: high")
except AttributeError:
    pass


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


SEED = int(os.environ.get("DTI_SEED", "42"))
set_seed(SEED)
MAX_TRAIN_LEN = int(os.environ.get("DTI_MAX_PROTEIN_LEN", "1024"))


# ===============================================================
# READ + CLEAN CSV  (BindingDB Kd)
# ===============================================================
file_path = DATA_PATH
if not file_path.is_file():
    raise FileNotFoundError(f"BindingDB input not found: {file_path}")

df = pd.read_csv(file_path)
df = df[["Drug", "Target", "Y"]].dropna()
df = df[df["Y"] > 0].copy()
df["Y"] = -np.log10(df["Y"] / 1e9)
PKD_MIN = float(os.environ.get("DTI_PKD_MIN", "2.0"))
PKD_MAX = float(os.environ.get("DTI_PKD_MAX", "12.0"))
before_range = len(df)
df = df[df["Y"].between(PKD_MIN, PKD_MAX)].copy()
print(f"After read/range check: {len(df)} (-{before_range-len(df)} outside [{PKD_MIN}, {PKD_MAX}])")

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

print(f"\nSamples: {len(df)} | Drugs: {df['Drug'].nunique()} | "
      f"Proteins: {df['Target'].nunique()} | Replicates represented: {int(df['replicate_count'].sum())}")


# ===============================================================
# ESM2 + DISK CACHE  (direct disk load — no in-RAM cache)
# ===============================================================
ESM_DIM        = 640
ESM_REPR_LAYER = 30
CACHE_DIR      = str(PROTEIN_CACHE_DIR)
os.makedirs(CACHE_DIR, exist_ok=True)

esm_model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
esm_model = esm_model.to(device).eval()
for p in esm_model.parameters():
    p.requires_grad = False
batch_converter = alphabet.get_batch_converter()
print("ESM2 t30 loaded")


def _seq_hash(seq):
    return hashlib.sha256(("esm2_t30_layer30_ln_v1:" + seq).encode()).hexdigest()


def compute_protein_embedding(seq, size=512, stride=256):
    windows, indices = [], []
    for i in range(0, max(1, len(seq) - size + 1), stride):
        windows.append(seq[i:i + size])
        indices.append(i)
    if len(seq) > size and (len(seq) - size) % stride != 0:
        windows.append(seq[-size:])
        indices.append(len(seq) - size)
    if not windows:
        windows = [seq]; indices = [0]

    _, _, tokens = batch_converter([("p", w) for w in windows])
    tokens = tokens.to(device)
    with torch.no_grad():
        reps = esm_model(tokens, repr_layers=[ESM_REPR_LAYER])[
            "representations"][ESM_REPR_LAYER][:, 1:-1, :]

    L = len(seq); dim = reps.size(-1)
    emb = torch.zeros((L, dim), device=device)
    cnt = torch.zeros(L, device=device)
    for i, start in enumerate(indices):
        rl = min(reps[i].size(0), L - start)
        emb[start:start + rl] += reps[i][:rl]
        cnt[start:start + rl] += 1
    emb = emb / cnt.clamp(min=1e-6).unsqueeze(-1)
    emb = F.layer_norm(emb, [emb.size(-1)], eps=1e-5)
    return emb.cpu()


print("Pre-computing protein embeddings (saved to disk)...")
protein_paths = {}
for seq in tqdm(df["Target"].unique()):
    h = _seq_hash(seq)
    p = os.path.join(CACHE_DIR, f"{h}.pt")
    protein_paths[seq] = p
    if not os.path.exists(p):
        torch.save(compute_protein_embedding(seq), p)
print("Done. Files:", len(os.listdir(CACHE_DIR)))

# The unique target set comfortably fits in system RAM as FP16.  LRU caching
# removes millions of repeated torch.load calls during multi-epoch training.
@lru_cache(maxsize=int(os.environ.get("PROTEIN_CACHE_SIZE", "2048")))
def load_protein_embedding(seq):
    return torch.load(protein_paths[seq], map_location="cpu", weights_only=True).half()

print(f"LRU embedding loader ready ({len(protein_paths)} proteins; maxsize={load_protein_embedding.cache_parameters()['maxsize']})")

del esm_model
torch.cuda.empty_cache()
print("ESM2 freed")


# ===============================================================
# ATOM FEATURES + GRAPH  (GCNConv — no bond features needed)
# ===============================================================
def one_hot(x, allow):
    return [int(x == a) for a in allow]


def atom_features(atom):
    f = []
    f += one_hot(atom.GetAtomicNum(), [1,6,7,8,9,15,16,17,35,53])
    f += one_hot(atom.GetDegree(), [0,1,2,3,4,5])
    f += one_hot(atom.GetTotalNumHs(), [0,1,2,3,4])
    f += one_hot(atom.GetHybridization(), [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3])
    f += [atom.GetFormalCharge()]
    f += [int(atom.GetIsAromatic())]
    f += [int(atom.IsInRing())]
    return f


ATOM_DIM = 27


# GCNConv consumes only (x, edge_index); bond features not needed.
def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()],
                     dtype=torch.float)
    mx = x.abs().max(0, keepdim=True)[0]
    mx[mx == 0] = 1
    x = x / mx
    edges = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges += [[i, j], [j, i]]
    if not edges:
        return None
    return Data(
        x=x,
        edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous())


print("Building drug graph cache...")
drug_graph_cache = {}
for smi in tqdm(df["Drug"].unique()):
    g = smiles_to_graph(smi)
    if g is not None:
        drug_graph_cache[smi] = g
print(f"Cached {len(drug_graph_cache)} drugs")


# ===============================================================
# NCI ATOM TYPING + RESIDUE CHEMISTRY PRIORS
# (REQUIRED by nci_guided_loss — KEPT)
# ===============================================================
def classify_atom_type(atom):
    sym      = atom.GetSymbol()
    charge   = atom.GetFormalCharge()
    aromatic = atom.GetIsAromatic()
    n_h      = atom.GetTotalNumHs()

    if charge > 0:   return "positive"
    if charge < 0:   return "negative"
    if sym in ("N", "O") and n_h > 0:  return "donor"
    if sym in ("N", "O") and n_h == 0: return "acceptor"
    if aromatic:     return "aromatic"
    if sym in ("F", "Cl", "Br", "I"):  return "hydrophobic"
    if sym in ("C", "S"):              return "hydrophobic"
    return "neutral"


ATOM_TYPES = ["hydrophobic", "donor", "acceptor",
              "positive", "negative", "aromatic", "neutral"]

RESIDUE_COMPATIBILITY = {
    "hydrophobic":     set("WFYLIVMA"),
    "donor":           set("DENQHSTY"),
    "acceptor":        set("KRHWNQSTY"),
    "cation_partner":  set("DE"),
    "anion_partner":   set("KRH"),
    "aromatic":        set("WFYH"),
    "neutral":         set("ACDEFGHIKLMNPQRSTVWY"),
}

ATOM_TO_COMPAT_KEY = {
    "hydrophobic": "hydrophobic",
    "donor":       "donor",
    "acceptor":    "acceptor",
    "positive":    "cation_partner",
    "negative":    "anion_partner",
    "aromatic":    "aromatic",
    "neutral":     "neutral",
}


def build_residue_prior(seq, atom_type):
    compat_key = ATOM_TO_COMPAT_KEY.get(atom_type, "neutral")
    compatible = RESIDUE_COMPATIBILITY.get(compat_key, set())
    L = len(seq)
    prior = np.full(L, 0.35, dtype=np.float32)
    for i, aa in enumerate(seq):
        if aa in compatible:
            prior[i] = 0.85
    return prior


print("Caching atom interaction types...")
drug_atom_types = {}
for smi in drug_graph_cache:
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        drug_atom_types[smi] = [classify_atom_type(a)
                                for a in mol.GetAtoms()]
print(f"Atom types cached for {len(drug_atom_types)} drugs")


# ===============================================================
# DATASET + COLLATE
# ===============================================================
class DTIDataset(Dataset):
    def __init__(self, df, truncate_len=None):
        self.df = df[df["Drug"].isin(drug_graph_cache)].reset_index(drop=True)
        self.truncate_len = truncate_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        g    = drug_graph_cache[row["Drug"]]
        pemb = load_protein_embedding(row["Target"])
        if self.truncate_len is not None and pemb.size(0) > self.truncate_len:
            pemb = pemb[:self.truncate_len]
        y = torch.tensor([row["Y"]], dtype=torch.float)
        return g, pemb, y, row["Target"], row["Drug"]


def collate_fn(batch):
    graphs, prots, ys, seqs, smis = [], [], [], [], []
    for g, p, y, s, sm in batch:
        graphs.append(g); prots.append(p); ys.append(y)
        seqs.append(s);   smis.append(sm)
    px, pm = pad_protein(prots)
    return graphs, prots, torch.stack(ys), px, pm, seqs, smis


def pad_protein(xs):
    mx = max(x.size(0) for x in xs)
    pads, masks = [], []
    for x in xs:
        p = mx - x.size(0)
        pads.append(F.pad(x, (0, 0, 0, p)))
        masks.append([0]*x.size(0) + [1]*p)
    return torch.stack(pads), torch.tensor(masks, dtype=torch.bool)


# ===============================================================
# CONSTANTS
# ===============================================================
HIDDEN     = 384
HEADS      = 8
N_GCN      = 3
N_CROSS    = 2
BINDING_AA = set("HDEKRNQSTCYW")

USE_LOCAL_SELF_ATTN = True

# Auxiliary objectives:
LAMBDA_GATE          = 0.0      # ← معطّلة (صفر)
LAMBDA_NCI           = 0.0005   # ← شغالة

# Removed losses (pinned to zero):
LAMBDA_GATE_LOCALITY = 0.0
LAMBDA_MOTIF         = 0.0
LAMBDA_DIVERSITY     = 0.0
LAMBDA_ALIGN         = 0.0

LOCAL_SIGMA        = 26.0
LOCAL_SCALE_FACTOR = 2.0
GATE_SMOOTH_KERNEL = 5

# ----- LOGIT SHIFT (ported from GINE variant — diagnostic only) -----
# Adds a fixed offset to gate logits AFTER Conv1d smoothing, BEFORE
# sigmoid, applied only to valid (non-padded) residues.
#   Variant A:  LOGIT_SHIFT = +0.5
#   Variant B:  LOGIT_SHIFT = +1.0   ← active
#   Variant C:  LOGIT_SHIFT = +1.5
#   Control:    LOGIT_SHIFT = -0.5   (negative-shift falsification)
#   Baseline:   LOGIT_SHIFT =  0.0   (identical to original BindingDB)
LOGIT_SHIFT = float(os.environ.get("DTI_LOGIT_SHIFT", "0.0"))


# ===============================================================
# DRUG GCN STACK  (GCNConv — unchanged)
# ===============================================================
class DrugGCN(nn.Module):
    def __init__(self, in_dim=ATOM_DIM,
                 hidden=HIDDEN, n_layers=N_GCN, dropout=0.10):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.convs   = nn.ModuleList()
        self.norms   = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(GCNConv(hidden, hidden))
            self.norms.append(nn.LayerNorm(hidden))
        self.drop = nn.Dropout(dropout)

    def forward(self, data_list):
        dev = next(self.parameters()).device
        batch = Batch.from_data_list(data_list).to(dev)
        h = self.in_proj(batch.x)
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, batch.edge_index)
            h_new = F.gelu(h_new)
            h_new = self.drop(h_new)
            h     = norm(h_new + h)
        dense, mask = to_dense_batch(h, batch.batch)
        return dense, ~mask


# ===============================================================
# DRUG-CONDITIONED RESIDUE GATE
# ★ ONLY CHANGE vs BindingDB baseline: logit_shift param + shift block
# ===============================================================
class DrugConditionedResidueGate(nn.Module):
    def __init__(self, dim, dropout=0.10,
                 smooth_kernel=GATE_SMOOTH_KERNEL,
                 logit_shift=None):          # ← NEW param
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        self.smooth_kernel = smooth_kernel
        # logit_shift: fixed offset added to gate logits before sigmoid,
        # on VALID positions only. Falls back to module-level LOGIT_SHIFT
        # if not explicitly passed.
        self.logit_shift = float(logit_shift if logit_shift is not None
                                 else LOGIT_SHIFT)
        if smooth_kernel > 1:
            self.logit_smooth = nn.Conv1d(
                1, 1, kernel_size=smooth_kernel,
                padding=smooth_kernel // 2, bias=False)
            nn.init.constant_(self.logit_smooth.weight,
                              1.0 / smooth_kernel)
        else:
            self.logit_smooth = None

    def forward(self, prot_x, drug_summary, prot_mask):
        B, L, H = prot_x.shape
        D_exp = drug_summary.unsqueeze(1).expand(-1, L, -1)
        concat = torch.cat([prot_x, D_exp], dim=-1)
        logits = self.gate_mlp(concat).squeeze(-1)
        logits = logits.masked_fill(prot_mask, 0.0)

        if self.logit_smooth is not None:
            valid = (~prot_mask).float()
            logits_s = self.logit_smooth(
                (logits * valid).unsqueeze(1)).squeeze(1)
            count_s = self.logit_smooth(
                valid.unsqueeze(1)).squeeze(1).clamp(min=1e-6)
            logits = logits_s / count_s

        # ---- DIAGNOSTIC LOGIT SHIFT ----
        # Applied ONLY to valid (non-padded) positions so padding stays
        # at -inf after the next masked_fill. Placement: AFTER Conv1d
        # smoothing, BEFORE final padding mask + sigmoid.
        if self.logit_shift != 0.0:
            logits = logits + self.logit_shift * (~prot_mask).float()
        # ---- END SHIFT ----

        logits = logits.masked_fill(prot_mask, torch.finfo(logits.dtype).min)
        gates = torch.sigmoid(logits)
        gates = gates.masked_fill(prot_mask, 0.0)
        gated_prot = prot_x * gates.unsqueeze(-1)
        return gated_prot, gates


# ===============================================================
# BIDIR CROSS-ATTENTION  (unchanged)
# ===============================================================
class BidirCrossAttnLayer(nn.Module):
    def __init__(self, dim=HIDDEN, heads=HEADS, dropout=0.10):
        super().__init__()
        self.d2p = nn.MultiheadAttention(dim, heads,
                                          batch_first=True, dropout=dropout)
        self.p2d = nn.MultiheadAttention(dim, heads,
                                          batch_first=True, dropout=dropout)
        self.nd  = nn.LayerNorm(dim)
        self.np  = nn.LayerNorm(dim)
        self.ffn_d = nn.Sequential(
            nn.Linear(dim, dim*2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim*2, dim))
        self.ffn_p = nn.Sequential(
            nn.Linear(dim, dim*2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim*2, dim))
        self.nd2 = nn.LayerNorm(dim)
        self.np2 = nn.LayerNorm(dim)

    def forward(self, drug_x, prot_x, drug_mask, prot_mask,
                return_attn=False):
        if return_attn:
            do, ad = self.d2p(query=drug_x, key=prot_x, value=prot_x,
                              key_padding_mask=prot_mask,
                              need_weights=True, average_attn_weights=True)
        else:
            do = self.d2p(query=drug_x, key=prot_x, value=prot_x,
                          key_padding_mask=prot_mask, need_weights=False)[0]
            ad = None
        drug_x = self.nd(do + drug_x)
        drug_x = self.nd2(self.ffn_d(drug_x) + drug_x)

        if return_attn:
            po, ap = self.p2d(query=prot_x, key=drug_x, value=drug_x,
                              key_padding_mask=drug_mask,
                              need_weights=True, average_attn_weights=True)
        else:
            po = self.p2d(query=prot_x, key=drug_x, value=drug_x,
                          key_padding_mask=drug_mask, need_weights=False)[0]
            ap = None
        prot_x = self.np(po + prot_x)
        prot_x = self.np2(self.ffn_p(prot_x) + prot_x)
        return drug_x, prot_x, ad, ap


class BidirCrossAttnStack(nn.Module):
    def __init__(self, dim=HIDDEN, heads=HEADS,
                 n_layers=N_CROSS, dropout=0.10):
        super().__init__()
        self.prot_proj = nn.Linear(ESM_DIM, dim)
        self.layers    = nn.ModuleList([
            BidirCrossAttnLayer(dim, heads, dropout)
            for _ in range(n_layers)])

    def project_protein(self, prot_x):
        return self.prot_proj(prot_x)

    def forward_layers(self, drug_x, prot_x, drug_mask, prot_mask,
                       return_attn=False):
        attns_d, attns_p = [], []
        for layer in self.layers:
            drug_x, prot_x, ad, ap = layer(
                drug_x, prot_x, drug_mask, prot_mask, return_attn)
            if return_attn:
                attns_d.append(ad); attns_p.append(ap)
        return drug_x, prot_x, attns_d, attns_p


# ===============================================================
# LOCAL PROTEIN SELF-ATTENTION  (unchanged)
# ===============================================================
class LocalProteinSelfAttn(nn.Module):
    def __init__(self, dim, heads=8, window=32,
                 sigma=LOCAL_SIGMA,
                 bias_type="gaussian_soft",
                 scale_factor=LOCAL_SCALE_FACTOR,
                 dropout=0.10):
        super().__init__()
        self.bias_type = bias_type
        self.window = window
        self.sigma  = sigma
        self.scale_factor = scale_factor

        self.attn = nn.MultiheadAttention(dim, heads,
                                           batch_first=True, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn   = nn.Sequential(
            nn.Linear(dim, dim*2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim*2, dim))
        self.norm2 = nn.LayerNorm(dim)

    def _make_locality_bias(self, L, device, dtype):
        if self.bias_type == "none":
            return None
        pos = torch.arange(L, device=device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).abs()
        bias = -(dist ** 2) / (2 * self.sigma ** 2) * self.scale_factor
        return bias.to(dtype)

    def _forward_impl(self, x, mask):
        L = x.size(1)
        bias = self._make_locality_bias(L, x.device, x.dtype)
        out, _ = self.attn(x, x, x, attn_mask=bias,
                           key_padding_mask=mask, need_weights=False)
        x = self.norm1(x + out)
        x = self.norm2(x + self.ffn(x))
        return x

    def forward(self, x, mask):
        if self.training and x.requires_grad:
            return grad_checkpoint(self._forward_impl, x, mask,
                                   use_reentrant=False)
        return self._forward_impl(x, mask)


# ===============================================================
# POOLING + FUSION + MLP  (unchanged)
# ===============================================================
class SparseAttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, x, mask):
        s = self.score(x).squeeze(-1)
        s = s.masked_fill(mask, torch.finfo(s.dtype).min)
        w = entmax15(s, dim=-1)
        out = (x * w.unsqueeze(-1)).sum(1)
        return out, w


class GatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim*2, dim), nn.Sigmoid())
    def forward(self, a, b):
        g = self.gate(torch.cat([a, b], -1))
        return g*a + (1-g)*b, g


class MLP(nn.Module):
    def __init__(self, dim=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(128, 1))
    def forward(self, x):
        return self.net(x)


# ===============================================================
# DTI MODEL  (unchanged)
# ===============================================================
class DTIModel(nn.Module):
    def __init__(self, device, dim=HIDDEN, heads=HEADS,
                 use_local_self_attn=USE_LOCAL_SELF_ATTN):
        super().__init__()
        self.device = device
        self.use_local_self_attn = use_local_self_attn

        self.drug = DrugGCN(hidden=dim, n_layers=N_GCN)
        self.cross = BidirCrossAttnStack(dim, heads, N_CROSS)
        self.residue_gate = DrugConditionedResidueGate(dim, dropout=0.10)

        if self.use_local_self_attn:
            self.prot_local = LocalProteinSelfAttn(dim, heads=heads)
        else:
            self.prot_local = nn.Identity()

        self.drug_pool = SparseAttnPool(dim)
        self.prot_pool = SparseAttnPool(dim)
        self.fusion = GatedFusion(dim)
        self.fc     = MLP(dim)

    def _drug_summary(self, dx, dm):
        valid = (~dm).float().unsqueeze(-1)
        return (dx * valid).sum(1) / valid.sum(1).clamp(min=1.0)

    def forward(self, graphs, proteins, return_attn=False,
                prepadded=None):
        dx, dm = self.drug(graphs)
        dx = dx.to(self.device); dm = dm.to(self.device)
        drug_summary = self._drug_summary(dx, dm)

        if prepadded is not None:
            px, pm = prepadded
            px = px.to(self.device, dtype=torch.float32)
            pm = pm.to(self.device)
        else:
            px, pm = pad_protein(proteins)
            px = px.to(self.device, dtype=torch.float32)
            pm = pm.to(self.device)

        px = self.cross.project_protein(px)
        px_gated, gates = self.residue_gate(px, drug_summary, pm)

        if self.use_local_self_attn:
            px_gated = self.prot_local(px_gated, pm)

        if self.training:
            dx, px_out, ad, ap = self._cross_ckpt(dx, px_gated, dm, pm)
        else:
            dx, px_out, ad, ap = self.cross.forward_layers(
                dx, px_gated, dm, pm, return_attn)

        dv, dw = self.drug_pool(dx, dm)
        pv, pw = self.prot_pool(px_out, pm)
        fused, fgate = self.fusion(dv, pv)
        out = self.fc(fused)

        return out, {"gates": gates, "drug_pool_w": dw,
                     "prot_pool_w": pw, "attn_d2p": ad,
                     "attn_p2d": ap, "fusion_gate": fgate}

    def _cross_ckpt(self, dx, px, dm, pm):
        for layer in self.cross.layers:
            def run(d, p, lr=layer):
                d2, p2, _, _ = lr(d, p, dm, pm, False)
                return d2, p2
            dx, px = grad_checkpoint(run, dx, px, use_reentrant=False)
        return dx, px, [], []


# ===============================================================
# AUXILIARY LOSSES  (unchanged)
# ===============================================================
def gate_sparsity_loss(gates, prot_mask):
    """Encourages a small fraction of residues to be active."""
    valid = (~prot_mask).float()
    valid_count = valid.sum(dim=-1).clamp(min=1.0)
    gate_mean = (gates * valid).sum(dim=-1) / valid_count
    return gate_mean.mean()


def nci_guided_loss(gates, smiles_list, protein_seqs, prot_mask):
    """Soft cosine alignment between gate and chemistry-derived residue prior."""
    B, L = gates.shape
    total = torch.tensor(0.0, device=gates.device)
    n = 0
    for i, smi in enumerate(smiles_list):
        if smi not in drug_atom_types:
            continue
        seq = protein_seqs[i]
        atypes = drug_atom_types[smi]
        if not atypes or len(seq) == 0:
            continue
        type_counts = {t: 0 for t in ATOM_TYPES}
        for t in atypes:
            type_counts[t] += 1
        n_atoms = max(len(atypes), 1)
        Lp = min(L, len(seq))
        blended = np.zeros(Lp, dtype=np.float32)
        for t, c in type_counts.items():
            if c == 0:
                continue
            w = c / n_atoms
            blended += w * build_residue_prior(seq[:Lp], t)
        if blended.max() > 1e-6:
            blended /= blended.max()
        prior = torch.from_numpy(blended).to(gates.device)
        valid = (~prot_mask[i])[:Lp].float()
        prior = prior * valid
        g = gates[i, :Lp] * valid
        if g.sum() < 1e-6 or prior.sum() < 1e-6:
            continue
        g_n = g / g.norm().clamp(min=1e-8)
        p_n = prior / prior.norm().clamp(min=1e-8)
        cosine = (g_n * p_n).sum()
        total = total + (1.0 - cosine)
        n += 1
    return total / max(n, 1)


def compute_gate_stats(gates, prot_mask):
    """Monitoring only — NOT a loss."""
    valid = (~prot_mask).float()
    valid_count = valid.sum(dim=-1).clamp(min=1.0)
    g = gates * valid
    mean_gate = (g.sum(dim=-1) / valid_count).mean().item()
    active = ((gates > 0.5).float() * valid).sum(dim=-1).mean().item()
    g_c = gates.clamp(1e-6, 1 - 1e-6)
    ent = -(g_c * torch.log(g_c) + (1 - g_c) * torch.log(1 - g_c))
    ent_mean = ((ent * valid).sum(dim=-1) / valid_count).mean().item()
    g_sum = g.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    g_p = g / g_sum
    n_eff = (1.0 / (g_p ** 2).sum(dim=-1).clamp(min=1e-12)).mean().item()
    return {"mean_gate": mean_gate, "active": active,
            "entropy": ent_mean, "n_eff": n_eff}


# ===============================================================
# SPLIT + LOADERS + OPTIMIZER
# ===============================================================
# Stratification stabilizes the pKd distribution in every split.  Pair-level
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
})

# Free original df to reduce CPU memory pressure
del df, temp_df
gc.collect()
torch.cuda.empty_cache()

# BATCH=8 — avoids GPU OOM on T4 with BindingDB-length proteins
BATCH = int(os.environ.get("DTI_BATCH_SIZE", "8"))

# num_workers=0    — avoids CPU OOM with large dataset
# truncate_len on ALL splits — BindingDB has proteins up to ~2000
# pin_memory=False — with num_workers=0, pinned buffers accumulate
class LengthBucketBatchSampler:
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
print("Length-bucketed training batches: enabled")

model = DTIModel(device).to(device)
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
WARMUP_EPOCHS = min(int(os.environ.get("DTI_WARMUP_EPOCHS", "4")), EPOCHS)

def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS
    p = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
    return 0.5 * (1.0 + math.cos(math.pi * p))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
loss_fn = nn.MSELoss()
scaler  = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

SAVE_DIR     = str(ARTIFACT_DIR)
SAVE_RMSE    = f"{SAVE_DIR}/best_rmse_v18_2_gcn_bdb_logit_shift.pt"
SAVE_CI      = f"{SAVE_DIR}/best_ci_v18_2_gcn_bdb_logit_shift.pt"
SAVE_PEARSON = f"{SAVE_DIR}/best_pearson_v18_2_gcn_bdb_logit_shift.pt"
RESUME_STATE = f"{SAVE_DIR}/training_resume_v18_2_gcn_bdb.pt"
PROGRESS_LOG = f"{SAVE_DIR}/training_progress.jsonl"


# ===============================================================
# EVALUATE  (unchanged)
# ===============================================================
def concordance_index(y_true, y_pred):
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
    return concordant / comparable if comparable else 0.0


def evaluate(model, loader):
    model.eval()
    P, Y = [], []
    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),
                                dtype=torch.float16):
            for bd in loader:
                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                y = y.to(device).float()
                out, _ = model(g, prot, prepadded=(px, pm))
                if torch.isnan(out).any(): continue
                P.extend(out.squeeze(-1).float().cpu().numpy())
                Y.extend(y.squeeze(-1).cpu().numpy())
    P = np.array(P); Y = np.array(Y)
    mse = ((P-Y)**2).mean(); rmse = math.sqrt(mse)
    ci = concordance_index(Y, P)
    pr = pearsonr(P, Y)[0] if len(set(P)) > 1 else 0.0
    return rmse, mse, ci, pr


# ===============================================================
# TRAINING LOOP  (resume-safe)
# total_loss = prediction_loss
#            + LAMBDA_GATE * gate_sparsity_loss(gates, mask)   # = 0
#            + LAMBDA_NCI  * nci_guided_loss(gates, smis, seqs, mask)
# ===============================================================
best_rmse = float("inf"); best_ci = -float("inf"); best_pearson = -float("inf")
best_epoch_rmse = best_epoch_ci = best_epoch_pearson = 0
PATIENCE = int(os.environ.get("DTI_PATIENCE", "12"))
MIN_EPOCHS = min(int(os.environ.get("DTI_MIN_EPOCHS", "20")), EPOCHS)
epochs_without_improvement = 0
history = {"train_rmse": [], "valid_rmse": [], "ci": [], "pearson": [],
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
                             "warm_started": WARM_STARTED}) + "\n")

train_start = time.time()
print("\n" + "="*60)
print(f"v18.2 GCN + BindingDB Kd + LOGIT_SHIFT={LOGIT_SHIFT:+.1f} — loss = MSE + NCI")
print(f"  LAMBDA_GATE={LAMBDA_GATE} (off) | LAMBDA_NCI={LAMBDA_NCI} (on)")
print("="*60)
print(f"Steps per epoch: {len(train_loader)}", flush=True)
print()

for epoch in range(START_EPOCH, EPOCHS):
    ep_start = time.time()
    model.train()
    total_loss = total_main = 0.0
    total_gs = {"mean_gate": 0.0, "active": 0.0,
                "entropy": 0.0, "n_eff": 0.0}
    count = 0
    optimizer.zero_grad()

    for step, bd in enumerate(train_loader):
        g, prot, y, px_pre, pm_pre, seqs, smis = bd
        y = y.to(device).float().squeeze(-1)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),
                                dtype=torch.float16):
            out, info = model(g, prot, prepadded=(px_pre, pm_pre))
            out = out.squeeze(-1)
            main_loss = loss_fn(out, y)

            pm = pm_pre.to(device)
            gates = info["gates"]

            # ★ Final training objective:
            loss = (main_loss
                    + LAMBDA_GATE * gate_sparsity_loss(gates, pm)   # = 0
                    + LAMBDA_NCI  * nci_guided_loss(gates, smis, seqs, pm))

            with torch.no_grad():
                gs = compute_gate_stats(gates, pm)
                for k in total_gs:
                    total_gs[k] += gs[k]

        if torch.isnan(loss): continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        total_loss += loss.item()
        total_main += main_loss.item()
        count += 1

        # ★ explicit cleanup — free loaded embeddings immediately
        del out, info, loss, main_loss, gates, pm
        del g, prot, y, px_pre, pm_pre, seqs, smis, bd

        # ★ diagnostic memory print every 200 steps
        if step % 200 == 0:
            try:
                import psutil
                cpu_gb = psutil.Process().memory_info().rss / 1024**3
            except Exception:
                cpu_gb = -1.0
            if device.type == "cuda":
                gpu_gb = torch.cuda.memory_allocated() / 1024**3
                gpu_res = torch.cuda.memory_reserved() / 1024**3
            else:
                gpu_gb = gpu_res = 0.0
            print(f"  ep {epoch+1:>2} step {step:>4}/{len(train_loader)} | "
                  f"CPU={cpu_gb:.1f}GB GPU={gpu_gb:.1f}/{gpu_res:.1f}GB",
                  flush=True)

    if count == 0:
        print("All NaN — stop"); break

    train_rmse = math.sqrt(total_main / count)
    print(f"  → epoch {epoch+1} training done, starting validation...", flush=True)
    vrmse, vmse, vci, vpr = evaluate(model, valid_loader)
    scheduler.step()

    lr_now = optimizer.param_groups[0]["lr"]
    avg_gs = {k: v / count for k, v in total_gs.items()}
    ep_time = time.time() - ep_start

    history["train_rmse"].append(train_rmse)
    history["valid_rmse"].append(vrmse)
    history["ci"].append(vci)
    history["pearson"].append(vpr)
    history["lr"].append(lr_now)
    history["gate_mean"].append(avg_gs["mean_gate"])
    history["gate_active"].append(avg_gs["active"])
    history["gate_entropy"].append(avg_gs["entropy"])
    history["gate_neff"].append(avg_gs["n_eff"])

    saved = []
    rmse_improved = vrmse < (best_rmse - 1e-4)
    if rmse_improved:
        best_rmse = vrmse; best_epoch_rmse = epoch+1
        epochs_without_improvement = 0
        torch.save(model.state_dict(), SAVE_RMSE); saved.append("RMSE")
    else:
        epochs_without_improvement += 1
    if vci > best_ci:
        best_ci = vci; best_epoch_ci = epoch+1
        torch.save(model.state_dict(), SAVE_CI); saved.append("CI")
    if vpr > best_pearson:
        best_pearson = vpr; best_epoch_pearson = epoch+1
        torch.save(model.state_dict(), SAVE_PEARSON); saved.append("Pearson")
    sstr = "  * " + "+".join(saved) if saved else ""

    print(f"Ep {epoch+1:>3} | Train={train_rmse:.4f} | "
          f"Val={vrmse:.4f} CI={vci:.4f} r={vpr:.4f} "
          f"G={avg_gs['mean_gate']:.3f} A={avg_gs['active']:.0f} "
          f"Ne={avg_gs['n_eff']:.0f} | lr={lr_now:.1e} | "
          f"{ep_time:.0f}s{sstr}", flush=True)
    resume_payload = {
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
        }) + "\n")
    print(f"  resume state saved -> {Path(RESUME_STATE).name}", flush=True)
    torch.cuda.empty_cache()
    if epoch + 1 >= MIN_EPOCHS and epochs_without_improvement >= PATIENCE:
        print(f"Early stopping: no RMSE improvement for {PATIENCE} epochs")
        break

total_time = time.time() - train_start
print(f"\n{'='*60}")
print(f"Training: {total_time:.0f}s ({total_time/60:.1f} min)")
print(f"Best RMSE: {best_rmse:.4f} @ep{best_epoch_rmse} | "
      f"CI: {best_ci:.4f} @ep{best_epoch_ci} | "
      f"Pearson: {best_pearson:.4f} @ep{best_epoch_pearson}")
print(f"{'='*60}")


# ===============================================================
# TEST  (unchanged)
# ===============================================================
gc.collect(); torch.cuda.empty_cache()
print("\nTest Results:")
print("=" * 68)
for name, path in [("Best RMSE   ", SAVE_RMSE),
                   ("Best CI     ", SAVE_CI),
                   ("Best Pearson", SAVE_PEARSON)]:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    rm, ms, ci, pr = evaluate(model, test_loader)
    print(f"{name} -> RMSE={rm:.4f} | MSE={ms:.4f} | CI={ci:.4f} | Pearson={pr:.4f}")
print("=" * 68)
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))


# ===============================================================
# TRAINING CURVES  (unchanged)
# ===============================================================
fig, axes = plt.subplots(2, 4, figsize=(24, 9))
ep = range(1, len(history["train_rmse"]) + 1)
axes[0,0].plot(ep, history["train_rmse"], label="Train")
axes[0,0].plot(ep, history["valid_rmse"], label="Valid")
axes[0,0].set_title("RMSE"); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)
axes[0,1].plot(ep, history["ci"]); axes[0,1].set_title("CI"); axes[0,1].grid(alpha=0.3)
axes[0,2].plot(ep, history["pearson"]); axes[0,2].set_title("Pearson"); axes[0,2].grid(alpha=0.3)
axes[0,3].plot(ep, history["lr"]); axes[0,3].set_title("LR"); axes[0,3].set_yscale("log"); axes[0,3].grid(alpha=0.3)
axes[1,0].plot(ep, history["gate_mean"], color="purple"); axes[1,0].set_title("Gate Mean"); axes[1,0].grid(alpha=0.3)
axes[1,1].plot(ep, history["gate_active"], color="green"); axes[1,1].set_title("Active (g>0.5)"); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(ep, history["gate_entropy"], color="orange"); axes[1,2].set_title("Gate Entropy"); axes[1,2].grid(alpha=0.3)
axes[1,3].plot(ep, history["gate_neff"], color="red"); axes[1,3].set_title("Gate N_eff"); axes[1,3].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/training_curves_v18_2_gcn_bdb_logit_shift.png",
            dpi=150, bbox_inches="tight")
plt.close()
with open(Path(SAVE_DIR) / "training_history_v18_2_gcn_bdb.json", "w", encoding="utf-8") as handle:
    json.dump({k: [float(x) for x in v] for k, v in history.items()}, handle, indent=2)
print("Curves and machine-readable history saved")


# ===============================================================
# EXPLAINABILITY (IG + SG + gate map + masking — unchanged)
# ===============================================================
def integrated_gradients_protein(model, drug_smiles, protein_seq, steps=12):
    model.eval()
    g = drug_graph_cache[drug_smiles]
    pemb = load_protein_embedding(protein_seq).to(device, dtype=torch.float32)
    baseline = pemb.mean(dim=0, keepdim=True).expand_as(pemb)
    integrated = torch.zeros_like(pemb)
    for alpha in np.linspace(1/steps, 1.0, steps):
        x = (baseline + alpha * (pemb - baseline)).clone().detach()
        x.requires_grad_(True)
        out, _ = model([g], [x])
        grad = torch.autograd.grad(out.sum(), x, retain_graph=False)[0]
        integrated += grad.detach() / steps
    ig = (pemb - baseline) * integrated
    imp = ig.norm(dim=-1).detach().cpu().numpy()
    return imp / (imp.max() + 1e-8)


def smoothgrad_protein(model, drug_smiles, protein_seq, n_samples=8, noise=0.1):
    model.eval()
    g = drug_graph_cache[drug_smiles]
    pemb = load_protein_embedding(protein_seq).to(device, dtype=torch.float32)
    sigma = noise * pemb.std()
    avg = torch.zeros_like(pemb)
    for _ in range(n_samples):
        x = (pemb + torch.randn_like(pemb) * sigma).detach().requires_grad_(True)
        out, _ = model([g], [x])
        grad = torch.autograd.grad(out.sum(), x, retain_graph=False)[0]
        avg += (grad.detach() * x.detach()).abs() / n_samples
    imp = avg.sum(-1).cpu().numpy()
    return imp / (imp.max() + 1e-8)


def gate_localization_map(model, drug_smiles, protein_seq):
    model.eval()
    g = drug_graph_cache[drug_smiles]
    pemb = load_protein_embedding(protein_seq)
    with torch.inference_mode():
        _, info = model([g], [pemb])
    gates = info["gates"][0].cpu().numpy()
    L = min(len(gates), len(protein_seq))
    return gates[:L] / (gates[:L].max() + 1e-8)


def grad_input_atom(model, drug_smiles, protein_seq):
    model.eval()
    g = drug_graph_cache[drug_smiles].clone()
    pemb = load_protein_embedding(protein_seq)
    g.x = g.x.detach().requires_grad_(True)
    out, _ = model([g], [pemb])
    model.zero_grad(); out.backward()
    imp = (g.x.grad * g.x).sum(dim=-1).abs().detach().cpu().numpy()
    return imp / (imp.max() + 1e-8)


def atom_masking(model, drug_smiles, protein_seq):
    model.eval()
    g = drug_graph_cache[drug_smiles]
    pemb = load_protein_embedding(protein_seq)
    with torch.inference_mode():
        orig = model([g], [pemb])[0].item()
    n = g.x.size(0); deltas = np.zeros(n)
    for i in range(n):
        gm = g.clone(); gm.x = gm.x.clone(); gm.x[i] = 0.0
        with torch.inference_mode():
            deltas[i] = abs(orig - model([gm], [pemb])[0].item())
    return deltas / (deltas.max() + 1e-8), orig


def compute_protein_attribution(model, drug_smiles, protein_seq):
    p_ig = integrated_gradients_protein(model, drug_smiles, protein_seq)
    p_sg = smoothgrad_protein(model, drug_smiles, protein_seq)
    p_gate = gate_localization_map(model, drug_smiles, protein_seq)
    L = min(len(p_ig), len(p_sg))
    ig_stab = 0.75 * p_ig[:L] + 0.25 * p_sg[:L]
    ig_stab = ig_stab / (ig_stab.max() + 1e-8)
    return {"ig": p_ig, "smoothgrad": p_sg, "gate_map": p_gate,
            "ig_stabilized": ig_stab, "length": L}


def compute_drug_attribution(model, drug_smiles, protein_seq):
    a_grad = grad_input_atom(model, drug_smiles, protein_seq)
    a_mask, orig = atom_masking(model, drug_smiles, protein_seq)
    n = min(len(a_grad), len(a_mask))
    fused = (a_grad[:n] + 2.0 * a_mask[:n]) / 3.0
    fused = fused / (fused.max() + 1e-8)
    return {"grad": a_grad, "mask": a_mask, "fused": fused, "orig_pred": orig}


FUNCTIONAL_GROUPS = {
    "Hydroxyl": "[OX2H]", "Amine": "[NX3;H2,H1;!$(NC=O)]",
    "Carbonyl": "[CX3]=[OX1]", "Carboxylic": "[CX3](=O)[OX2H]",
    "Ester": "[CX3](=O)[OX2][#6]", "Amide": "[NX3][CX3](=[OX1])",
    "Ether": "[OD2]([#6])[#6]", "Aromatic ring": "a1aaaaa1",
    "Halogen": "[F,Cl,Br,I]", "Nitro": "[NX3](=O)=O",
    "Sulfonamide": "[#16X4](=[OX1])(=[OX1])[NX3]", "Pyridine": "n1ccccc1",
}


def extract_functional_groups(smiles, atom_imp):
    mol = Chem.MolFromSmiles(smiles)
    if not mol: return []
    results = []
    for name, sm in FUNCTIONAL_GROUPS.items():
        pat = Chem.MolFromSmarts(sm)
        if not pat: continue
        for match in mol.GetSubstructMatches(pat):
            atoms = list(match)
            scores = [atom_imp[a] for a in atoms if a < len(atom_imp)]
            if scores:
                results.append({"group": name, "atoms": atoms,
                                "score": float(np.mean(scores))})
    results.sort(key=lambda x: -x["score"])
    return results


def run_residue_masking(model, drug_smiles, protein_seq,
                        attr, top_k=15, random_baseline=True,
                        verbose=True):
    def _pr(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)
    model.eval()
    g = drug_graph_cache[drug_smiles]
    pemb = load_protein_embedding(protein_seq).to(dtype=torch.float32)
    with torch.inference_mode():
        orig = model([g], [pemb])[0].item()
    neutral = pemb.mean(dim=0, keepdim=True)
    if torch.is_tensor(attr): attr = attr.cpu().numpy()
    top_idx = np.argsort(attr)[::-1][:top_k].tolist()
    _pr(f"\n{'='*70}\nRESIDUE MASKING (Causal Validation)\n{'='*70}")
    _pr(f"Original: {orig:.4f}\n")
    top_d = []
    for ri in top_idx:
        if ri >= pemb.size(0): continue
        pm = pemb.clone(); pm[ri] = neutral
        with torch.inference_mode():
            top_d.append(abs(orig - model([g], [pm])[0].item()))
    avg_top = np.mean(top_d) if top_d else 0
    _pr(f"Top-{top_k} avg |Δ|: {avg_top:.4f}")
    ratio = None
    if random_baseline:
        np.random.seed(42)
        cands = list(set(range(pemb.size(0))) - set(top_idx))
        ridx = np.random.choice(cands, min(top_k, len(cands)), replace=False)
        rd = []
        for ri in ridx:
            pm = pemb.clone(); pm[ri] = neutral
            with torch.inference_mode():
                rd.append(abs(orig - model([g], [pm])[0].item()))
        avg_r = np.mean(rd) if rd else 1e-9
        ratio = avg_top / max(avg_r, 1e-8)
        _pr(f"Random avg |Δ|: {avg_r:.4f}")
        _pr(f"\nCausal Ratio: {ratio:.2f}x "
            f"{'STRONG' if ratio > 3 else 'MODERATE' if ratio > 1.5 else 'WEAK'}")
    _pr(f"{'='*70}")
    return {"avg_top_delta": avg_top, "causal_ratio": ratio,
            "orig_pred": orig}


def explain_v18(model, drug_smiles, protein_seq, top_k=20, verbose=True):
    def _pr(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)
    _pr(f"\n{'='*70}")
    _pr("EXPLAINER v18.2 (GCN + BindingDB Kd + Logit Shift)")
    _pr(f"{'='*70}")
    g = drug_graph_cache[drug_smiles]
    pemb = load_protein_embedding(protein_seq)
    with torch.inference_mode():
        pred = model([g], [pemb])[0].item()
    _pr(f"Predicted: {pred:.4f} | Protein: {len(protein_seq)} | "
        f"Atoms: {g.x.size(0)}")
    drug_attr = compute_drug_attribution(model, drug_smiles, protein_seq)
    _pr("\nComputing protein attribution (IG + SG)...")
    prot_attr = compute_protein_attribution(model, drug_smiles, protein_seq)
    fgs = extract_functional_groups(drug_smiles, drug_attr["fused"])
    mol = Chem.MolFromSmiles(drug_smiles)
    sym = [a.GetSymbol() for a in mol.GetAtoms()] if mol else []
    af = drug_attr["fused"]; ag = drug_attr["grad"]; am = drug_attr["mask"]
    _pr(f"\n{'='*70}\nA) TOP DRUG ATOMS\n{'='*70}")
    for r, i in enumerate(np.argsort(af)[::-1][:top_k], 1):
        if i >= len(sym): break
        _pr(f"  {r:>3}. Atom {i} ({sym[i]}) | "
            f"fused={af[i]:.4f} grad={ag[i]:.3f} mask={am[i]:.3f}")
    pp = prot_attr["ig_stabilized"]
    pig, psg = prot_attr["ig"], prot_attr["smoothgrad"]
    _pr(f"\n{'='*70}\nB) TOP PROTEIN RESIDUES (0.75×IG + 0.25×SG)\n{'='*70}")
    for r, i in enumerate(np.argsort(pp)[::-1][:top_k], 1):
        if i >= len(protein_seq): continue
        aa = protein_seq[i]
        b = "★" if aa in BINDING_AA else ""
        _pr(f"  {r:>3}. Pos {i:>4} {aa} | score={pp[i]:.4f} "
            f"IG={pig[i]:.3f} SG={psg[i]:.3f} {b}")
    pg = prot_attr["gate_map"]
    _pr(f"\n{'='*70}\nB+) GATE LOCALIZATION (support)\n{'='*70}")
    for r, i in enumerate(np.argsort(pg)[::-1][:10], 1):
        if i >= len(protein_seq): continue
        _pr(f"  {r:>3}. Pos {i:>4} {protein_seq[i]} | gate={pg[i]:.4f}")
    _pr(f"\n{'='*70}\nC) FUNCTIONAL GROUPS\n{'='*70}")
    seen = set()
    for fg in fgs:
        k = (fg["group"], tuple(fg["atoms"]))
        if k in seen: continue
        seen.add(k)
        _pr(f"  {len(seen):>3}. {fg['group']:<18} atoms={fg['atoms']} "
            f"score={fg['score']:.4f}")
        if len(seen) >= 10: break
    return {"pred": pred, "drug_attr": drug_attr,
            "prot_attr": prot_attr, "fgs": fgs}


def explain_core(model, drug_smiles, protein_seq,
                 top_k=25, run_masking=True, masking_top_k=15):
    model.eval()
    g    = drug_graph_cache[drug_smiles]
    pemb = load_protein_embedding(protein_seq)
    with torch.inference_mode():
        pred = model([g], [pemb])[0].item()
    drug_attr = compute_drug_attribution(model, drug_smiles, protein_seq)
    prot_attr = compute_protein_attribution(model, drug_smiles, protein_seq)
    fgs       = extract_functional_groups(drug_smiles, drug_attr["fused"])
    primary_attr = prot_attr["ig_stabilized"]
    gate_map     = prot_attr["gate_map"]
    top_attr_idx = list(np.argsort(primary_attr)[::-1][:top_k])
    top_gate_idx = list(np.argsort(gate_map)[::-1][:top_k])
    masking_result = None
    if run_masking:
        masking_result = run_residue_masking(
            model, drug_smiles, protein_seq,
            primary_attr, top_k=masking_top_k,
            random_baseline=True, verbose=False)
    return {
        "pred"              : pred,
        "drug_smiles"       : drug_smiles,
        "protein_seq"       : protein_seq,
        "drug_attr"         : drug_attr,
        "prot_attr"         : prot_attr,
        "functional_groups" : fgs,
        "top_attr_idx"      : top_attr_idx,
        "top_gate_idx"      : top_gate_idx,
        "masking"           : masking_result,
    }


# ===============================================================
# CROSS-ATTENTION EXTRACTION  (unchanged)
# ===============================================================
def extract_cross_attention(model, drug_smiles, protein_seq, layer=0):
    net = getattr(model, "_orig_mod", model)
    net.eval()

    g = drug_graph_cache[drug_smiles]
    pemb = load_protein_embedding(protein_seq)

    with torch.inference_mode():
        px, pm = pad_protein([pemb])
        px = px.to(net.device, dtype=torch.float32)
        pm = pm.to(net.device)

        dx, dm = net.drug([g])
        dx = dx.to(net.device); dm = dm.to(net.device)
        drug_summary = net._drug_summary(dx, dm)

        px = net.cross.project_protein(px)
        px_gated, _gates = net.residue_gate(px, drug_summary, pm)
        if net.use_local_self_attn:
            px_gated = net.prot_local(px_gated, pm)

        _, _, attns_d, _ = net.cross.forward_layers(
            dx, px_gated, dm, pm, return_attn=True)

    A_full = attns_d[layer][0].float().cpu().numpy()

    valid = (~pm[0].cpu().numpy())
    L = int(valid.sum())
    A = A_full[:, :L]

    mol = Chem.MolFromSmiles(drug_smiles)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()] if mol else []
    A = A[:len(symbols), :]

    return {"A": A, "symbols": symbols, "seq": protein_seq[:L],
            "n_atoms": A.shape[0], "n_res": L}


# ===============================================================
print(f"\n{'='*70}")
print("v18.2 GCN + BindingDB Kd + LOGIT_SHIFT — TRAINING + EXPLAINABILITY READY")
print(f"{'='*70}")
print(f"  Dataset                    : BindingDB Kd")
print(f"  Drug encoder               : DrugGCN (GCNConv x {N_GCN})")
print(f"  Auxiliary losses kept (1)  : nci_guided_loss")
print(f"  LAMBDA_GATE                : {LAMBDA_GATE}  (معطّلة)")
print(f"  LAMBDA_NCI                 : {LAMBDA_NCI}  (شغالة)")
print(f"  LOGIT_SHIFT (diagnostic)   : {LOGIT_SHIFT:+.2f}")
print(f"  LAMBDA_GATE_LOCALITY       : {LAMBDA_GATE_LOCALITY}  (removed)")
print(f"  LAMBDA_MOTIF               : {LAMBDA_MOTIF}  (removed)")
print(f"  LAMBDA_DIVERSITY           : {LAMBDA_DIVERSITY}  (removed)")
print(f"  LAMBDA_ALIGN               : {LAMBDA_ALIGN}  (removed)")
print(f"  Atom-type cache (drugs)    : {len(drug_atom_types)}")
print(f"  Locality sigma={LOCAL_SIGMA} scale={LOCAL_SCALE_FACTOR}")
print(f"  BATCH={BATCH} | EPOCHS={EPOCHS} | WARMUP={WARMUP_EPOCHS}")
print(f"  MAX_TRAIN_LEN={MAX_TRAIN_LEN} | LRU embedding cache: {load_protein_embedding.cache_info()}")
print(f"{'='*70}")