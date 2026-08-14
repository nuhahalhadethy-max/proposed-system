"""Independent BindingDB experiment cases used by first-code.ipynb."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from entmax import entmax15
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_batch
from tqdm.auto import tqdm
import esm

RDLogger.DisableLog("rdApp.error")

EXPECTED_SHA256 = "cab88dd05a2d0aec348fb83e0411d549f0526baa5d8f077454d270bc7448c924"
ESM_DIM, ESM_LAYER = 640, 30
ATOM_DIM, HIDDEN, HEADS = 27, 384, 8


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    seed: int = 42
    epochs: int = 70
    min_epochs: int = 20
    patience: int = 12
    warmup_epochs: int = 4
    batch_size: int = 8
    grad_accum: int = 1
    learning_rate: float = 8e-5
    esm_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    dropout: float = 0.10
    max_protein_len: int = 1024
    window_mode: str = "prefix"
    standardize_labels: bool = False
    identity_features: bool = False
    identity_dim: int = 64
    esm_finetune_layers: int = 0
    checkpoint_ensemble: bool = True
    affine_calibration: bool = True
    lambda_nci: float = 5e-4


BASE = ExperimentConfig(
    "00_current_modded", "Current repaired BindingDB GCN+ESM2 configuration")

CASE_CATALOG = {
    "00_current_modded": BASE,
    "01_early_stopping": replace(
        BASE, name="01_early_stopping",
        description="Long ceiling with validation-RMSE early stopping",
        epochs=120, min_epochs=20, patience=15),
    "02_hyperparameter_tuning": replace(
        BASE, name="02_hyperparameter_tuning",
        description="Validation-only LR/batch/dropout/weight-decay tuning"),
    "03_label_standardization": replace(
        BASE, name="03_label_standardization",
        description="Train on standardized pKd and invert predictions for metrics",
        standardize_labels=True),
    "04_multi_seed_ensemble": replace(
        BASE, name="04_multi_seed_ensemble",
        description="Fixed split, three training seeds, fixed mean ensemble"),
    "05_esm2_upper_finetune": replace(
        BASE, name="05_esm2_upper_finetune",
        description="Online ESM2 with its upper transformer layer trainable",
        epochs=30, min_epochs=10, patience=7, batch_size=2, grad_accum=4,
        learning_rate=5e-5, esm_learning_rate=1e-6, dropout=0.12,
        max_protein_len=512, esm_finetune_layers=1),
    "06_overlapping_windows": replace(
        BASE, name="06_overlapping_windows",
        description="Train across overlapping protein views and average three views",
        batch_size=4, max_protein_len=768, window_mode="overlap"),
    "07_identity_features": replace(
        BASE, name="07_identity_features",
        description="Train-only drug/target identity embeddings plus molecular features",
        identity_features=True),
    "08_calibrated_checkpoint_ensemble": replace(
        BASE, name="08_calibrated_checkpoint_ensemble",
        description="Validation-selected RMSE/CI/Pearson ensemble and affine calibration",
        checkpoint_ensemble=True, affine_calibration=True),
    "09_protocol_consistency": replace(
        BASE, name="09_protocol_consistency",
        description="Hash-locked rows, split and label transformation with a standalone run"),
}

TUNING_TRIALS = [
    replace(BASE, name="trial_lr4e5_b8_d10_w1e4", epochs=40, min_epochs=12,
            patience=8, learning_rate=4e-5, batch_size=8, dropout=.10, weight_decay=1e-4),
    replace(BASE, name="trial_lr8e5_b12_d12_w3e4", epochs=40, min_epochs=12,
            patience=8, learning_rate=8e-5, batch_size=12, dropout=.12, weight_decay=3e-4),
    replace(BASE, name="trial_lr12e4_b8_d18_w1e4", epochs=40, min_epochs=12,
            patience=8, learning_rate=1.2e-4, batch_size=8, dropout=.18, weight_decay=1e-4),
    replace(BASE, name="trial_lr6e5_b12_d15_w5e5", epochs=40, min_epochs=12,
            patience=8, learning_rate=6e-5, batch_size=12, dropout=.15, weight_decay=5e-5),
]


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def clean_smiles(value):
    mol = Chem.MolFromSmiles(value) if isinstance(value, str) else None
    return Chem.MolToSmiles(mol) if mol else None


def clean_protein(value):
    valid = set("ACDEFGHIKLMNPQRSTVWY")
    seq = "".join(c for c in value.upper() if c in valid) if isinstance(value, str) else ""
    return seq or None


def prepare_protocol(project_root: Path, max_rows: int = 0):
    data_path = project_root / "heret" / "BindingDB_Kd.csv"
    digest = _sha256(data_path)
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"Unexpected BindingDB file hash: {digest}")
    raw = pd.read_csv(data_path, usecols=["Drug", "Target", "Y"])
    raw_count = len(raw)
    raw = raw.dropna().copy()
    raw = raw[pd.to_numeric(raw.Y, errors="coerce").notna()].copy()
    raw["Y_nM"] = raw.Y.astype(float)
    raw = raw[raw.Y_nM > 0].copy()
    raw["Y"] = -np.log10(raw.Y_nM / 1e9)
    raw = raw[raw.Y.between(2.0, 12.0)].copy()
    smiles_map = {s: clean_smiles(s) for s in raw.Drug.unique()}
    target_map = {s: clean_protein(s) for s in raw.Target.unique()}
    raw["Drug"] = raw.Drug.map(smiles_map); raw["Target"] = raw.Target.map(target_map)
    raw = raw.dropna(subset=["Drug", "Target"])
    raw = raw[raw.Target.str.len().between(30, 2000)]
    frame = (raw.groupby(["Drug", "Target"], as_index=False, sort=False)
             .agg(Y=("Y", "median"), replicate_count=("Y", "size")))
    frame["pair_key"] = [hashlib.sha256(f"{d}\n{t}".encode()).hexdigest()
                         for d, t in zip(frame.Drug, frame.Target)]
    if frame.pair_key.duplicated().any():
        raise RuntimeError("Canonical pair keys are not unique")
    if max_rows and max_rows < len(frame):
        q = min(10, max(2, max_rows // 10))
        strata = pd.qcut(frame.Y.rank(method="first"), q=q, labels=False)
        frame, _ = train_test_split(frame, train_size=max_rows,
                                    random_state=42, stratify=strata)
        frame = frame.reset_index(drop=True)
    strata = pd.qcut(frame.Y.rank(method="first"),
                     q=min(20, max(2, len(frame) // 100)), labels=False)
    train, temp = train_test_split(frame, test_size=.2, random_state=42, stratify=strata)
    temp_strata = pd.qcut(temp.Y.rank(method="first"),
                          q=min(10, max(2, len(temp) // 50)), labels=False)
    valid, test = train_test_split(temp, test_size=.5, random_state=42,
                                   stratify=temp_strata)
    train = train.reset_index(drop=True); valid = valid.reset_index(drop=True)
    test = test.reset_index(drop=True)
    split_payload = {name: sorted(part.pair_key.tolist())
                     for name, part in (("train", train), ("valid", valid), ("test", test))}
    split_hash = hashlib.sha256(json.dumps(split_payload, sort_keys=True).encode()).hexdigest()
    protocol = {
        "dataset_sha256": digest, "raw_rows": raw_count,
        "clean_aggregated_pairs": len(frame), "replicates_represented": int(frame.replicate_count.sum()),
        "label": "pKd=-log10(Kd_nM/1e9), finite positive Kd, pKd in [2,12]",
        "aggregation": "median pKd per canonical SMILES/protein pair",
        "protein_length": "30..2000", "split": "fixed stratified pair 80/10/10 seed 42",
        "split_sha256": split_hash,
        "sizes": {"train": len(train), "valid": len(valid), "test": len(test)},
        "means": {"train": float(train.Y.mean()), "valid": float(valid.Y.mean()),
                  "test": float(test.Y.mean())},
        "old_notebook_results_loaded_or_compared": False,
    }
    return train, valid, test, protocol


def atom_features(atom):
    one = lambda x, values: [int(x == item) for item in values]
    values = one(atom.GetAtomicNum(), [1,6,7,8,9,15,16,17,35,53])
    values += one(atom.GetDegree(), [0,1,2,3,4,5])
    values += one(atom.GetTotalNumHs(), [0,1,2,3,4])
    values += one(atom.GetHybridization(), [Chem.rdchem.HybridizationType.SP,
                  Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3])
    values += [atom.GetFormalCharge(), int(atom.GetIsAromatic()), int(atom.IsInRing())]
    return values


def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms(): return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    scale = x.abs().amax(0, keepdim=True); scale[scale == 0] = 1; x = x / scale
    edges = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(); edges += [[i,j],[j,i]]
    if not edges: return None
    return Data(x=x, edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous())


def build_graph_cache(frames):
    drugs = pd.concat([x.Drug for x in frames]).unique()
    cache = {s: smiles_to_graph(s) for s in tqdm(drugs, desc="Drug graphs")}
    cache = {k:v for k,v in cache.items() if v is not None}
    print("Drug graphs:", len(cache)); return cache


class FrozenProteinCache:
    def __init__(self, sequences, cache_dir: Path, device):
        self.paths = {}; cache_dir.mkdir(parents=True, exist_ok=True)
        missing = []
        for seq in sequences:
            key = hashlib.sha256(("esm2_t30_layer30_ln_v1:" + seq).encode()).hexdigest()
            path = cache_dir / f"{key}.pt"; self.paths[seq] = path
            if not path.exists(): missing.append(seq)
        if missing:
            model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
            model = model.to(device).eval(); converter = alphabet.get_batch_converter()
            for parameter in model.parameters(): parameter.requires_grad = False
            for seq in tqdm(missing, desc="ESM2 embeddings"):
                windows = [(i, seq[i:i+512]) for i in range(0, max(1,len(seq)-511), 256)]
                if windows[-1][0] + len(windows[-1][1]) < len(seq): windows.append((len(seq)-512, seq[-512:]))
                _,_,tokens = converter([(str(i),w) for i,w in windows]); tokens=tokens.to(device)
                with torch.inference_mode():
                    reps=model(tokens,repr_layers=[ESM_LAYER])["representations"][ESM_LAYER][:,1:-1]
                out=torch.zeros(len(seq),ESM_DIM,device=device); count=torch.zeros(len(seq),device=device)
                for row,(start,w) in enumerate(windows):
                    n=len(w); out[start:start+n]+=reps[row,:n]; count[start:start+n]+=1
                out=F.layer_norm(out/count.clamp_min(1).unsqueeze(1),[ESM_DIM]).half().cpu()
                torch.save(out,self.paths[seq])
            del model; gc.collect(); torch.cuda.empty_cache()

    @lru_cache(maxsize=2048)
    def load(self, seq):
        return torch.load(self.paths[seq], map_location="cpu", weights_only=True)


def crop_start(seq, limit, mode, view=0, training=False, epoch=0, index=0):
    if len(seq) <= limit: return 0
    if mode == "prefix": return 0
    max_start = len(seq)-limit
    starts = sorted(set([0, max_start//2, max_start]))
    return starts[(epoch + index) % len(starts)] if training else starts[view % len(starts)]


class PairDataset(Dataset):
    def __init__(self, frame, graphs, proteins, config, training, drug_map, target_map):
        self.df=frame.reset_index(drop=True); self.graphs=graphs; self.proteins=proteins
        self.config=config; self.training=training; self.epoch=0; self.view=0
        self.drug_map=drug_map; self.target_map=target_map
    def __len__(self): return len(self.df)
    def __getitem__(self,index):
        row=self.df.iloc[index]; seq=row.Target
        start=crop_start(seq,self.config.max_protein_len,self.config.window_mode,
                         self.view,self.training,self.epoch,index)
        seq_view=seq[start:start+self.config.max_protein_len]
        emb=None if self.config.esm_finetune_layers else self.proteins.load(seq)[start:start+len(seq_view)]
        return (self.graphs[row.Drug],emb,float(row.Y),seq_view,row.Drug,
                self.drug_map.get(row.Drug,0),self.target_map.get(row.Target,0),row.pair_key)


def collate(items):
    graphs,embs,y,seqs,smiles,dids,tids,keys=zip(*items)
    if embs[0] is None: px=pm=None
    else:
        px=pad_sequence(embs,batch_first=True)
        pm=torch.arange(px.size(1)).unsqueeze(0)>=torch.tensor([x.size(0) for x in embs]).unsqueeze(1)
    return {"graphs":list(graphs),"px":px,"pm":pm,"y":torch.tensor(y),
            "seqs":list(seqs),"smiles":list(smiles),"drug_ids":torch.tensor(dids),
            "target_ids":torch.tensor(tids),"keys":list(keys)}


class LengthSampler:
    def __init__(self,dataset,batch_size,seed):
        self.dataset=dataset; self.batch_size=batch_size; self.seed=seed; self.epoch=0
        self.lengths=np.minimum(dataset.df.Target.str.len().to_numpy(),dataset.config.max_protein_len)
    def __len__(self): return math.ceil(len(self.dataset)/self.batch_size)
    def __iter__(self):
        rng=np.random.default_rng(self.seed+self.epoch); order=np.argsort(self.lengths); batches=[]
        for begin in range(0,len(order),self.batch_size*32):
            bucket=order[begin:begin+self.batch_size*32].copy(); rng.shuffle(bucket)
            batches += [bucket[i:i+self.batch_size].tolist() for i in range(0,len(bucket),self.batch_size)]
        rng.shuffle(batches); self.dataset.epoch=self.epoch; self.epoch+=1; yield from batches


class DrugGCN(nn.Module):
    def __init__(self, dropout):
        super().__init__(); self.proj=nn.Linear(ATOM_DIM,HIDDEN)
        self.convs=nn.ModuleList([GCNConv(HIDDEN,HIDDEN) for _ in range(3)])
        self.norms=nn.ModuleList([nn.LayerNorm(HIDDEN) for _ in range(3)])
        self.drop=nn.Dropout(dropout)
    def forward(self,items):
        batch=Batch.from_data_list(items).to(next(self.parameters()).device); h=self.proj(batch.x)
        for conv,norm in zip(self.convs,self.norms):
            h=norm(h+self.drop(F.gelu(conv(h,batch.edge_index))))
        dense,mask=to_dense_batch(h,batch.batch); return dense,~mask


class ResidueGate(nn.Module):
    def __init__(self,dropout):
        super().__init__(); self.net=nn.Sequential(nn.Linear(HIDDEN*2,HIDDEN),nn.GELU(),
                                                   nn.Dropout(dropout),nn.Linear(HIDDEN,1))
        self.smooth=nn.Conv1d(1,1,5,padding=2,bias=False)
        nn.init.constant_(self.smooth.weight,.2)
    def forward(self,p,d,mask):
        logits=self.net(torch.cat([p,d[:,None].expand(-1,p.size(1),-1)],-1)).squeeze(-1)
        valid=(~mask).float(); smooth=self.smooth((logits*valid).unsqueeze(1)).squeeze(1)
        count=self.smooth(valid.unsqueeze(1)).squeeze(1).clamp_min(1e-6)
        gates=torch.sigmoid((smooth/count).masked_fill(mask,-1e4)).masked_fill(mask,0)
        return p*gates.unsqueeze(-1),gates


class LocalAttention(nn.Module):
    def __init__(self,dropout):
        super().__init__(); self.attn=nn.MultiheadAttention(HIDDEN,HEADS,dropout=dropout,batch_first=True)
        self.n1=nn.LayerNorm(HIDDEN); self.n2=nn.LayerNorm(HIDDEN)
        self.ff=nn.Sequential(nn.Linear(HIDDEN,HIDDEN*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(HIDDEN*2,HIDDEN))
    def _run(self,x,mask):
        pos=torch.arange(x.size(1),device=x.device,dtype=torch.float32)
        dist=(pos[:,None]-pos[None]).abs(); bias=-(dist**2)/(2*26**2)*2
        padding=torch.zeros_like(mask,dtype=x.dtype).masked_fill(mask,float("-inf"))
        out=self.attn(x,x,x,attn_mask=bias.to(x.dtype),key_padding_mask=padding,need_weights=False)[0]
        x=self.n1(x+out); return self.n2(x+self.ff(x))
    def forward(self,x,mask):
        return checkpoint(self._run,x,mask,use_reentrant=False) if self.training and x.requires_grad else self._run(x,mask)


class CrossLayer(nn.Module):
    def __init__(self,dropout):
        super().__init__()
        self.d2p=nn.MultiheadAttention(HIDDEN,HEADS,dropout=dropout,batch_first=True)
        self.p2d=nn.MultiheadAttention(HIDDEN,HEADS,dropout=dropout,batch_first=True)
        self.nd1=nn.LayerNorm(HIDDEN); self.np1=nn.LayerNorm(HIDDEN)
        self.nd2=nn.LayerNorm(HIDDEN); self.np2=nn.LayerNorm(HIDDEN)
        self.fd=nn.Sequential(nn.Linear(HIDDEN,HIDDEN*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(HIDDEN*2,HIDDEN))
        self.fp=nn.Sequential(nn.Linear(HIDDEN,HIDDEN*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(HIDDEN*2,HIDDEN))
    def forward(self,d,p,dm,pm):
        do=self.d2p(d,p,p,key_padding_mask=pm,need_weights=False)[0]
        d=self.nd1(d+do); d=self.nd2(d+self.fd(d))
        po=self.p2d(p,d,d,key_padding_mask=dm,need_weights=False)[0]
        p=self.np1(p+po); p=self.np2(p+self.fp(p)); return d,p


class SparsePool(nn.Module):
    def __init__(self):
        super().__init__(); self.score=nn.Sequential(nn.Linear(HIDDEN,HIDDEN),nn.GELU(),nn.Linear(HIDDEN,1))
    def forward(self,x,mask):
        logits=self.score(x).squeeze(-1).masked_fill(mask,-1e4); weights=entmax15(logits,dim=-1)
        return (x*weights.unsqueeze(-1)).sum(1),weights


class AffinityModel(nn.Module):
    def __init__(self,config,n_drugs,n_targets):
        super().__init__(); d=config.dropout; self.identity=config.identity_features
        self.drug=DrugGCN(d); self.protein=nn.Linear(ESM_DIM,HIDDEN); self.gate=ResidueGate(d)
        self.local=LocalAttention(d); self.cross=nn.ModuleList([CrossLayer(d) for _ in range(2)])
        self.dp=SparsePool(); self.pp=SparsePool()
        self.fuse=nn.Sequential(nn.Linear(HIDDEN*2,HIDDEN),nn.Sigmoid())
        if self.identity:
            self.de=nn.Embedding(n_drugs+1,config.identity_dim,padding_idx=0)
            self.te=nn.Embedding(n_targets+1,config.identity_dim,padding_idx=0)
            self.identity_fuse=nn.Sequential(nn.Linear(HIDDEN+2*config.identity_dim,HIDDEN),nn.GELU(),nn.LayerNorm(HIDDEN))
        self.head=nn.Sequential(nn.Linear(HIDDEN,512),nn.GELU(),nn.Dropout(d),
            nn.Linear(512,256),nn.GELU(),nn.Dropout(d),nn.Linear(256,128),nn.GELU(),
            nn.Dropout(d),nn.Linear(128,1))
    def forward(self,graphs,px,pm,dids,tids):
        dx,dm=self.drug(graphs); px=self.protein(px.float())
        valid=(~dm).float().unsqueeze(-1); summary=(dx*valid).sum(1)/valid.sum(1).clamp_min(1)
        px,gates=self.gate(px,summary,pm); px=self.local(px,pm)
        for layer in self.cross:
            if self.training:
                dx,px=checkpoint(lambda a,b,lr=layer:lr(a,b,dm,pm),dx,px,use_reentrant=False)
            else: dx,px=layer(dx,px,dm,pm)
        dv,dw=self.dp(dx,dm); pv,pw=self.pp(px,pm); alpha=self.fuse(torch.cat([dv,pv],-1))
        fused=alpha*dv+(1-alpha)*pv
        if self.identity:
            fused=self.identity_fuse(torch.cat([fused,self.de(dids),self.te(tids)],-1))
        return self.head(fused).squeeze(-1),{"gates":gates,"drug_pool":dw,"protein_pool":pw}


class OnlineESM(nn.Module):
    def __init__(self,layers,device):
        super().__init__(); self.model,self.alphabet=esm.pretrained.esm2_t30_150M_UR50D()
        self.converter=self.alphabet.get_batch_converter(); self.model=self.model.to(device)
        for p in self.model.parameters(): p.requires_grad=False
        for layer in self.model.layers[-layers:]:
            for p in layer.parameters(): p.requires_grad=True
        for p in self.model.emb_layer_norm_after.parameters(): p.requires_grad=True
    def forward(self,seqs):
        _,_,tokens=self.converter([(str(i),s) for i,s in enumerate(seqs)])
        tokens=tokens.to(next(self.parameters()).device)
        reps=self.model(tokens,repr_layers=[ESM_LAYER])["representations"][ESM_LAYER]
        pieces=[reps[i,1:len(seq)+1] for i,seq in enumerate(seqs)]
        px=pad_sequence(pieces,batch_first=True)
        pm=torch.arange(px.size(1),device=px.device)[None]>=torch.tensor([len(s) for s in seqs],device=px.device)[:,None]
        return px,pm
    def trainable_state(self):
        return {name:value.detach().cpu() for name,value in self.state_dict().items()
                if dict(self.named_parameters()).get(name) is not None and dict(self.named_parameters())[name].requires_grad}
    def load_trainable_state(self,state):
        current=self.state_dict(); current.update(state); self.load_state_dict(current)


def concordance_index(labels,predictions):
    y=np.asarray(labels); p=np.asarray(predictions)
    values=np.unique(p); ranks=np.searchsorted(values,p)+1; order=np.argsort(y,kind="mergesort")
    tree=np.zeros(len(values)+1,dtype=np.int64)
    def query(i):
        n=0
        while i>0:n+=tree[i];i-=i&-i
        return n
    def add(i):
        while i<len(tree):tree[i]+=1;i+=i&-i
    good=0.; comparable=0; previous=0; start=0
    while start<len(order):
        end=start+1
        while end<len(order) and y[order[end]]==y[order[start]]:end+=1
        for pos in range(start,end):
            rank=int(ranks[order[pos]]); less=query(rank-1)
            good+=less+.5*(query(rank)-less); comparable+=previous
        for pos in range(start,end):add(int(ranks[order[pos]]))
        previous+=end-start;start=end
    return good/comparable if comparable else 0.


def metrics(predictions,labels):
    p=np.asarray(predictions,dtype=float); y=np.asarray(labels,dtype=float)
    mse=float(np.mean((p-y)**2)); corr=0. if np.std(p)<1e-9 else float(pearsonr(p,y)[0])
    if not np.isfinite(corr):corr=0.
    return {"rmse":math.sqrt(mse),"mse":mse,"ci":float(concordance_index(y,p)),"pearson":corr}


def affine(predictions,labels):
    p=np.asarray(predictions); y=np.asarray(labels)
    if np.std(p)<1e-9:return 0.,float(y.mean())
    slope,intercept=np.linalg.lstsq(np.column_stack([p,np.ones_like(p)]),y,rcond=None)[0]
    return float(slope),float(intercept)


def nci_loss(gates,seqs,smiles,mask):
    compatible=set("HDEKRNQSTCYW"); total=gates.new_tensor(0.); count=0
    for i,(seq,smi) in enumerate(zip(seqs,smiles)):
        length=min(len(seq),gates.size(1)); prior=torch.tensor(
            [.85 if aa in compatible else .35 for aa in seq[:length]],device=gates.device)
        valid=(~mask[i,:length]).float(); g=gates[i,:length]*valid; prior=prior*valid
        if g.norm()>1e-7 and prior.norm()>1e-7:
            total+=1-F.cosine_similarity(g[None],prior[None]).mean();count+=1
    return total/max(count,1)


def make_loaders(config,train,valid,test,graphs,proteins,seed):
    drug_map={value:i+1 for i,value in enumerate(sorted(train.Drug.unique()))}
    target_map={value:i+1 for i,value in enumerate(sorted(train.Target.unique()))}
    datasets=[PairDataset(frame,graphs,proteins,config,index==0,drug_map,target_map)
              for index,frame in enumerate((train,valid,test))]
    loaders=[DataLoader(datasets[0],batch_sampler=LengthSampler(datasets[0],config.batch_size,seed),
                        collate_fn=collate,num_workers=0,pin_memory=False)]
    loaders += [DataLoader(ds,batch_size=config.batch_size,shuffle=False,collate_fn=collate,
                           num_workers=0,pin_memory=False) for ds in datasets[1:]]
    return datasets,loaders,drug_map,target_map


def forward_batch(model,online,batch,device):
    if online is None: px=batch["px"].to(device,dtype=torch.float32);pm=batch["pm"].to(device)
    else:px,pm=online(batch["seqs"])
    prediction,info=model(batch["graphs"],px,pm,batch["drug_ids"].to(device),batch["target_ids"].to(device))
    return prediction,info,pm


def predict(model,online,loader,dataset,config,device,label_mean,label_std):
    views=range(3) if config.window_mode=="overlap" else range(1); all_predictions=[]
    labels=keys=None
    model.eval();
    if online is not None:online.eval()
    for view in views:
        dataset.view=view; current=[]; current_labels=[]; current_keys=[]
        with torch.inference_mode():
            for batch in loader:
                with torch.amp.autocast("cuda",enabled=device.type=="cuda",dtype=torch.float16):
                    output,_,_=forward_batch(model,online,batch,device)
                if config.standardize_labels:output=output*label_std+label_mean
                current.extend(output.float().cpu().numpy());current_labels.extend(batch["y"].numpy());current_keys.extend(batch["keys"])
        all_predictions.append(np.asarray(current));labels=np.asarray(current_labels);keys=current_keys
    dataset.view=0
    return np.mean(all_predictions,axis=0),labels,keys


def save_checkpoint(path,model,online,epoch,extra=None):
    payload={"model":model.state_dict(),"epoch":epoch,"extra":extra or {}}
    if online is not None:payload["online_trainable"]=online.trainable_state()
    torch.save(payload,path)


def load_checkpoint(path,model,online,device):
    payload=torch.load(path,map_location=device,weights_only=False);model.load_state_dict(payload["model"])
    if online is not None and "online_trainable" in payload:online.load_trainable_state(payload["online_trainable"])
    return payload


def run_single(config,train,valid,test,graphs,proteins,case_dir,device,
               evaluate_test=True,smoke=False):
    case_dir.mkdir(parents=True,exist_ok=True);set_seed(config.seed)
    datasets,loaders,drug_map,target_map=make_loaders(config,train,valid,test,graphs,proteins,config.seed)
    train_loader,valid_loader,test_loader=loaders
    model=AffinityModel(config,len(drug_map),len(target_map)).to(device)
    online=OnlineESM(config.esm_finetune_layers,device) if config.esm_finetune_layers else None
    label_mean=float(train.Y.mean());label_std=float(train.Y.std(ddof=0)) if config.standardize_labels else 1.
    nn.init.zeros_(model.head[-1].weight)
    nn.init.constant_(model.head[-1].bias,0. if config.standardize_labels else label_mean)
    base_params=[];no_decay=[]
    for name,p in model.named_parameters():
        (no_decay if p.ndim<2 or name.endswith("bias") else base_params).append(p)
    groups=[{"params":base_params,"lr":config.learning_rate,"weight_decay":config.weight_decay},
            {"params":no_decay,"lr":config.learning_rate,"weight_decay":0.}]
    if online is not None:
        groups.append({"params":[p for p in online.parameters() if p.requires_grad],
                       "lr":config.esm_learning_rate,"weight_decay":config.weight_decay})
    optimizer=torch.optim.AdamW(groups); scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    def schedule(epoch):
        if epoch<config.warmup_epochs:return (epoch+1)/max(1,config.warmup_epochs)
        progress=(epoch-config.warmup_epochs)/max(1,config.epochs-config.warmup_epochs)
        return .5*(1+math.cos(math.pi*progress))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    paths={metric:case_dir/f"best_{metric}.pt" for metric in ("rmse","ci","pearson")}
    resume_path=case_dir/"resume.pt"; history=[];start_epoch=0
    best={"rmse":float("inf"),"ci":-float("inf"),"pearson":-float("inf")};stale=0
    signature=hashlib.sha256(json.dumps(asdict(config),sort_keys=True).encode()).hexdigest()
    if resume_path.exists() and not smoke:
        state=torch.load(resume_path,map_location=device,weights_only=False)
        if state.get("signature")!=signature:raise RuntimeError(f"Resume mismatch in {case_dir}")
        model.load_state_dict(state["model"])
        if online is not None:online.load_trainable_state(state["online_trainable"])
        optimizer.load_state_dict(state["optimizer"]);scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"]);history=state["history"];best=state["best"]
        stale=state["stale"];start_epoch=state["epoch"]
        print(config.name,"resuming at epoch",start_epoch+1)
    manifest={"config":asdict(config),"signature":signature,"label_mean":label_mean,
              "label_std":label_std,"test_labels_used_for_selection":False,
              "old_notebook_results_loaded_or_compared":False}
    _json(case_dir/"run_manifest.json",manifest)
    for epoch in range(start_epoch,config.epochs):
        began=time.time();model.train();
        if online is not None:online.train()
        optimizer.zero_grad(set_to_none=True);sum_squared=0.;seen=0
        for step,batch in enumerate(train_loader):
            y=batch["y"].to(device)
            target=(y-label_mean)/label_std if config.standardize_labels else y
            with torch.amp.autocast("cuda",enabled=device.type=="cuda",dtype=torch.float16):
                output,info,pm=forward_batch(model,online,batch,device)
                primary=F.mse_loss(output,target)
                loss=(primary+config.lambda_nci*nci_loss(info["gates"],batch["seqs"],batch["smiles"],pm))/config.grad_accum
            scaler.scale(loss).backward()
            if (step+1)%config.grad_accum==0 or step+1==len(train_loader):
                scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),1.)
                if online is not None:nn.utils.clip_grad_norm_([p for p in online.parameters() if p.requires_grad],1.)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            original=output.detach()*label_std+label_mean if config.standardize_labels else output.detach()
            sum_squared+=float(((original-y)**2).sum());seen+=len(y)
        vp,vy,_=predict(model,online,valid_loader,datasets[1],config,device,label_mean,label_std)
        vm=metrics(vp,vy);train_rmse=math.sqrt(sum_squared/max(seen,1));scheduler.step()
        improved=vm["rmse"]<best["rmse"]-1e-4;stale=0 if improved else stale+1
        for metric_name in best:
            better=vm[metric_name]<best[metric_name] if metric_name=="rmse" else vm[metric_name]>best[metric_name]
            if better:best[metric_name]=vm[metric_name];save_checkpoint(paths[metric_name],model,online,epoch+1,{"validation":vm})
        record={"epoch":epoch+1,"train_rmse":train_rmse,**{f"valid_{k}":v for k,v in vm.items()},
                "lr":optimizer.param_groups[0]["lr"],"seconds":time.time()-began}
        history.append(record);print(f"{config.name} ep{epoch+1:03d} train={train_rmse:.4f} val={vm['rmse']:.4f} CI={vm['ci']:.4f} r={vm['pearson']:.4f}")
        resume={"signature":signature,"epoch":epoch+1,"model":model.state_dict(),
                "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),
                "history":history,"best":best,"stale":stale}
        if online is not None:resume["online_trainable"]=online.trainable_state()
        temporary=resume_path.with_suffix(".tmp");torch.save(resume,temporary);os.replace(temporary,resume_path)
        _json(case_dir/"history.json",history)
        if epoch+1>=config.min_epochs and stale>=config.patience:
            print("Early stopping",config.name,"at",epoch+1);break
    specs=[("rmse",paths["rmse"]),("ci",paths["ci"]),("pearson",paths["pearson"])]
    val_predictions=[];test_predictions=[];validation_labels=test_labels=keys=None
    checkpoint_metrics={}
    for name,path in specs:
        load_checkpoint(path,model,online,device)
        vp,vy,_=predict(model,online,valid_loader,datasets[1],config,device,label_mean,label_std)
        val_predictions.append(vp);validation_labels=vy;checkpoint_metrics[name]={"validation":metrics(vp,vy)}
        if evaluate_test:
            tp,ty,keys=predict(model,online,test_loader,datasets[2],config,device,label_mean,label_std)
            test_predictions.append(tp);test_labels=ty;checkpoint_metrics[name]["test"]=metrics(tp,ty)
    weights=np.array([1.,0.,0.]);slope,intercept=1.,0.
    if config.checkpoint_ensemble:
        V=np.vstack(val_predictions);selection=None
        for i in range(21):
            for j in range(21-i):
                w=np.array([i,j,20-i-j],float)/20;raw=w@V
                a,b=affine(raw,validation_labels) if config.affine_calibration else (1.,0.)
                candidate=(metrics(a*raw+b,validation_labels)["rmse"],w,a,b)
                if selection is None or candidate[0]<selection[0]:selection=candidate
        _,weights,slope,intercept=selection
    val_final=metrics(slope*(weights@np.vstack(val_predictions))+intercept,validation_labels)
    result={"case":config.name,"validation":val_final,"checkpoints":checkpoint_metrics,
            "ensemble_weights":weights.tolist(),"calibration":{"slope":slope,"intercept":intercept},
            "test_labels_used_for_selection":False,"old_notebook_results_loaded_or_compared":False}
    if evaluate_test:
        final=slope*(weights@np.vstack(test_predictions))+intercept;result["test"]=metrics(final,test_labels)
        pd.DataFrame({"pair_key":keys,"label_pKd":test_labels,"prediction_pKd":final}).to_csv(case_dir/"test_predictions.csv",index=False)
    _json(case_dir/"metrics.json",result)
    if history:
        fig,axes=plt.subplots(1,2,figsize=(11,4));epochs=[x["epoch"] for x in history]
        axes[0].plot(epochs,[x["train_rmse"] for x in history],label="train")
        axes[0].plot(epochs,[x["valid_rmse"] for x in history],label="validation");axes[0].legend();axes[0].set_title("RMSE")
        axes[1].plot(epochs,[x["valid_ci"] for x in history],label="CI")
        axes[1].plot(epochs,[x["valid_pearson"] for x in history],label="Pearson");axes[1].legend();axes[1].set_title("Validation")
        for axis in axes:axis.grid(alpha=.3);axis.set_xlabel("epoch")
        fig.tight_layout();fig.savefig(case_dir/"training_curves.png",dpi=150);plt.close(fig)
    del model,online,optimizer,loaders,datasets;gc.collect();torch.cuda.empty_cache()
    return result


def smoke_config(config):
    return replace(config,epochs=1,min_epochs=1,patience=1,warmup_epochs=1,
                   batch_size=2,grad_accum=1,max_protein_len=64)


def run_case(name,train,valid,test,protocol,graphs,proteins,root,device,smoke=False):
    if name not in CASE_CATALOG:raise KeyError(f"Unknown case: {name}")
    case_dir=root/name;case_dir.mkdir(parents=True,exist_ok=True)
    _json(case_dir/"protocol_integrity.json",protocol)
    config=CASE_CATALOG[name];print("\n"+"="*88+f"\n{name}: {config.description}\n"+"="*88)
    if name=="02_hyperparameter_tuning":
        trials=TUNING_TRIALS[:1] if smoke else TUNING_TRIALS;records=[]
        for trial in trials:
            trial=smoke_config(trial) if smoke else trial
            result=run_single(trial,train,valid,test,graphs,proteins,case_dir/"trials"/trial.name,
                              device,evaluate_test=False,smoke=smoke)
            records.append({"trial":trial.name,"validation":result["validation"],"config":asdict(trial)})
        selected=min(records,key=lambda item:item["validation"]["rmse"])
        _json(case_dir/"validation_selection.json",{"selection_metric":"validation RMSE",
              "test_used":False,"trials":records,"selected":selected["trial"]})
        winner=ExperimentConfig(**selected["config"])
        final=replace(winner,name="selected_refit",epochs=70,min_epochs=20,patience=12)
        if smoke:final=smoke_config(final)
        result=run_single(final,train,valid,test,graphs,proteins,case_dir/"selected_refit",
                          device,evaluate_test=True,smoke=smoke)
    elif name=="04_multi_seed_ensemble":
        seeds=[42] if smoke else [17,42,73];runs=[];tables=[]
        for seed in seeds:
            current=replace(config,name=f"seed_{seed}",seed=seed)
            if smoke:current=smoke_config(current)
            result=run_single(current,train,valid,test,graphs,proteins,case_dir/f"seed_{seed}",
                              device,evaluate_test=True,smoke=smoke);runs.append(result)
            table=pd.read_csv(case_dir/f"seed_{seed}"/"test_predictions.csv").sort_values("pair_key")
            tables.append(table)
        labels=tables[0].label_pKd.to_numpy();pred=np.mean(
            np.vstack([table.prediction_pKd.to_numpy() for table in tables]),axis=0)
        ensemble={"case":name,"seeds":seeds,"aggregation":"fixed arithmetic mean of each seed's validation-selected model",
                  "test":metrics(pred,labels),"test_labels_used_for_selection":False,
                  "old_notebook_results_loaded_or_compared":False}
        _json(case_dir/"ensemble_metrics.json",ensemble)
        pd.DataFrame({"pair_key":tables[0].pair_key,"label_pKd":labels,
                      "prediction_pKd":pred}).to_csv(case_dir/"ensemble_test_predictions.csv",index=False)
        result=ensemble
    else:
        current=smoke_config(config) if smoke else config
        result=run_single(current,train,valid,test,graphs,proteins,case_dir/"run",
                          device,evaluate_test=True,smoke=smoke)
    _json(case_dir/"CASE_FINISHED.json",{"case":name,"finished_at":time.time(),
          "result_file":"ensemble_metrics.json" if name=="04_multi_seed_ensemble" else
          "selected_refit/metrics.json" if name=="02_hyperparameter_tuning" else "run/metrics.json"})
    print(f"FINISHED {name} -> {case_dir}");return result


def run_cases(project_root,selected_cases,max_rows=0,smoke=False,result_root=None):
    project_root=Path(project_root).resolve()
    root=Path(result_root).resolve() if result_root else project_root/"first_code"
    root.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("TORCH_HOME",str(project_root/"artifacts"/"torch"))
    invalid=[name for name in selected_cases if name not in CASE_CATALOG]
    if invalid:raise ValueError(f"Unknown cases: {invalid}")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision("high")
    subset=max_rows or (32 if smoke else 0)
    train,valid,test,protocol=prepare_protocol(project_root,subset)
    print("Device:",device,"| fixed split:",protocol["sizes"],"| split SHA-256:",protocol["split_sha256"])
    print("No old notebook result is loaded or compared.")
    graphs=build_graph_cache((train,valid,test))
    needs_frozen=any(CASE_CATALOG[name].esm_finetune_layers==0 for name in selected_cases)
    proteins=None
    if needs_frozen:
        sequences=pd.concat([train.Target,valid.Target,test.Target]).unique()
        proteins=FrozenProteinCache(sequences,project_root/"artifacts"/"protein_embeddings_esm2_t30",device)
    outputs={}
    for name in selected_cases:
        outputs[name]=run_case(name,train,valid,test,protocol,graphs,proteins,root,device,smoke)
    print("barq iam finished first-code cases back to codex and i will do the rest")
    return outputs


@dataclass
class ExplanationContext:
    case_name: str
    run_dir: Path
    output_dir: Path
    config: ExperimentConfig
    model: nn.Module
    online: nn.Module | None
    graphs: dict
    proteins: object | None
    test: pd.DataFrame
    drug_map: dict
    target_map: dict
    device: torch.device
    label_mean: float
    label_std: float
    checkpoint_name: str


def load_selected_case(project_root,case_name):
    project_root=Path(project_root).resolve();case_root=project_root/"first_code"/case_name
    if not (case_root/"CASE_FINISHED.json").exists():
        raise RuntimeError(f"Case {case_name} is not finished. Complete the training cell first.")
    if case_name=="02_hyperparameter_tuning":run_dir=case_root/"selected_refit"
    elif case_name=="04_multi_seed_ensemble":run_dir=case_root/"seed_42"
    else:run_dir=case_root/"run"
    manifest=json.loads((run_dir/"run_manifest.json").read_text(encoding="utf-8"))
    config=ExperimentConfig(**manifest["config"]);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train,valid,test,_=prepare_protocol(project_root,0);graphs=build_graph_cache((train,valid,test))
    drug_map={value:i+1 for i,value in enumerate(sorted(train.Drug.unique()))}
    target_map={value:i+1 for i,value in enumerate(sorted(train.Target.unique()))}
    proteins=None
    if not config.esm_finetune_layers:
        proteins=FrozenProteinCache(pd.concat([train.Target,valid.Target,test.Target]).unique(),
            project_root/"artifacts"/"protein_embeddings_esm2_t30",device)
    model=AffinityModel(config,len(drug_map),len(target_map)).to(device)
    online=OnlineESM(config.esm_finetune_layers,device) if config.esm_finetune_layers else None
    result=json.loads((run_dir/"metrics.json").read_text(encoding="utf-8"))
    weights=np.asarray(result.get("ensemble_weights",[1,0,0]),dtype=float)
    metric_names=["rmse","ci","pearson"];chosen=metric_names[int(np.argmax(weights))]
    checkpoint_path=run_dir/f"best_{chosen}.pt"
    if not checkpoint_path.exists():checkpoint_path=run_dir/"best_rmse.pt";chosen="rmse"
    load_checkpoint(checkpoint_path,model,online,device);model.eval()
    if online is not None:online.eval()
    output_dir=case_root/"explanations";output_dir.mkdir(exist_ok=True)
    context=ExplanationContext(case_name,run_dir,output_dir,config,model,online,graphs,proteins,
        test,drug_map,target_map,device,float(manifest["label_mean"]),float(manifest["label_std"]),chosen)
    _json(output_dir/"explanation_manifest.json",{
        "case":case_name,"run_directory":str(run_dir),"representative_checkpoint":chosen,
        "checkpoint_choice":"largest validation-selected checkpoint weight; seed_42 represents the multi-seed case",
        "positions":"1-based coordinates in the original protein sequence",
        "old_notebook_results_loaded_or_compared":False})
    print(f"Loaded {case_name} representative checkpoint: best_{chosen}.pt")
    print("Explanation outputs:",output_dir);return context


def select_explanation_rows(context,count=2):
    frame=context.test.copy();threshold=frame.Y.quantile(.75);chosen=[];drugs=set();targets=set()
    for _,row in frame[frame.Y>=threshold].sort_values("Y",ascending=False).iterrows():
        mol=Chem.MolFromSmiles(row.Drug)
        if mol is None or mol.GetNumAtoms()>80 or row.Drug in drugs or row.Target in targets:continue
        chosen.append(row);drugs.add(row.Drug);targets.add(row.Target)
        if len(chosen)==count:break
    if len(chosen)<count:
        for _,row in frame.sort_values("Y",ascending=False).iterrows():
            if row.pair_key not in {item.pair_key for item in chosen}:chosen.append(row)
            if len(chosen)==count:break
    return chosen


def _pair_inputs(context,row,view=1):
    seq=row.Target;start=crop_start(seq,context.config.max_protein_len,
        context.config.window_mode,view=view,training=False)
    seq_view=seq[start:start+context.config.max_protein_len]
    if context.online is not None:
        with torch.no_grad():px,pm=context.online([seq_view])
        px=px.detach().float();pm=pm.detach()
    else:
        emb=context.proteins.load(seq)[start:start+len(seq_view)].float()
        px=emb.unsqueeze(0).to(context.device);pm=torch.zeros((1,len(seq_view)),dtype=torch.bool,device=context.device)
    did=torch.tensor([context.drug_map.get(row.Drug,0)],device=context.device)
    tid=torch.tensor([context.target_map.get(row.Target,0)],device=context.device)
    return context.graphs[row.Drug],px,pm,did,tid,seq_view,start


def _original_prediction(context,output):
    return output*context.label_std+context.label_mean if context.config.standardize_labels else output


def run_selected_gate_diagnostics(context):
    row=select_explanation_rows(context,1)[0];graph,px,pm,did,tid,seq,start=_pair_inputs(context,row)
    with torch.inference_mode():prediction,info=context.model([graph],px,pm,did,tid)
    gates=info["gates"][0,:len(seq)].float().cpu();pred=float(_original_prediction(context,prediction)[0])
    report={"case":context.case_name,"pair_key":row.pair_key,"true_pKd":float(row.Y),
        "predicted_pKd":pred,"protein_window_length":len(seq),"original_window_start":start,
        "drug_atoms":int(graph.x.size(0)),"gate_min":float(gates.min()),
        "gate_mean":float(gates.mean()),"gate_max":float(gates.max()),
        "active_gate_fraction":float((gates>.5).float().mean()),"all_finite":bool(torch.isfinite(gates).all())}
    _json(context.output_dir/"gate_diagnostics.json",report)
    print("Selected-case gate diagnostic")
    for key,value in report.items():print(f"  {key}: {value}")
    return report


FUNCTIONAL_GROUPS={"Hydroxyl":"[OX2H]","Amine":"[NX3;H2,H1;!$(NC=O)]",
    "Carbonyl":"[CX3]=[OX1]","Carboxylic":"[CX3](=O)[OX2H]",
    "Amide":"[NX3][CX3](=[OX1])","Aromatic ring":"a1aaaaa1",
    "Halogen":"[F,Cl,Br,I]","Pyridine":"n1ccccc1"}


def explain_selected_sample(context,sample_number=1,top_k=15,ig_steps=8,mask_top_k=8):
    rows=select_explanation_rows(context,2)
    if sample_number not in (1,2):raise ValueError("sample_number must be 1 or 2")
    row=rows[sample_number-1];graph,px,pm,did,tid,seq,start=_pair_inputs(context,row,view=1)
    context.model.eval();baseline=px.mean(1,keepdim=True).expand_as(px);integrated=torch.zeros_like(px)
    for alpha in torch.linspace(1/ig_steps,1,ig_steps,device=context.device):
        x=(baseline+alpha*(px-baseline)).detach().requires_grad_(True)
        output,_=context.model([graph],x,pm,did,tid)
        grad=torch.autograd.grad(_original_prediction(context,output).sum(),x)[0]
        integrated+=grad.detach()/ig_steps
    residue=((px-baseline)*integrated).norm(dim=-1)[0].detach().cpu().numpy()
    residue=residue/(residue.max()+1e-9)
    with torch.inference_mode():raw,info=context.model([graph],px,pm,did,tid)
    prediction=float(_original_prediction(context,raw)[0]);gates=info["gates"][0,:len(seq)].float().cpu().numpy()
    gates=gates/(gates.max()+1e-9)
    g=graph.clone();g.x=g.x.detach().to(context.device).requires_grad_(True)
    output,_=context.model([g],px,pm,did,tid);context.model.zero_grad(set_to_none=True)
    _original_prediction(context,output).sum().backward()
    atom=(g.x.grad*g.x).sum(-1).abs().detach().cpu().numpy();atom=atom/(atom.max()+1e-9)
    top_res=np.argsort(residue)[::-1][:top_k];top_atoms=np.argsort(atom)[::-1][:top_k]
    neutral=px.mean(1,keepdim=True);deltas=[]
    for index in top_res[:mask_top_k]:
        masked=px.clone();masked[0,index]=neutral[0,0]
        with torch.inference_mode():value=context.model([graph],masked,pm,did,tid)[0]
        deltas.append(abs(prediction-float(_original_prediction(context,value)[0])))
    model=context.model
    with torch.inference_mode():
        dx,dm=model.drug([graph]);projected=model.protein(px.float())
        valid=(~dm).float().unsqueeze(-1);summary=(dx*valid).sum(1)/valid.sum(1).clamp_min(1)
        projected,_=model.gate(projected,summary,pm);projected=model.local(projected,pm)
        _,attention=model.cross[0].d2p(dx,projected,projected,key_padding_mask=pm,
            need_weights=True,average_attn_weights=True)
        cross=attention[0].mean(0)[:len(seq)].float().cpu().numpy();cross=cross/(cross.max()+1e-9)
    mol=Chem.MolFromSmiles(row.Drug);groups=[]
    for name,smarts in FUNCTIONAL_GROUPS.items():
        pattern=Chem.MolFromSmarts(smarts)
        for match in mol.GetSubstructMatches(pattern):
            groups.append({"group":name,"atoms":list(match),"score":float(np.mean(atom[list(match)]))})
    groups=sorted(groups,key=lambda item:-item["score"])[:10]
    payload={"case":context.case_name,"sample":sample_number,"pair_key":row.pair_key,
        "true_pKd":float(row.Y),"predicted_pKd":prediction,"window_start_zero_based":start,
        "window_length":len(seq),"top_residues":[{"position_1_based":int(start+i+1),
        "amino_acid":seq[i],"integrated_gradients":float(residue[i]),"gate":float(gates[i]),
        "mask_delta_pKd":float(deltas[j]) if j<len(deltas) else None} for j,i in enumerate(top_res)],
        "top_atoms":[{"atom_index":int(i),"element":mol.GetAtomWithIdx(int(i)).GetSymbol(),
        "gradient_score":float(atom[i])} for i in top_atoms],"functional_groups":groups}
    stem=f"sample_{sample_number}";_json(context.output_dir/f"{stem}_explanation.json",payload)
    positions=np.arange(len(seq))+start+1;fig,axes=plt.subplots(2,1,figsize=(15,7),sharex=True)
    axes[0].plot(positions,residue,label="Integrated gradients");axes[0].plot(positions,gates,label="Residue gate",alpha=.8)
    axes[0].scatter(positions[top_res],residue[top_res],s=18,color="red");axes[0].legend();axes[0].set_ylabel("normalized score")
    axes[1].plot(positions,cross,color="purple",label="mean drug→protein attention");axes[1].legend();axes[1].set_xlabel("original protein position")
    axes[1].set_ylabel("normalized score")
    for axis in axes:axis.grid(alpha=.25)
    fig.suptitle(f"{context.case_name} sample {sample_number}: true={row.Y:.3f}, predicted={prediction:.3f}")
    fig.tight_layout();fig.savefig(context.output_dir/f"{stem}_protein.png",dpi=160);plt.close(fig)
    Draw.MolToFile(mol,str(context.output_dir/f"{stem}_drug.png"),size=(900,600),
                   highlightAtoms=[int(i) for i in top_atoms[:min(10,len(top_atoms))]])
    print(f"Sample {sample_number}: true pKd={row.Y:.4f}, predicted={prediction:.4f}, window={start+1}..{start+len(seq)}")
    print("Top residues (original 1-based position, AA, IG, gate):")
    for item in payload["top_residues"]:print(item)
    print("Saved:",context.output_dir/f"{stem}_explanation.json")
    return payload


# Extended research-style explainer. This final definition intentionally replaces
# the compact implementation above while keeping the notebook API unchanged.
def _unit_scale(values):
    values=np.asarray(values,dtype=np.float64);maximum=float(np.max(np.abs(values))) if values.size else 0.
    return values/(maximum+1e-9)


def _safe_corr(left,right):
    left=np.asarray(left);right=np.asarray(right);n=min(len(left),len(right))
    if n<2 or np.std(left[:n])<1e-12 or np.std(right[:n])<1e-12:return 0.
    value=float(np.corrcoef(left[:n],right[:n])[0,1]);return value if np.isfinite(value) else 0.


def _find_all(seq,motifs):
    found=[]
    for name,patterns in motifs.items():
        for pattern in patterns:
            start=0
            while True:
                position=seq.find(pattern,start)
                if position<0:break
                found.append({"name":name,"pattern":pattern,"start":position,
                              "end":position+len(pattern)-1})
                start=position+1
    unique={(item["name"],item["start"],item["end"]):item for item in found}
    return sorted(unique.values(),key=lambda item:(item["start"],item["name"]))


def _kinase_regions(seq,motifs):
    by_name={name:sorted({item["start"] for item in motifs if item["name"]==name})
             for name in ("VAIK","HRD","DFG","LGQGAFG")}
    coherent=[(h,d) for h in by_name["HRD"] for d in by_name["DFG"] if 10<=d-h<=80]
    if not coherent:return False,[],{"VAIK":-1,"HRD":-1,"DFG":-1,"LGQGAFG":-1}
    hrd,dfg=min(coherent,key=lambda pair:abs((pair[1]-pair[0])-25))
    vaiks=[value for value in by_name["VAIK"] if value<hrd]
    gly=[value for value in by_name["LGQGAFG"] if value<hrd]
    vaik=vaiks[-1] if vaiks else -1;gly_pos=gly[-1] if gly else -1;length=len(seq)
    safe=lambda begin,end:(max(0,begin),min(length,end))
    regions=[]
    def add(name,begin,end):
        begin,end=safe(begin,end)
        if end>begin:regions.append({"region":name,"start":begin,"end_exclusive":end})
    if gly_pos>=0:add("P-loop",gly_pos,gly_pos+7)
    elif vaik>=0:add("P-loop estimated from VAIK",vaik-28,vaik-18)
    if vaik>=0:add("alphaC helix",vaik-18,vaik-5)
    else:add("alphaC helix estimated from HRD",hrd-135,hrd-115)
    add("Pre-DFG / beta5",dfg-30,dfg-8)
    middle=(hrd+dfg)//2;add("Hinge between HRD and DFG",middle-5,middle+5)
    add("Catalytic loop HRD",hrd-2,hrd+8);add("Activation loop",dfg,dfg+18)
    return True,regions,{"VAIK":vaik,"HRD":hrd,"DFG":dfg,"LGQGAFG":gly_pos}


def explain_selected_sample(context,sample_number=1,top_k=15,ig_steps=8,mask_top_k=8,
                            smoothgrad_samples=6,smoothgrad_noise=.10):
    rows=select_explanation_rows(context,2)
    if sample_number not in (1,2):raise ValueError("sample_number must be 1 or 2")
    row=rows[sample_number-1];graph,px,pm,did,tid,seq,start=_pair_inputs(context,row,view=1)
    model=context.model;model.eval();length=len(seq);stem=f"sample_{sample_number}"

    # Integrated gradients with a protein-mean baseline.
    baseline=px.mean(1,keepdim=True).expand_as(px);integrated=torch.zeros_like(px)
    for alpha in torch.linspace(1/ig_steps,1,ig_steps,device=context.device):
        x=(baseline+alpha*(px-baseline)).detach().requires_grad_(True)
        output,_=model([graph],x,pm,did,tid)
        grad=torch.autograd.grad(_original_prediction(context,output).sum(),x)[0]
        integrated+=grad.detach()/ig_steps
    ig=_unit_scale(((px-baseline)*integrated).norm(dim=-1)[0].detach().cpu().numpy())

    # SmoothGrad gradient×input stability estimate.
    generator=torch.Generator(device=context.device).manual_seed(42+sample_number)
    sigma=float(px.std())*smoothgrad_noise;smooth=torch.zeros(length,device=context.device)
    for _ in range(smoothgrad_samples):
        noise=torch.randn(px.shape,generator=generator,device=px.device,dtype=px.dtype)*sigma
        x=(px+noise).detach().requires_grad_(True);output,_=model([graph],x,pm,did,tid)
        grad=torch.autograd.grad(_original_prediction(context,output).sum(),x)[0]
        smooth+=(grad*x).abs().sum(-1)[0].detach()/smoothgrad_samples
    smoothgrad=_unit_scale(smooth.cpu().numpy());stabilized=_unit_scale(.75*ig+.25*smoothgrad)

    with torch.inference_mode():raw,info=model([graph],px,pm,did,tid)
    prediction=float(_original_prediction(context,raw)[0]);gates=_unit_scale(
        info["gates"][0,:length].float().cpu().numpy())

    # Gradient×input and causal masking for every drug atom.
    grad_graph=graph.clone();grad_graph.x=grad_graph.x.detach().to(context.device).requires_grad_(True)
    output,_=model([grad_graph],px,pm,did,tid);model.zero_grad(set_to_none=True)
    _original_prediction(context,output).sum().backward()
    atom_gradient=_unit_scale((grad_graph.x.grad*grad_graph.x).sum(-1).abs().detach().cpu().numpy())
    atom_masking=[]
    for atom_index in range(graph.x.size(0)):
        masked_graph=graph.clone();masked_graph.x=masked_graph.x.clone();masked_graph.x[atom_index]=0
        with torch.inference_mode():masked_output=model([masked_graph],px,pm,did,tid)[0]
        atom_masking.append(abs(prediction-float(_original_prediction(context,masked_output)[0])))
    atom_masking=_unit_scale(atom_masking);atom_fused=_unit_scale((atom_gradient+2*atom_masking)/3)

    top_res=np.argsort(stabilized)[::-1][:top_k];top_gate=np.argsort(gates)[::-1][:top_k]
    top_atoms=np.argsort(atom_fused)[::-1][:top_k];neutral=px.mean(1,keepdim=True)
    def residue_deltas(indices):
        values=[]
        for index in indices:
            masked=px.clone();masked[0,index]=neutral[0,0]
            with torch.inference_mode():value=model([graph],masked,pm,did,tid)[0]
            values.append(abs(prediction-float(_original_prediction(context,value)[0])))
        return values
    important_indices=[int(value) for value in top_res[:mask_top_k]]
    top_deltas=residue_deltas(important_indices)
    rng=np.random.default_rng(42+sample_number);candidates=np.setdiff1d(np.arange(length),important_indices)
    random_indices=rng.choice(candidates,size=min(mask_top_k,len(candidates)),replace=False).tolist()
    random_deltas=residue_deltas(random_indices)
    top_mean=float(np.mean(top_deltas)) if top_deltas else 0.;random_mean=float(np.mean(random_deltas)) if random_deltas else 0.
    causal_ratio=top_mean/max(random_mean,1e-9)

    # First drug→protein cross-attention layer, matching the trained path.
    with torch.inference_mode():
        dx,dm=model.drug([graph]);projected=model.protein(px.float())
        valid=(~dm).float().unsqueeze(-1);summary=(dx*valid).sum(1)/valid.sum(1).clamp_min(1)
        projected,_=model.gate(projected,summary,pm);projected=model.local(projected,pm)
        _,attention=model.cross[0].d2p(dx,projected,projected,key_padding_mask=pm,
            need_weights=True,average_attn_weights=True)
    attention_matrix=attention[0,:,:length].float().cpu().numpy()
    cross=_unit_scale(attention_matrix.mean(0));top_cross=np.argsort(cross)[::-1][:top_k]
    flat_order=np.argsort(attention_matrix.ravel())[::-1][:min(50,attention_matrix.size)]
    pair_table=[];mol=Chem.MolFromSmiles(row.Drug)
    for flat in flat_order:
        atom_index,residue_index=np.unravel_index(flat,attention_matrix.shape)
        pair_table.append({"atom_index":int(atom_index),
            "atom_element":mol.GetAtomWithIdx(int(atom_index)).GetSymbol(),
            "residue_position_1_based":int(start+residue_index+1),"amino_acid":seq[residue_index],
            "attention":float(attention_matrix[atom_index,residue_index])})

    # Motifs and anchored regions are reported only for a coherent HRD→DFG kinase domain.
    motif_defs={"LGQGAFG":["LGQGAFG"],"VAIK":["VAIKEL","VAIK","VAVK"],
                "HRD":["HRDLAARN","HRD","HCD","HGD"],
                "DFG":["DFGLAKL","DFGLAK","DFG","DYG","DLG"]}
    motifs=_find_all(seq,motif_defs);is_kinase,regions,anchors=_kinase_regions(seq,motifs)
    top_sets={"attribution":set(map(int,top_res)),"gate":set(map(int,top_gate)),
              "cross_attention":set(map(int,top_cross))}
    motif_report=[];motif_membership=[[] for _ in range(length)]
    for motif in motifs:
        positions=set(range(motif["start"],motif["end"]+1))
        for position in positions:motif_membership[position].append(motif["name"])
        motif_report.append({**motif,"original_start_1_based":start+motif["start"]+1,
            "top_attribution_overlap":sorted(positions&top_sets["attribution"]),
            "top_gate_overlap":sorted(positions&top_sets["gate"]),
            "top_cross_attention_overlap":sorted(positions&top_sets["cross_attention"])})
    region_table=[]
    if is_kinase:
        for region in regions:
            begin,end=region["start"],region["end_exclusive"]
            region_table.append({**region,"original_start_1_based":start+begin+1,
                "original_end_1_based":start+end,"mean_attribution":float(np.mean(stabilized[begin:end])),
                "mean_gate":float(np.mean(gates[begin:end])),"mean_cross_attention":float(np.mean(cross[begin:end]))})

    def jaccard(left,right):
        union=left|right;return len(left&right)/len(union) if union else 0.
    agreement={"attribution_gate_pearson":_safe_corr(stabilized,gates),
        "attribution_cross_attention_pearson":_safe_corr(stabilized,cross),
        "gate_cross_attention_pearson":_safe_corr(gates,cross),
        "top_attribution_gate_jaccard":jaccard(top_sets["attribution"],top_sets["gate"]),
        "top_attribution_cross_attention_jaccard":jaccard(top_sets["attribution"],top_sets["cross_attention"]),
        "top_gate_cross_attention_jaccard":jaccard(top_sets["gate"],top_sets["cross_attention"])}

    groups=[]
    for name,smarts in FUNCTIONAL_GROUPS.items():
        pattern=Chem.MolFromSmarts(smarts)
        for match in mol.GetSubstructMatches(pattern):
            groups.append({"group":name,"atoms":list(match),"score":float(np.mean(atom_fused[list(match)]))})
    groups=sorted(groups,key=lambda item:-item["score"])[:10]
    top_delta_map=dict(zip(important_indices,top_deltas))
    residues=[{"window_index_zero_based":i,"position_1_based":start+i+1,"amino_acid":seq[i],
        "integrated_gradients":float(ig[i]),"smoothgrad":float(smoothgrad[i]),
        "stabilized_attribution":float(stabilized[i]),"gate":float(gates[i]),
        "cross_attention":float(cross[i]),"motifs":";".join(motif_membership[i]),
        "top_attribution":i in top_sets["attribution"],"top_gate":i in top_sets["gate"],
        "top_cross_attention":i in top_sets["cross_attention"],
        "mask_delta_pKd":float(top_delta_map[i]) if i in top_delta_map else None} for i in range(length)]
    atoms=[{"atom_index":i,"element":mol.GetAtomWithIdx(i).GetSymbol(),
        "gradient_score":float(atom_gradient[i]),"masking_score":float(atom_masking[i]),
        "fused_score":float(atom_fused[i]),"top_atom":i in set(map(int,top_atoms))}
        for i in range(mol.GetNumAtoms())]
    masking={"top_indices_original_1_based":[start+i+1 for i in important_indices],
        "top_deltas_pKd":top_deltas,"random_indices_original_1_based":[start+i+1 for i in random_indices],
        "random_deltas_pKd":random_deltas,"top_mean_delta_pKd":top_mean,
        "random_mean_delta_pKd":random_mean,"causal_ratio":causal_ratio}
    payload={"case":context.case_name,"sample":sample_number,"pair_key":row.pair_key,
        "true_pKd":float(row.Y),"predicted_pKd":prediction,"window_start_zero_based":start,
        "window_length":length,"attribution":"0.75 integrated gradients + 0.25 SmoothGrad",
        "agreement":agreement,"causal_residue_masking":masking,"coherent_kinase_domain":is_kinase,
        "kinase_anchors_window_zero_based":anchors,"motifs":motif_report,"kinase_regions":region_table,
        "top_residues":[residues[i] for i in top_res],"top_gate_residues":[residues[i] for i in top_gate],
        "top_cross_attention_residues":[residues[i] for i in top_cross],
        "top_atoms":[atoms[i] for i in top_atoms],"functional_groups":groups,
        "top_atom_residue_attention_pairs":pair_table}
    _json(context.output_dir/f"{stem}_explanation.json",payload)
    pd.DataFrame(residues).to_csv(context.output_dir/f"{stem}_residues.csv",index=False)
    pd.DataFrame(atoms).to_csv(context.output_dir/f"{stem}_atoms.csv",index=False)
    pd.DataFrame(pair_table).to_csv(context.output_dir/f"{stem}_attention_pairs.csv",index=False)
    pd.DataFrame(region_table).to_csv(context.output_dir/f"{stem}_kinase_regions.csv",index=False)

    positions=np.arange(length)+start+1;fig,axes=plt.subplots(3,1,figsize=(16,10),sharex=True)
    axes[0].plot(positions,ig,label="Integrated gradients",alpha=.75)
    axes[0].plot(positions,smoothgrad,label="SmoothGrad",alpha=.65)
    axes[0].plot(positions,stabilized,label="Stabilized 75/25",linewidth=1.8)
    axes[0].scatter(positions[top_res],stabilized[top_res],s=18,color="red");axes[0].legend(ncol=3)
    axes[1].plot(positions,gates,label="Residue gate",color="green")
    axes[1].scatter(positions[top_gate],gates[top_gate],s=18,color="orange");axes[1].legend()
    axes[2].plot(positions,cross,label="Mean drug→protein attention",color="purple")
    axes[2].scatter(positions[top_cross],cross[top_cross],s=18,color="black");axes[2].legend()
    for axis in axes:axis.grid(alpha=.25);axis.set_ylabel("normalized score")
    axes[2].set_xlabel("original protein position")
    fig.suptitle(f"{context.case_name} sample {sample_number}: true={row.Y:.3f}, predicted={prediction:.3f}")
    fig.tight_layout();fig.savefig(context.output_dir/f"{stem}_protein.png",dpi=160);plt.close(fig)
    fig,axis=plt.subplots(figsize=(16,5));image=axis.imshow(attention_matrix,aspect="auto",interpolation="nearest",cmap="viridis")
    axis.set_xlabel(f"protein window position (offset {start})");axis.set_ylabel("drug atom index")
    axis.set_title("Drug→protein cross-attention");fig.colorbar(image,ax=axis,label="attention")
    fig.tight_layout();fig.savefig(context.output_dir/f"{stem}_cross_attention.png",dpi=160);plt.close(fig)
    Draw.MolToFile(mol,str(context.output_dir/f"{stem}_drug.png"),size=(900,600),
        highlightAtoms=[int(i) for i in top_atoms[:min(10,len(top_atoms))]])

    print(f"Sample {sample_number}: true pKd={row.Y:.4f}, predicted={prediction:.4f}, window={start+1}..{start+length}")
    print(f"Causal masking: top={top_mean:.5f}, random={random_mean:.5f}, ratio={causal_ratio:.2f}x")
    print("Agreement:",agreement)
    print("Coherent kinase domain:",is_kinase,"| Anchors:",anchors if is_kinase else "not applied")
    print("Top stabilized residues (position, AA, IG, SG, gate, attention):")
    for item in payload["top_residues"]:print({key:item[key] for key in
        ("position_1_based","amino_acid","integrated_gradients","smoothgrad","gate","cross_attention")})
    print("Saved enhanced explanation package:",context.output_dir)
    return payload
