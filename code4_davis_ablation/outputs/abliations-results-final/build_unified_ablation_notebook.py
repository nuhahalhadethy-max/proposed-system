"""Build the self-contained final DAVIS architectural-ablation notebook."""

from pathlib import Path
import nbformat

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "davis-unified-ablation-final.ipynb"


def code(source):
    return nbformat.v4.new_code_cell(source.strip())


def markdown(source):
    return nbformat.v4.new_markdown_cell(source.strip())


cells = [
markdown(r"""
# Final unified DAVIS architectural ablation study

This notebook trains three architectural baselines sequentially under the exact
finalized DAVIS data protocol:

1. **Concatenation:** DrugGCN vector concatenated with the ESM2 protein vector.
2. **Bilinear fusion:** learned bilinear fusion of the same two vectors.
3. **Bidirectional cross-attention:** token-level drug/protein cross-attention,
   mean pooling, and gated vector fusion.

Every baseline uses the same cleaned 25,772-row DAVIS matrix, kinase-aware
1024-residue windows, ESM2-t30 embeddings, DrugGCN x3 preprocessing, fixed seed
and fixed split. The split must be `20,617 / 2,577 / 2,578` with SHA-256
`b9f47da3e4b77ed999444c7416bfc1b086ce22b9429b05de97ea139c18aeb3f3`.

Only architecture changes. Identity/factor embeddings, Matrix x5, calibration,
residue gates, NCI/motif losses, sparse gates and explanation modules are absent.
The shared predictive objective retains MSE plus the finalized ranking and
correlation auxiliaries. Test labels remain sealed until all three validation-
selected checkpoints have been frozen.
"""),
code(r"""
# Imports, deterministic environment, and output contract
import os, sys, json, math, time, random, hashlib, warnings, gc
from pathlib import Path
from functools import lru_cache

required_packages = {
    "torch":"torch", "torch_geometric":"torch-geometric", "esm":"fair-esm",
    "rdkit":"rdkit", "sklearn":"scikit-learn", "scipy":"scipy",
    "pandas":"pandas", "matplotlib":"matplotlib", "tqdm":"tqdm"}
missing = [pip_name for module,pip_name in required_packages.items()
           if __import__("importlib").util.find_spec(module) is None]
if missing:
    raise RuntimeError("Missing packages in the selected kernel: " + ", ".join(missing))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_batch
from torch.utils.checkpoint import checkpoint as gradient_checkpoint
from rdkit import Chem, RDLogger
from tqdm.auto import tqdm
import esm

RDLogger.DisableLog("rdApp.error")
warnings.filterwarnings("ignore")

cwd = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in (cwd, cwd.parent)
                     if (p / "heret" / "DAVIS.csv").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not locate project root containing heret/DAVIS.csv")

ALLOW_OVERRIDES = os.environ.get("DAVIS_ABLATION_ALLOW_OVERRIDES", "0") == "1"
def cfg(name, default, cast):
    return cast(os.environ[name]) if ALLOW_OVERRIDES and name in os.environ else cast(default)

DATA_PATH = PROJECT_ROOT / "heret" / "DAVIS.csv"
OUTPUT_ROOT = Path(os.environ.get("DAVIS_ABLATION_OUTPUT_ROOT",
    PROJECT_ROOT / "abliations-results-final") if ALLOW_OVERRIDES
    else PROJECT_ROOT / "abliations-results-final").resolve()
RUNS_DIR = OUTPUT_ROOT / "runs"
TABLES_DIR = OUTPUT_ROOT / "tables"
PLOTS_DIR = OUTPUT_ROOT / "plots"
PROTEIN_CACHE_DIR = PROJECT_ROOT / "artifacts" / "protein_embeddings_esm2_t30"
TORCH_HOME = PROJECT_ROOT / "artifacts" / "torch"
for path in (OUTPUT_ROOT, RUNS_DIR, TABLES_DIR, PLOTS_DIR,
             PROTEIN_CACHE_DIR, TORCH_HOME):
    path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)

if (OUTPUT_ROOT / "FINAL_ABLATION_COMPLETE.json").exists():
    raise RuntimeError("This final ablation experiment is already complete; refusing to overwrite it")
if any(RUNS_DIR.iterdir()):
    raise RuntimeError(f"Ablation run directory is not empty: {RUNS_DIR}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try: torch.set_float32_matmul_precision("high")
except AttributeError: pass

SEED = cfg("DTI_SEED", 42, int)
MAX_PROTEIN_LEN = cfg("DTI_MAX_PROTEIN_LEN", 1024, int)
BATCH_SIZE = cfg("DTI_BATCH_SIZE", 16, int)
MAX_EPOCHS = cfg("DTI_ABLATION_EPOCHS", 45, int)
MIN_EPOCHS = min(cfg("DTI_ABLATION_MIN_EPOCHS", 24, int), MAX_EPOCHS)
PATIENCE = cfg("DTI_ABLATION_PATIENCE", 8, int)
LR = 5e-5
DROPOUT = 0.20
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = min(6, MAX_EPOCHS)
LAMBDA_RANK = 0.01
LAMBDA_CORR = 0.005

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed()
print("Device:", device)
print("Output root:", OUTPUT_ROOT)
print("Protocol: batch=16 lr=5e-5 dropout=0.2 wd=5e-4 warmup=6 seed=42")
"""),
code(r"""
# Finalized DAVIS loading, cleaning, windowing, ESM2 and DrugGCN preprocessing
EXPECTED_DATASET_ROWS = 25772
EXPECTED_SPLIT_SHA256 = "b9f47da3e4b77ed999444c7416bfc1b086ce22b9429b05de97ea139c18aeb3f3"
DATASET_SHA256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
required_columns = ["Drug_ID", "Drug", "Target_ID", "Target", "Y"]
df = pd.read_csv(DATA_PATH, usecols=required_columns)
if len(df) != EXPECTED_DATASET_ROWS:
    raise ValueError(f"Expected {EXPECTED_DATASET_ROWS:,} DAVIS rows; found {len(df):,}")
df = df.dropna(subset=["Drug", "Target", "Y"]).copy()
df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
df = df[np.isfinite(df["Y"]) & (df["Y"] > 0)].copy()
df["Y_nM"] = df["Y"]
df["Y"] = -np.log10(df["Y_nM"] / 1e9)
valid_aa = set("ACDEFGHIKLMNPQRSTVWY")

def clean_smiles(value):
    if not isinstance(value, str): return None
    molecule = Chem.MolFromSmiles(value)
    return Chem.MolToSmiles(molecule) if molecule else None

def clean_protein(sequence):
    if not isinstance(sequence, str): return None
    cleaned = "".join(character for character in sequence.upper() if character in valid_aa)
    return cleaned or None

def kinase_aware_window(sequence, max_len):
    if len(sequence) <= max_len: return sequence, 0
    h_positions = [i for motif in ("HRD","HCD","HGD")
                   for i in range(len(sequence)) if sequence.startswith(motif, i)]
    d_positions = [i for motif in ("DFG","DYG","DLG")
                   for i in range(len(sequence)) if sequence.startswith(motif, i)]
    k_positions = [i for motif in ("VAIK","VAVK")
                   for i in range(len(sequence)) if sequence.startswith(motif, i)]
    coherent = [(h,d) for h in h_positions for d in d_positions if 10 <= d-h <= 140]
    if coherent:
        h,d = min(coherent, key=lambda pair:abs((pair[1]-pair[0])-25)); center=(h+d)//2
    else:
        kd = [(k,d) for k in k_positions for d in d_positions if 30 <= d-k <= 180]
        if kd: center=sum(min(kd,key=lambda pair:abs((pair[1]-pair[0])-115)))//2
        elif d_positions: center=d_positions[-1]
        elif h_positions: center=h_positions[-1]
        else: center=len(sequence)//2
    start=max(0,min(center-max_len//2,len(sequence)-max_len))
    return sequence[start:start+max_len], start

df["Drug"] = df["Drug"].map(clean_smiles)
df["Target"] = df["Target"].map(clean_protein)
df = df.dropna(subset=["Drug","Target"]).copy()
df["TargetFullLength"] = df["Target"].str.len()
windows = df["Target"].map(lambda sequence:kinase_aware_window(sequence,MAX_PROTEIN_LEN))
df["Target"] = windows.map(lambda item:item[0])
df["TargetWindowStart"] = windows.map(lambda item:item[1]).astype(int)
if df.duplicated(["Drug_ID","Target_ID"]).any():
    raise ValueError("Unexpected duplicate DAVIS entity-ID pair")
if (df["Drug_ID"].nunique()!=68 or df["Target_ID"].nunique()!=379
        or df["Drug"].nunique()!=68 or len(df)!=EXPECTED_DATASET_ROWS):
    raise ValueError("Cleaning changed the complete DAVIS matrix dimensions")

max_rows = cfg("DTI_MAX_ROWS", 0, int)
if max_rows and max_rows < len(df):
    censored=np.isclose(df["Y"],5.0)
    strata=np.where(censored,0,pd.qcut(df.loc[~censored,"Y"],
        q=min(8,max(2,max_rows//50)),labels=False,duplicates="drop").reindex(
            df.index).fillna(-1)+1)
    df,_=train_test_split(df,train_size=max_rows,random_state=SEED,stratify=strata)
    df=df.reset_index(drop=True)
    print("ISOLATED SMOKE SUBSET:",len(df))

ESM_DIM=640; ESM_REPR_LAYER=30
esm_model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
esm_model=esm_model.to(device).eval()
for parameter in esm_model.parameters(): parameter.requires_grad=False
batch_converter=alphabet.get_batch_converter()

def sequence_hash(sequence):
    return hashlib.sha256(("esm2_t30_layer30_ln_v1:"+sequence).encode()).hexdigest()

def compute_protein_embedding(sequence,size=512,stride=256):
    protein_windows=[]; indices=[]
    for start in range(0,max(1,len(sequence)-size+1),stride):
        protein_windows.append(sequence[start:start+size]); indices.append(start)
    if len(sequence)>size and (len(sequence)-size)%stride!=0:
        protein_windows.append(sequence[-size:]); indices.append(len(sequence)-size)
    if not protein_windows: protein_windows=[sequence]; indices=[0]
    _,_,tokens=batch_converter([("p",window) for window in protein_windows])
    with torch.no_grad():
        representations=esm_model(tokens.to(device),repr_layers=[ESM_REPR_LAYER])[
            "representations"][ESM_REPR_LAYER][:,1:-1,:]
    embedding=torch.zeros((len(sequence),representations.size(-1)),device=device)
    counts=torch.zeros(len(sequence),device=device)
    for index,start in enumerate(indices):
        length=min(representations[index].size(0),len(sequence)-start)
        embedding[start:start+length]+=representations[index][:length]
        counts[start:start+length]+=1
    embedding=embedding/counts.clamp(min=1e-6).unsqueeze(-1)
    return F.layer_norm(embedding,[embedding.size(-1)],eps=1e-5).cpu()

protein_paths={}
for sequence in tqdm(df["Target"].unique(),desc="ESM2 protein cache"):
    path=PROTEIN_CACHE_DIR/f"{sequence_hash(sequence)}.pt"
    protein_paths[sequence]=path
    if not path.exists(): torch.save(compute_protein_embedding(sequence),path)

@lru_cache(maxsize=cfg("PROTEIN_CACHE_SIZE",512,int))
def load_protein_embedding(sequence):
    return torch.load(protein_paths[sequence],map_location="cpu",weights_only=True).half()

del esm_model
gc.collect(); torch.cuda.empty_cache()

def one_hot(value,allowed): return [int(value==item) for item in allowed]
def atom_features(atom):
    features=[]
    features+=one_hot(atom.GetAtomicNum(),[1,6,7,8,9,15,16,17,35,53])
    features+=one_hot(atom.GetDegree(),[0,1,2,3,4,5])
    features+=one_hot(atom.GetTotalNumHs(),[0,1,2,3,4])
    features+=one_hot(atom.GetHybridization(),[
        Chem.rdchem.HybridizationType.SP,Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3])
    features += [atom.GetFormalCharge(),int(atom.GetIsAromatic()),int(atom.IsInRing())]
    return features

ATOM_DIM=27
def smiles_to_graph(smiles):
    molecule=Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms()==0: return None
    x=torch.tensor([atom_features(atom) for atom in molecule.GetAtoms()],dtype=torch.float)
    maximum=x.abs().max(0,keepdim=True)[0]; maximum[maximum==0]=1; x=x/maximum
    edges=[]
    for bond in molecule.GetBonds():
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx(); edges += [[i,j],[j,i]]
    if not edges: return None
    return Data(x=x,edge_index=torch.tensor(edges,dtype=torch.long).t().contiguous())

drug_graph_cache={}
for smiles in tqdm(df["Drug"].unique(),desc="Drug graphs"):
    graph=smiles_to_graph(smiles)
    if graph is not None: drug_graph_cache[smiles]=graph

def affinity_strata(frame,bins=9):
    bins=min(bins,max(2,len(frame)//20)); values=frame["Y"]
    result=pd.Series(0,index=frame.index,dtype=int); uncensored=~np.isclose(values,5.0)
    if uncensored.sum()>=bins:
        result.loc[uncensored]=(pd.qcut(values.loc[uncensored],q=bins,
            labels=False,duplicates="drop").astype(int)+1)
    return result

strata=affinity_strata(df)
train_df,temp_df=train_test_split(df,test_size=0.20,random_state=SEED,stratify=strata)
valid_df,test_df=train_test_split(temp_df,test_size=0.50,random_state=SEED,
                                  stratify=affinity_strata(temp_df))
SPLIT_SHA256=hashlib.sha256(json.dumps({
    "train":sorted(int(i) for i in train_df.index),
    "valid":sorted(int(i) for i in valid_df.index),
    "test":sorted(int(i) for i in test_df.index)},
    separators=(",",":"),sort_keys=True).encode()).hexdigest()
if max_rows==0:
    if (len(train_df),len(valid_df),len(test_df))!=(20617,2577,2578):
        raise RuntimeError("DAVIS split sizes changed")
    if SPLIT_SHA256!=EXPECTED_SPLIT_SHA256:
        raise RuntimeError(f"DAVIS split hash changed: {SPLIT_SHA256}")
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")
print("Split SHA-256:",SPLIT_SHA256)
"""),
code(r"""
# Shared datasets, batching, and the three preserved baseline architectures
class DTIDataset(Dataset):
    def __init__(self,frame):
        self.df=frame[frame["Drug"].isin(drug_graph_cache)].reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self,index):
        row=self.df.iloc[index]
        return (drug_graph_cache[row["Drug"]],load_protein_embedding(row["Target"]),
                torch.tensor([row["Y"]],dtype=torch.float))

def pad_protein(embeddings):
    maximum=max(item.size(0) for item in embeddings); padded=[]; masks=[]
    for embedding in embeddings:
        amount=maximum-embedding.size(0)
        padded.append(F.pad(embedding,(0,0,0,amount)))
        masks.append([0]*embedding.size(0)+[1]*amount)
    return torch.stack(padded),torch.tensor(masks,dtype=torch.bool)

def collate_fn(batch):
    graphs,proteins,labels=zip(*batch); px,pm=pad_protein(proteins)
    return list(graphs),list(proteins),torch.stack(labels),px,pm

class LengthBucketBatchSampler:
    def __init__(self,dataset,batch_size,seed=42,bucket_multiplier=32):
        self.dataset=dataset; self.batch_size=batch_size; self.seed=seed; self.epoch=0
        self.bucket_size=batch_size*bucket_multiplier
        self.lengths=dataset.df["Target"].str.len().to_numpy()
    def __len__(self): return math.ceil(len(self.dataset)/self.batch_size)
    def __iter__(self):
        rng=np.random.default_rng(self.seed+self.epoch)
        order=np.argsort(self.lengths,kind="stable"); batches=[]
        for start in range(0,len(order),self.bucket_size):
            bucket=order[start:start+self.bucket_size].copy(); rng.shuffle(bucket)
            batches.extend(bucket[i:i+self.batch_size].tolist()
                           for i in range(0,len(bucket),self.batch_size))
        rng.shuffle(batches); self.epoch+=1; yield from batches

train_dataset=DTIDataset(train_df); valid_dataset=DTIDataset(valid_df); test_dataset=DTIDataset(test_df)
valid_loader=DataLoader(valid_dataset,batch_size=BATCH_SIZE,shuffle=False,
    collate_fn=collate_fn,num_workers=0,pin_memory=(device.type=="cuda"))
test_loader=DataLoader(test_dataset,batch_size=BATCH_SIZE,shuffle=False,
    collate_fn=collate_fn,num_workers=0,pin_memory=(device.type=="cuda"))
def make_train_loader():
    return DataLoader(train_dataset,
        batch_sampler=LengthBucketBatchSampler(train_dataset,BATCH_SIZE,seed=SEED),
        collate_fn=collate_fn,num_workers=0,pin_memory=(device.type=="cuda"))

HIDDEN=384; HEADS=8; N_GCN=3; N_CROSS=2
def masked_mean(tokens,padding_mask):
    valid=(~padding_mask).unsqueeze(-1).to(tokens.dtype)
    return (tokens*valid).sum(1)/valid.sum(1).clamp(min=1.0)

class DrugGCN(nn.Module):
    def __init__(self,dropout=DROPOUT):
        super().__init__(); self.in_proj=nn.Linear(ATOM_DIM,HIDDEN)
        self.convs=nn.ModuleList([GCNConv(HIDDEN,HIDDEN) for _ in range(N_GCN)])
        self.norms=nn.ModuleList([nn.LayerNorm(HIDDEN) for _ in range(N_GCN)])
        self.drop=nn.Dropout(dropout)
    def forward(self,graphs):
        batch=Batch.from_data_list(graphs).to(next(self.parameters()).device)
        hidden=self.in_proj(batch.x)
        for convolution,norm in zip(self.convs,self.norms):
            update=self.drop(F.gelu(convolution(hidden,batch.edge_index)))
            hidden=norm(update+hidden)
        dense,valid=to_dense_batch(hidden,batch.batch)
        return dense,~valid

class RegressionHead(nn.Module):
    def __init__(self,input_dim,dropout=DROPOUT):
        super().__init__(); self.net=nn.Sequential(
            nn.Linear(input_dim,512),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(512,256),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(256,128),nn.GELU(),nn.Dropout(max(0.12,dropout*0.75)),
            nn.Linear(128,1))
    @property
    def output_layer(self): return self.net[-1]
    def forward(self,x): return self.net(x)

class ConcatenationBaseline(nn.Module):
    architecture_name="Concatenation Drug Vector + Protein Vector"
    def __init__(self):
        super().__init__(); self.drug=DrugGCN(); self.protein_projection=nn.Linear(ESM_DIM,HIDDEN)
        self.head=RegressionHead(HIDDEN*2)
    def forward(self,graphs,px,pm):
        drug_tokens,drug_mask=self.drug(graphs)
        drug_vector=masked_mean(drug_tokens,drug_mask)
        protein_vector=masked_mean(self.protein_projection(px),pm)
        return self.head(torch.cat([drug_vector,protein_vector],dim=-1))

class BilinearBaseline(nn.Module):
    architecture_name="Bilinear Drug-Protein Fusion"
    def __init__(self):
        super().__init__(); self.drug=DrugGCN(); self.protein_projection=nn.Linear(ESM_DIM,HIDDEN)
        self.bilinear=nn.Bilinear(HIDDEN,HIDDEN,HIDDEN); self.head=RegressionHead(HIDDEN)
    def forward(self,graphs,px,pm):
        drug_tokens,drug_mask=self.drug(graphs)
        drug_vector=masked_mean(drug_tokens,drug_mask)
        protein_vector=masked_mean(self.protein_projection(px),pm)
        return self.head(self.bilinear(drug_vector,protein_vector))

class BidirectionalCrossAttentionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.drug_to_protein=nn.MultiheadAttention(HIDDEN,HEADS,batch_first=True,dropout=DROPOUT)
        self.protein_to_drug=nn.MultiheadAttention(HIDDEN,HEADS,batch_first=True,dropout=DROPOUT)
        self.drug_norm1=nn.LayerNorm(HIDDEN); self.drug_norm2=nn.LayerNorm(HIDDEN)
        self.protein_norm1=nn.LayerNorm(HIDDEN); self.protein_norm2=nn.LayerNorm(HIDDEN)
        self.drug_ffn=nn.Sequential(nn.Linear(HIDDEN,HIDDEN*2),nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(HIDDEN*2,HIDDEN))
        self.protein_ffn=nn.Sequential(nn.Linear(HIDDEN,HIDDEN*2),nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(HIDDEN*2,HIDDEN))
    def forward(self,drug,protein,drug_mask,protein_mask):
        drug_update=self.drug_to_protein(drug,protein,protein,key_padding_mask=protein_mask,need_weights=False)[0]
        drug=self.drug_norm1(drug+drug_update); drug=self.drug_norm2(drug+self.drug_ffn(drug))
        protein_update=self.protein_to_drug(protein,drug,drug,key_padding_mask=drug_mask,need_weights=False)[0]
        protein=self.protein_norm1(protein+protein_update)
        protein=self.protein_norm2(protein+self.protein_ffn(protein))
        return drug,protein

class GatedFusion(nn.Module):
    def __init__(self):
        super().__init__(); self.gate=nn.Sequential(nn.Linear(HIDDEN*2,HIDDEN),nn.Sigmoid())
    def forward(self,drug,protein):
        gate=self.gate(torch.cat([drug,protein],dim=-1)); return gate*drug+(1-gate)*protein

class BidirectionalCrossAttentionBaseline(nn.Module):
    architecture_name="Bidirectional Cross-Attention Baseline"
    def __init__(self):
        super().__init__(); self.drug=DrugGCN(); self.protein_projection=nn.Linear(ESM_DIM,HIDDEN)
        self.cross_layers=nn.ModuleList([BidirectionalCrossAttentionLayer() for _ in range(N_CROSS)])
        self.fusion=GatedFusion(); self.head=RegressionHead(HIDDEN)
    def forward(self,graphs,px,pm):
        drug,drug_mask=self.drug(graphs); protein=self.protein_projection(px)
        for layer in self.cross_layers:
            if self.training:
                drug,protein=gradient_checkpoint(
                    layer,drug,protein,drug_mask,pm,use_reentrant=False)
            else:
                drug,protein=layer(drug,protein,drug_mask,pm)
        return self.head(self.fusion(masked_mean(drug,drug_mask),masked_mean(protein,pm)))

MODEL_SPECS=[
    ("concatenation",ConcatenationBaseline),
    ("bilinear",BilinearBaseline),
    ("bidirectional_cross_attention",BidirectionalCrossAttentionBaseline)]
print("Architectures:",[model_class.architecture_name for _,model_class in MODEL_SPECS])
print("Identity/factor embeddings: DISABLED")
print("Gate/NCI/motif/explanation modules: ABSENT")
"""),
code(r"""
# Validation-only metrics, checkpointing, early stopping and history exports
def concordance_index(labels,predictions):
    labels=np.asarray(labels); predictions=np.asarray(predictions)
    if len(labels)<2: return 0.0
    values=np.unique(predictions); ranks=np.searchsorted(values,predictions)+1
    order=np.argsort(labels,kind="mergesort"); tree=np.zeros(len(values)+1,dtype=np.int64)
    def query(index):
        result=0
        while index>0: result+=tree[index]; index-=index&-index
        return result
    def add(index):
        while index<len(tree): tree[index]+=1; index+=index&-index
    concordant=0.0; comparable=0; previous=0; start=0
    while start<len(order):
        end=start+1
        while end<len(order) and labels[order[end]]==labels[order[start]]: end+=1
        for position in range(start,end):
            rank=int(ranks[order[position]]); less=query(rank-1)
            concordant+=less+0.5*(query(rank)-less); comparable+=previous
        for position in range(start,end): add(int(ranks[order[position]]))
        previous+=end-start; start=end
    return concordant/comparable if comparable else 0.0

def calculate_metrics(predictions,labels):
    predictions=np.asarray(predictions,dtype=np.float64); labels=np.asarray(labels,dtype=np.float64)
    mse=float(np.mean((predictions-labels)**2))
    correlation=0.0 if np.std(predictions)<=1e-8 else float(pearsonr(predictions,labels)[0])
    if not np.isfinite(correlation): correlation=0.0
    return {"rmse":math.sqrt(mse),"mse":mse,
            "ci":float(concordance_index(labels,predictions)),"pearson":correlation}

def pairwise_ranking_loss(prediction,target,min_gap=0.10,temperature=0.25):
    true_delta=target[:,None]-target[None,:]; pred_delta=prediction[:,None]-prediction[None,:]
    mask=torch.triu(torch.ones_like(true_delta,dtype=torch.bool),diagonal=1)
    mask &= true_delta.abs()>=min_gap
    if not mask.any(): return prediction.new_tensor(0.0)
    return F.softplus(-true_delta[mask].sign()*pred_delta[mask]/temperature).mean()

def correlation_loss(prediction,target):
    prediction=prediction.float()-prediction.float().mean()
    target=target.float()-target.float().mean(); denominator=prediction.norm()*target.norm()
    if denominator<=1e-8: return prediction.new_tensor(0.0)
    return 1.0-(prediction*target).sum()/denominator

def predict(model,loader):
    model.eval(); predictions=[]; labels=[]
    with torch.inference_mode(),torch.amp.autocast(
            "cuda",enabled=(device.type=="cuda"),dtype=torch.float16):
        for graphs,proteins,target,px,pm in loader:
            output=model(graphs,px.to(device,dtype=torch.float32),pm.to(device)).squeeze(-1)
            predictions.extend(output.float().cpu().numpy())
            labels.extend(target.squeeze(-1).float().cpu().numpy())
    predictions=np.asarray(predictions); labels=np.asarray(labels)
    return predictions,labels,calculate_metrics(predictions,labels)

def build_model_optimizer(model_class):
    set_seed(); model=model_class().to(device)
    nn.init.zeros_(model.head.output_layer.weight)
    nn.init.constant_(model.head.output_layer.bias,float(train_df["Y"].mean()))
    decay=[]; no_decay=[]
    for name,parameter in model.named_parameters():
        (no_decay if parameter.ndim<2 or name.endswith("bias") else decay).append(parameter)
    optimizer=torch.optim.AdamW([
        {"params":decay,"weight_decay":WEIGHT_DECAY},
        {"params":no_decay,"weight_decay":0.0}],lr=LR,fused=(device.type=="cuda"))
    def schedule(epoch):
        if epoch<WARMUP_EPOCHS: return (epoch+1)/max(1,WARMUP_EPOCHS)
        progress=(epoch-WARMUP_EPOCHS)/max(1,MAX_EPOCHS-WARMUP_EPOCHS)
        return 0.02+0.98*0.5*(1+math.cos(math.pi*progress))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    scaler=torch.amp.GradScaler("cuda",enabled=(device.type=="cuda"))
    return model,optimizer,scheduler,scaler

def save_curves(history,output_path,title):
    epoch_axis=np.arange(1,len(history["train_rmse"])+1)
    figure,axes=plt.subplots(2,2,figsize=(13,9))
    axes[0,0].plot(epoch_axis,history["train_rmse"],label="Train")
    axes[0,0].plot(epoch_axis,history["valid_rmse"],label="Validation")
    axes[0,0].set_title("RMSE"); axes[0,0].legend()
    axes[0,1].plot(epoch_axis,history["valid_ci"]); axes[0,1].set_title("Validation CI")
    axes[1,0].plot(epoch_axis,history["valid_pearson"]); axes[1,0].set_title("Validation Pearson")
    axes[1,1].plot(epoch_axis,history["generalization_gap"]); axes[1,1].set_title("Train-validation gap")
    for axis in axes.flat: axis.grid(alpha=.3); axis.set_xlabel("Epoch")
    figure.suptitle(title); figure.tight_layout()
    figure.savefig(output_path,dpi=160,bbox_inches="tight"); plt.close(figure)

def train_baseline(slug,model_class):
    output_dir=RUNS_DIR/slug; output_dir.mkdir(parents=True,exist_ok=False)
    model,optimizer,scheduler,scaler=build_model_optimizer(model_class)
    parameter_count=sum(parameter.numel() for parameter in model.parameters())
    history={key:[] for key in ("train_rmse","valid_rmse","valid_mse","valid_ci",
                                "valid_pearson","generalization_gap","lr","seconds")}
    best={"rmse":float("inf"),"ci":-float("inf"),"pearson":-float("inf")}
    best_epochs={"rmse":0,"ci":0,"pearson":0}; best_train_rmse=None; stale=0
    checkpoints={metric:output_dir/f"best_validation_{metric}.pt"
                 for metric in ("rmse","ci","pearson")}
    training_start=time.time(); train_loader=make_train_loader()
    with open(output_dir/"run_manifest.json","w",encoding="utf-8") as handle:
        json.dump({"architecture":model_class.architecture_name,"seed":SEED,
            "split_sha256":SPLIT_SHA256,"dataset_sha256":DATASET_SHA256,
            "batch_size":BATCH_SIZE,"lr":LR,"dropout":DROPOUT,
            "weight_decay":WEIGHT_DECAY,"warmup_epochs":WARMUP_EPOCHS,
            "minimum_epochs":MIN_EPOCHS,"maximum_epochs":MAX_EPOCHS,
            "patience":PATIENCE,"identity_factor_embeddings":False,
            "matrix_x5":False,"gate_nci_motif_explanation_modules":False},handle,indent=2)
    for epoch in range(MAX_EPOCHS):
        epoch_start=time.time(); model.train(); squared_error=0.0; count=0
        for graphs,proteins,target,px,pm in train_loader:
            target=target.to(device).float().squeeze(-1); optimizer.zero_grad()
            with torch.amp.autocast("cuda",enabled=(device.type=="cuda"),dtype=torch.float16):
                output=model(graphs,px.to(device,dtype=torch.float32),pm.to(device)).squeeze(-1)
                prediction_loss=F.mse_loss(output,target)
                loss=(prediction_loss+LAMBDA_RANK*pairwise_ranking_loss(output,target)
                      +LAMBDA_CORR*correlation_loss(output,target))
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(optimizer); scaler.update()
            batch_count=len(target); squared_error+=prediction_loss.item()*batch_count; count+=batch_count
        train_rmse=math.sqrt(squared_error/count)
        _,_,valid_metrics=predict(model,valid_loader)
        scheduler.step(); epoch_seconds=time.time()-epoch_start
        gap=max(0.0,valid_metrics["rmse"]-train_rmse)
        for key,value in (("train_rmse",train_rmse),("valid_rmse",valid_metrics["rmse"]),
            ("valid_mse",valid_metrics["mse"]),("valid_ci",valid_metrics["ci"]),
            ("valid_pearson",valid_metrics["pearson"]),("generalization_gap",gap),
            ("lr",optimizer.param_groups[0]["lr"]),("seconds",epoch_seconds)):
            history[key].append(float(value))
        improved=valid_metrics["rmse"]<best["rmse"]-1e-4
        if improved:
            best["rmse"]=valid_metrics["rmse"]; best_epochs["rmse"]=epoch+1
            best_train_rmse=train_rmse; stale=0
            torch.save(model.state_dict(),checkpoints["rmse"])
        else: stale+=1
        if valid_metrics["ci"]>best["ci"]:
            best["ci"]=valid_metrics["ci"]; best_epochs["ci"]=epoch+1
            torch.save(model.state_dict(),checkpoints["ci"])
        if valid_metrics["pearson"]>best["pearson"]:
            best["pearson"]=valid_metrics["pearson"]; best_epochs["pearson"]=epoch+1
            torch.save(model.state_dict(),checkpoints["pearson"])
        with open(output_dir/"training_progress.jsonl","a",encoding="utf-8") as handle:
            handle.write(json.dumps({"epoch":epoch+1,"train_rmse":train_rmse,
                **valid_metrics,"generalization_gap":gap,"seconds":epoch_seconds})+"\n")
        print(f"{slug} ep{epoch+1:03d} train={train_rmse:.4f} "
              f"val={valid_metrics['rmse']:.4f} CI={valid_metrics['ci']:.4f} "
              f"r={valid_metrics['pearson']:.4f}{' *BEST' if improved else ''}")
        if epoch+1>=MIN_EPOCHS and stale>=PATIENCE:
            print(f"Early stopping {slug}: {PATIENCE} stale epochs"); break
    training_seconds=time.time()-training_start
    model.load_state_dict(torch.load(checkpoints["rmse"],map_location=device,weights_only=True))
    _,_,best_validation=predict(model,valid_loader)
    result={"slug":slug,"architecture":model_class.architecture_name,
        "best_epoch":best_epochs["rmse"],"best_epochs":best_epochs,
        "epochs_completed":len(history["train_rmse"]),
        "training_seconds":float(training_seconds),"parameter_count":int(parameter_count),
        "train_rmse_at_best_epoch":float(best_train_rmse),
        "train_validation_gap":float(max(0,best_validation["rmse"]-best_train_rmse)),
        "validation":best_validation,"checkpoint":str(checkpoints["rmse"]),
        "checkpoints":{key:str(value) for key,value in checkpoints.items()}}
    (output_dir/"training_history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    (output_dir/"validation_result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    save_curves(history,output_dir/"training_curves.png",model_class.architecture_name)
    del model,optimizer,scheduler,scaler,train_loader
    gc.collect(); torch.cuda.empty_cache()
    return result
"""),
markdown(r"""
## Sequential fresh training

This cell trains all three baselines before the test loader is evaluated. Each
model starts from the same seed and uses its own validation-RMSE early stopping
and checkpoint. No checkpoint, optimizer state, or test metric is shared.
"""),
code(r"""
validation_results=[]
for slug,model_class in MODEL_SPECS:
    print("\n"+"="*88)
    print("FRESH BASELINE:",model_class.architecture_name)
    print("="*88)
    validation_results.append(train_baseline(slug,model_class))

(OUTPUT_ROOT/"VALIDATION_SELECTION_COMPLETE.json").write_text(json.dumps({
    "test_labels_used_for_training_or_selection":False,
    "split_sha256":SPLIT_SHA256,
    "baselines":validation_results},indent=2),encoding="utf-8")
print("All three validation-selected checkpoints are frozen. Opening test stage next.")
"""),
code(r"""
# One final untouched-test stage after all checkpoints are frozen
all_results=[]
for (slug,model_class),validation_result in zip(MODEL_SPECS,validation_results):
    model=model_class().to(device)
    model.load_state_dict(torch.load(validation_result["checkpoint"],map_location=device,weights_only=True))
    predictions,labels,test_metrics=predict(model,test_loader)
    result={**validation_result,"test":test_metrics}
    all_results.append(result)
    pd.DataFrame({"label":labels,"prediction":predictions,
                  "residual":predictions-labels}).to_csv(
        RUNS_DIR/slug/"untouched_test_predictions.csv",index=False)
    (RUNS_DIR/slug/"final_result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(slug,"UNTOUCHED TEST",test_metrics)
    del model; gc.collect(); torch.cuda.empty_cache()

MAIN_REFERENCE={"architecture":"Standalone Neural Main DAVIS (reference)",
    "rmse":0.4215509639,"mse":0.1777052152,
    "ci":0.8828044708,"pearson":0.8669558104}

comparison_rows=[]
for result in all_results:
    comparison_rows.append({"model":result["architecture"],"role":"Ablation baseline",
        "parameter_count":result["parameter_count"],"best_epoch":result["best_epoch"],
        "epochs_completed":result["epochs_completed"],"training_seconds":result["training_seconds"],
        "train_validation_gap":result["train_validation_gap"],
        **{f"validation_{key}":value for key,value in result["validation"].items()},
        **{f"test_{key}":value for key,value in result["test"].items()}})
comparison_rows.append({"model":MAIN_REFERENCE["architecture"],"role":"Reference (standalone neural only)",
    "parameter_count":np.nan,"best_epoch":np.nan,"epochs_completed":np.nan,
    "training_seconds":np.nan,"train_validation_gap":np.nan,
    "validation_rmse":np.nan,"validation_mse":np.nan,"validation_ci":np.nan,
    "validation_pearson":np.nan,"test_rmse":MAIN_REFERENCE["rmse"],
    "test_mse":MAIN_REFERENCE["mse"],"test_ci":MAIN_REFERENCE["ci"],
    "test_pearson":MAIN_REFERENCE["pearson"]})
comparison=pd.DataFrame(comparison_rows)
comparison.to_csv(TABLES_DIR/"final_ablation_comparison.csv",index=False)

improvement_rows=[]
for result in all_results:
    baseline=result["test"]
    improvement_rows.append({"baseline":result["architecture"],
        "main_rmse_absolute_improvement":baseline["rmse"]-MAIN_REFERENCE["rmse"],
        "main_rmse_percentage_improvement":100*(baseline["rmse"]-MAIN_REFERENCE["rmse"])/baseline["rmse"],
        "main_mse_absolute_improvement":baseline["mse"]-MAIN_REFERENCE["mse"],
        "main_mse_percentage_improvement":100*(baseline["mse"]-MAIN_REFERENCE["mse"])/baseline["mse"],
        "main_ci_difference":MAIN_REFERENCE["ci"]-baseline["ci"],
        "main_pearson_difference":MAIN_REFERENCE["pearson"]-baseline["pearson"]})
improvements=pd.DataFrame(improvement_rows)
improvements.to_csv(TABLES_DIR/"main_vs_baselines_improvements.csv",index=False)

machine_report={"protocol":{"dataset":str(DATA_PATH),"dataset_sha256":DATASET_SHA256,
    "split_sizes":{"train":len(train_df),"validation":len(valid_df),"test":len(test_df)},
    "split_sha256":SPLIT_SHA256,"seed":SEED,"protein_limit":MAX_PROTEIN_LEN,
    "esm":"esm2_t30_150M_UR50D layer 30","drug_encoder":"DrugGCN x3",
    "batch_size":BATCH_SIZE,"lr":LR,"dropout":DROPOUT,"weight_decay":WEIGHT_DECAY,
    "warmup_epochs":WARMUP_EPOCHS,"test_labels_used_for_tuning":False,
    "matrix_x5":False,"identity_factor_embeddings":False},
    "baselines":all_results,"standalone_neural_main_reference":MAIN_REFERENCE,
    "main_improvements":improvement_rows}
(OUTPUT_ROOT/"ablation_results.json").write_text(json.dumps(machine_report,indent=2),encoding="utf-8")

figure,axis=plt.subplots(figsize=(16,5.5)); display_table=comparison.copy()
columns=["model","test_rmse","test_mse","test_ci","test_pearson"]
axis.axis("off"); table=axis.table(cellText=display_table[columns].round(5).values,
    colLabels=["Architecture","Test RMSE","Test MSE","Test CI","Test Pearson"],
    loc="center",cellLoc="center")
table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1,1.7)
for column in range(len(columns)):
    table[(0,column)].set_facecolor("#17365D"); table[(0,column)].set_text_props(color="white",weight="bold")
for row in range(1,len(display_table)+1):
    color="#EAF2F8" if row%2 else "#FFFFFF"
    for column in range(len(columns)): table[(row,column)].set_facecolor(color)
axis.set_title("DAVIS Architectural Ablation — Standalone Neural Reference (No Matrix x5)",
               fontsize=14,fontweight="bold",pad=18)
figure.tight_layout(); figure.savefig(PLOTS_DIR/"final_ablation_comparison.png",dpi=180,bbox_inches="tight")
plt.close(figure)

completion={"complete":True,"test_evaluation_stage_count":1,
    "test_labels_used_for_tuning":False,"standalone_main_reference_only":True,
    "split_sha256":SPLIT_SHA256,"results_json":str(OUTPUT_ROOT/"ablation_results.json")}
(OUTPUT_ROOT/"FINAL_ABLATION_COMPLETE.json").write_text(json.dumps(completion,indent=2),encoding="utf-8")
print("\nFINAL COMPARISON")
display(comparison.round(6))
print("\nMAIN DAVIS IMPROVEMENTS (positive error improvement means Main is better)")
display(improvements.round(6))
"""),
code(r"""
assert (OUTPUT_ROOT/"FINAL_ABLATION_COMPLETE.json").is_file()
print("barq iam finished FINAL unified DAVIS ablation study; back to codex and i will do the rest")
""")]

notebook = nbformat.v4.new_notebook(cells=cells)
for index, cell in enumerate(notebook.cells):
    cell["id"] = f"davis-ablation-final-{index:03d}"
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None
notebook.metadata.kernelspec = {
    "display_name":"DAVIS GCN (.venv)","language":"python","name":"bindingdb-gcn"}
notebook.metadata.language_info = {"name":"python","version":"3.11"}
nbformat.write(notebook, NOTEBOOK)
print("Built", NOTEBOOK)
