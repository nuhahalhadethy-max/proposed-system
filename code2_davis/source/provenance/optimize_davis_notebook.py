"""Build the optimized DAVIS GCN+ESM2 notebook and retain the prior notebook."""

from pathlib import Path
import shutil
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "gcn-drug-encoder -divse.ipynb"
BACKUP = ROOT / "gcn-drug-encoder -divse.pre-best.ipynb"


def once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main():
    if not BACKUP.exists():
        shutil.copy2(NOTEBOOK, BACKUP)
    notebook = nbformat.read(BACKUP, 4)

    notebook.cells[0] = nbformat.v4.new_markdown_cell("""# DAVIS — optimized hybrid GCN + ESM2 affinity pipeline

This configuration uses every row of the hash-verified 68 × 379 DAVIS matrix.
It optimizes validation RMSE, CI and Pearson without using test labels for any
choice. The molecular GCN and ESM2 interaction pathway is augmented with
train-only drug/target context, a regularized low-rank residual, and an
independent five-seed matrix-factorization ensemble source.

The 10,000 nM assay ceiling is retained exactly as pKd=5. Gate statistics
(`G`, `A`, `Ne`) are monitored for stable, non-collapsed behavior; they are
diagnostics rather than quantities that should simply be maximized.
""")
    notebook.cells[4] = nbformat.v4.new_markdown_cell("""## Full optimized DAVIS training

The cell below preserves the fixed censor-aware 80/10/10 warm split,
kinase-aware long-protein windows, ESM2 cache, length buckets, crash-safe resume,
and untouched test set. It adds joint biochemical/collaborative learning,
multi-objective guidance, longer validation-based early stopping, continuous
non-negative checkpoint weighting, calibration, and reproducible manifests.
""")

    code = notebook.cells[5].source

    code = once(code,
'''if df.duplicated(["Drug", "Target"]).any():
    raise ValueError("Canonicalization/windowing unexpectedly created duplicate DAVIS pairs")
if df["Drug"].nunique() != 68 or df["Target"].nunique() != 379 or len(df) != 25772:
    raise ValueError("Cleaning changed the complete DAVIS matrix dimensions")''',
'''if df.duplicated(["Drug_ID", "Target_ID"]).any():
    raise ValueError("The validated DAVIS entity-ID matrix unexpectedly contains duplicates")
if (df["Drug_ID"].nunique() != 68 or df["Target_ID"].nunique() != 379
        or df["Drug"].nunique() != 68 or len(df) != 25772):
    raise ValueError("Cleaning changed the complete DAVIS matrix dimensions")
indistinguishable_inputs = int(df.duplicated(["Drug", "Target"]).sum())
if indistinguishable_inputs:
    print(f"Note: {indistinguishable_inputs} shortened model-input collisions occur at "
          f"{MAX_TRAIN_LEN} residues; all entity-ID pairs remain distinct")''',
        "entity-pair validation")

    code = once(code,
'''        y = torch.tensor([row["Y"]], dtype=torch.float)
        return g, pemb, y, row["Target"], row["Drug"]


def collate_fn(batch):
    graphs, prots, ys, seqs, smis = [], [], [], [], []
    for g, p, y, s, sm in batch:
        graphs.append(g); prots.append(p); ys.append(y)
        seqs.append(s);   smis.append(sm)
    px, pm = pad_protein(prots)
    return graphs, prots, torch.stack(ys), px, pm, seqs, smis''',
'''        y = torch.tensor([row["Y"]], dtype=torch.float)
        did = int(row.get("DrugIndex", 0)); tid = int(row.get("TargetIndex", 0))
        return g, pemb, y, row["Target"], row["Drug"], did, tid


def collate_fn(batch):
    graphs, prots, ys, seqs, smis, dids, tids = [], [], [], [], [], [], []
    for g, p, y, s, sm, did, tid in batch:
        graphs.append(g); prots.append(p); ys.append(y)
        seqs.append(s); smis.append(sm); dids.append(did); tids.append(tid)
    px, pm = pad_protein(prots)
    return (graphs, prots, torch.stack(ys), px, pm, seqs, smis,
            torch.tensor(dids, dtype=torch.long),
            torch.tensor(tids, dtype=torch.long))''', "identity-aware dataset")

    code = once(code,
'''HIDDEN     = 384
HEADS      = 8
N_GCN      = 3
N_CROSS    = 2
BINDING_AA = set("HDEKRNQSTCYW")''',
'''HIDDEN     = 384
HEADS      = 8
N_GCN      = 3
N_CROSS    = 2
IDENTITY_DIM = cfg("DTI_IDENTITY_DIM", 48, int)
FACTOR_DIM = cfg("DTI_FACTOR_DIM", 96, int)
MODEL_DROPOUT = cfg("DTI_DROPOUT", 0.12, float)
BINDING_AA = set("HDEKRNQSTCYW")''', "optimized constants")
    code = code.replace(
        "LAMBDA_NCI           = 0.0005",
        'LAMBDA_NCI           = cfg("DTI_LAMBDA_NCI", 0.0002, float)\n'
        'LAMBDA_RANK          = cfg("DTI_LAMBDA_RANK", 0.02, float)\n'
        'LAMBDA_CORR          = cfg("DTI_LAMBDA_CORR", 0.02, float)')

    old_model = '''class DTIModel(nn.Module):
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
        return dx, px, [], []'''

    new_model = '''class DTIModel(nn.Module):
    def __init__(self, device, n_drugs, n_targets, dim=HIDDEN, heads=HEADS,
                 use_local_self_attn=USE_LOCAL_SELF_ATTN):
        super().__init__()
        self.device = device; self.use_local_self_attn = use_local_self_attn
        self.drug = DrugGCN(hidden=dim, n_layers=N_GCN, dropout=MODEL_DROPOUT)
        self.cross = BidirCrossAttnStack(dim, heads, N_CROSS, dropout=MODEL_DROPOUT)
        self.residue_gate = DrugConditionedResidueGate(dim, dropout=MODEL_DROPOUT)
        self.prot_local = (LocalProteinSelfAttn(dim, heads=heads, dropout=MODEL_DROPOUT)
                           if self.use_local_self_attn else nn.Identity())
        self.drug_pool = SparseAttnPool(dim); self.prot_pool = SparseAttnPool(dim)
        self.fusion = GatedFusion(dim)

        self.drug_identity = nn.Embedding(n_drugs + 1, IDENTITY_DIM, padding_idx=0)
        self.target_identity = nn.Embedding(n_targets + 1, IDENTITY_DIM, padding_idx=0)
        self.drug_factor = nn.Embedding(n_drugs + 1, FACTOR_DIM, padding_idx=0)
        self.target_factor = nn.Embedding(n_targets + 1, FACTOR_DIM, padding_idx=0)
        self.drug_bias = nn.Embedding(n_drugs + 1, 1, padding_idx=0)
        self.target_bias = nn.Embedding(n_targets + 1, 1, padding_idx=0)
        self.identity_fusion = nn.Sequential(
            nn.Linear(dim + 2 * IDENTITY_DIM, dim), nn.GELU(),
            nn.Dropout(MODEL_DROPOUT), nn.LayerNorm(dim))
        self.matrix_scale = nn.Parameter(torch.tensor(1.0))
        for embedding in (self.drug_identity, self.target_identity):
            nn.init.normal_(embedding.weight, std=0.02); nn.init.zeros_(embedding.weight[0])
        for embedding in (self.drug_factor, self.target_factor):
            nn.init.normal_(embedding.weight, std=0.04); nn.init.zeros_(embedding.weight[0])
        nn.init.zeros_(self.drug_bias.weight); nn.init.zeros_(self.target_bias.weight)
        self.fc = MLP(dim)

    def _drug_summary(self, dx, dm):
        valid = (~dm).float().unsqueeze(-1)
        return (dx * valid).sum(1) / valid.sum(1).clamp(min=1.0)

    def forward(self, graphs, proteins, return_attn=False, prepadded=None,
                identity_ids=None):
        dx, dm = self.drug(graphs); dx = dx.to(self.device); dm = dm.to(self.device)
        drug_summary = self._drug_summary(dx, dm)
        if prepadded is not None:
            px, pm = prepadded; px = px.to(self.device, dtype=torch.float32); pm = pm.to(self.device)
        else:
            px, pm = pad_protein(proteins); px = px.to(self.device, dtype=torch.float32); pm = pm.to(self.device)
        px = self.cross.project_protein(px)
        px_gated, gates = self.residue_gate(px, drug_summary, pm)
        if self.use_local_self_attn: px_gated = self.prot_local(px_gated, pm)
        if self.training: dx, px_out, ad, ap = self._cross_ckpt(dx, px_gated, dm, pm)
        else: dx, px_out, ad, ap = self.cross.forward_layers(dx, px_gated, dm, pm, return_attn)
        dv, dw = self.drug_pool(dx, dm); pv, pw = self.prot_pool(px_out, pm)
        fused, fgate = self.fusion(dv, pv)
        if identity_ids is None:
            did = torch.zeros(len(graphs), dtype=torch.long, device=self.device)
            tid = torch.zeros(len(graphs), dtype=torch.long, device=self.device)
        else:
            did, tid = identity_ids; did = did.to(self.device); tid = tid.to(self.device)
        fused = self.identity_fusion(torch.cat([
            fused, self.drug_identity(did), self.target_identity(tid)], dim=-1))
        matrix_term = (self.drug_factor(did) * self.target_factor(tid)).sum(-1, keepdim=True)
        matrix_term = matrix_term / math.sqrt(FACTOR_DIM)
        out = (self.fc(fused) + self.drug_bias(did) + self.target_bias(tid)
               + self.matrix_scale * matrix_term)
        return out, {"gates": gates, "drug_pool_w": dw, "prot_pool_w": pw,
                     "attn_d2p": ad, "attn_p2d": ap, "fusion_gate": fgate,
                     "matrix_term": matrix_term}

    def _cross_ckpt(self, dx, px, dm, pm):
        for layer in self.cross.layers:
            def run(d, p, lr=layer):
                d2, p2, _, _ = lr(d, p, dm, pm, False); return d2, p2
            dx, px = grad_checkpoint(run, dx, px, use_reentrant=False)
        return dx, px, [], []'''
    code = once(code, old_model, new_model, "hybrid identity/matrix model")

    code = once(code, 'def compute_gate_stats(gates, prot_mask):',
'''def pairwise_ranking_loss(prediction, target, min_gap=0.10, temperature=0.25):
    true_delta = target[:, None] - target[None, :]
    pred_delta = prediction[:, None] - prediction[None, :]
    mask = torch.triu(torch.ones_like(true_delta, dtype=torch.bool), diagonal=1)
    mask &= true_delta.abs() >= min_gap
    if not mask.any(): return prediction.new_tensor(0.0)
    signed_margin = true_delta[mask].sign() * pred_delta[mask] / temperature
    return F.softplus(-signed_margin).mean()

def correlation_loss(prediction, target):
    p = prediction.float() - prediction.float().mean()
    y = target.float() - target.float().mean()
    denominator = p.norm() * y.norm()
    if denominator <= 1e-8: return prediction.new_tensor(0.0)
    return 1.0 - (p * y).sum() / denominator

def compute_gate_stats(gates, prot_mask):''', "multi-objective losses")

    code = once(code,
'''def affinity_strata(frame, bins=9):
    values = frame["Y"]
    result = pd.Series(0, index=frame.index, dtype=int)''',
'''def affinity_strata(frame, bins=9):
    # Full DAVIS uses nine uncensored bins. Tiny opt-in smoke subsets adapt
    # the bin count so each validation/test stratum remains splittable.
    bins = min(bins, max(2, len(frame) // 20))
    values = frame["Y"]
    result = pd.Series(0, index=frame.index, dtype=int)''',
        "smoke-safe affinity strata")

    split_marker = '''valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")'''
    split_new = '''valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)

# Complete DAVIS matrix => fully warm split. Maps/effects use TRAIN labels only.
DRUG_TO_INDEX = {value: i + 1 for i, value in enumerate(sorted(train_df["Drug"].unique()))}
TARGET_TO_INDEX = {value: i + 1 for i, value in enumerate(sorted(train_df["Target"].unique()))}
for _frame in (train_df, valid_df, test_df):
    _frame["DrugIndex"] = _frame["Drug"].map(DRUG_TO_INDEX).fillna(0).astype(int)
    _frame["TargetIndex"] = _frame["Target"].map(TARGET_TO_INDEX).fillna(0).astype(int)
TRAIN_GLOBAL_MEAN = float(train_df["Y"].mean())
def _alternating_shrunk_effects(alpha=5.0, rounds=20):
    drug_effect, target_effect = {}, {}
    for _ in range(rounds):
        residual = train_df["Y"] - train_df["Target"].map(target_effect).fillna(0) - TRAIN_GLOBAL_MEAN
        stats = pd.DataFrame({"key":train_df["Drug"], "residual":residual}).groupby("key")["residual"].agg(["mean","count"])
        drug_effect = (stats["mean"] * stats["count"] / (stats["count"] + alpha)).to_dict()
        residual = train_df["Y"] - train_df["Drug"].map(drug_effect).fillna(0) - TRAIN_GLOBAL_MEAN
        stats = pd.DataFrame({"key":train_df["Target"], "residual":residual}).groupby("key")["residual"].agg(["mean","count"])
        target_effect = (stats["mean"] * stats["count"] / (stats["count"] + alpha)).to_dict()
    return drug_effect, target_effect
DRUG_EFFECT, TARGET_EFFECT = _alternating_shrunk_effects()

SPLIT_SHA256 = hashlib.sha256(json.dumps({
    "train": sorted(int(i) for i in train_df.index),
    "valid": sorted(int(i) for i in valid_df.index),
    "test": sorted(int(i) for i in test_df.index),
}, separators=(",", ":"), sort_keys=True).encode()).hexdigest()

print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")
print("Split SHA-256:", SPLIT_SHA256)'''
    code = once(code, split_marker, split_new, "train-only DAVIS entities")

    code = once(code,
'''model = DTIModel(device).to(device)
nn.init.zeros_(model.fc.net[-1].weight)
nn.init.constant_(model.fc.net[-1].bias, float(train_df["Y"].mean()))''',
'''model = DTIModel(device, len(DRUG_TO_INDEX), len(TARGET_TO_INDEX)).to(device)
nn.init.zeros_(model.fc.net[-1].weight)
nn.init.constant_(model.fc.net[-1].bias, TRAIN_GLOBAL_MEAN)
with torch.no_grad():
    for value, index in DRUG_TO_INDEX.items():
        model.drug_bias.weight[index, 0] = float(DRUG_EFFECT.get(value, 0.0))
    for value, index in TARGET_TO_INDEX.items():
        model.target_bias.weight[index, 0] = float(TARGET_EFFECT.get(value, 0.0))''',
        "model construction")

    old_optimizer = '''decay, no_decay = [], []
for name, parameter in model.named_parameters():
    (no_decay if parameter.ndim < 2 or name.endswith("bias") else decay).append(parameter)
LEARNING_RATE = cfg("DTI_LR", 5e-5, float)
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 1e-4},
    {"params": no_decay, "weight_decay": 0.0}], lr=LEARNING_RATE)
EPOCHS = cfg("DTI_EPOCHS", 80, int)
WARMUP_EPOCHS = min(cfg("DTI_WARMUP_EPOCHS", 6, int), EPOCHS)'''
    new_optimizer = '''decay, no_decay, identity_parameters, factor_parameters = [], [], [], []
for name, parameter in model.named_parameters():
    if "factor" in name or name.endswith("_bias.weight") or name == "matrix_scale":
        factor_parameters.append(parameter)
    elif "identity" in name:
        identity_parameters.append(parameter)
    elif parameter.ndim < 2 or name.endswith("bias"):
        no_decay.append(parameter)
    else:
        decay.append(parameter)
LEARNING_RATE = cfg("DTI_LR", 7e-5, float)
IDENTITY_LR = cfg("DTI_IDENTITY_LR", 3e-4, float)
FACTOR_LR = cfg("DTI_FACTOR_LR", 8e-4, float)
WEIGHT_DECAY = cfg("DTI_WEIGHT_DECAY", 2e-4, float)
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": WEIGHT_DECAY, "lr": LEARNING_RATE},
    {"params": no_decay, "weight_decay": 0.0, "lr": LEARNING_RATE},
    {"params": identity_parameters, "weight_decay": 1e-5, "lr": IDENTITY_LR},
    {"params": factor_parameters, "weight_decay": 2e-4, "lr": FACTOR_LR}],
    fused=(device.type == "cuda"))
EPOCHS = cfg("DTI_EPOCHS", 100, int)
WARMUP_EPOCHS = min(cfg("DTI_WARMUP_EPOCHS", 5, int), EPOCHS)'''
    code = once(code, old_optimizer, new_optimizer, "optimizer")
    code = code.replace(
        'return 0.5 * (1.0 + math.cos(math.pi * p))',
        'return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p))')

    code = once(code,
'''    "n_gcn": N_GCN, "n_cross": N_CROSS, "logit_shift": LOGIT_SHIFT,
    "lambda_gate": LAMBDA_GATE, "lambda_nci": LAMBDA_NCI,
    "learning_rate": LEARNING_RATE, "epochs": EPOCHS,
    "warmup_epochs": WARMUP_EPOCHS,''',
'''    "split_sha256": SPLIT_SHA256,
    "n_gcn": N_GCN, "n_cross": N_CROSS, "logit_shift": LOGIT_SHIFT,
    "identity_features": True, "identity_dim": IDENTITY_DIM,
    "factor_dim": FACTOR_DIM, "dropout": MODEL_DROPOUT,
    "lambda_gate": LAMBDA_GATE, "lambda_nci": LAMBDA_NCI,
    "lambda_rank": LAMBDA_RANK, "lambda_corr": LAMBDA_CORR,
    "learning_rate": LEARNING_RATE, "identity_lr": IDENTITY_LR,
    "factor_lr": FACTOR_LR, "weight_decay": WEIGHT_DECAY,
    "epochs": EPOCHS, "warmup_epochs": WARMUP_EPOCHS,
    "matrix_ensemble": "five_seed_dim96_validation_selected",''',
        "manifest configuration")

    code = code.replace('PATIENCE = cfg("DTI_PATIENCE", 14, int)',
                        'PATIENCE = cfg("DTI_PATIENCE", 18, int)')
    code = code.replace('MIN_EPOCHS = min(cfg("DTI_MIN_EPOCHS", 35, int), EPOCHS)',
                        'MIN_EPOCHS = min(cfg("DTI_MIN_EPOCHS", 40, int), EPOCHS)')

    code = code.replace(
'''                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                y = y.to(device).float()
                out, _ = model(g, prot, prepadded=(px, pm))''',
'''                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                dids, tids = bd[7], bd[8]
                y = y.to(device).float()
                out, _ = model(g, prot, prepadded=(px, pm), identity_ids=(dids, tids))''')
    code = code.replace(
'''                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                out, _ = model(g, prot, prepadded=(px, pm))''',
'''                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                dids, tids = bd[7], bd[8]
                out, _ = model(g, prot, prepadded=(px, pm), identity_ids=(dids, tids))''')

    code = once(code,
'''        g, prot, y, px_pre, pm_pre, seqs, smis = bd
        y = y.to(device).float().squeeze(-1)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),
                                dtype=torch.float16):
            out, info = model(g, prot, prepadded=(px_pre, pm_pre))''',
'''        g, prot, y, px_pre, pm_pre, seqs, smis, dids, tids = bd
        y = y.to(device).float().squeeze(-1)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),
                                dtype=torch.float16):
            out, info = model(g, prot, prepadded=(px_pre, pm_pre),
                              identity_ids=(dids, tids))''', "training identities")

    code = once(code,
'''            loss = (main_loss
                    + LAMBDA_GATE * gate_sparsity_loss(gates, pm)
                    + LAMBDA_NCI  * nci_guided_loss(gates, smis, seqs, pm))''',
'''            rank_loss = pairwise_ranking_loss(out, y)
            corr_loss = correlation_loss(out, y)
            loss = (main_loss
                    + LAMBDA_GATE * gate_sparsity_loss(gates, pm)
                    + LAMBDA_NCI  * nci_guided_loss(gates, smis, seqs, pm)
                    + LAMBDA_RANK * rank_loss
                    + LAMBDA_CORR * corr_loss)''', "optimized objective")

    code = once(code,
'''                for k in total_gs:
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
        count += 1''',
'''                for k in total_gs:
                    total_gs[k] += gs[k] * len(y)

        if torch.isnan(loss): continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        total_loss += loss.item()
        total_main += main_loss.item() * len(y)
        count += len(y)''', "sample-weighted training accounting")

    helper = '''def pair_identity_ids(drug_smiles, protein_seq):
    return (torch.tensor([DRUG_TO_INDEX.get(drug_smiles, 0)], dtype=torch.long),
            torch.tensor([TARGET_TO_INDEX.get(protein_seq, 0)], dtype=torch.long))

def forward_pair(model, graph, protein_embedding, drug_smiles, protein_seq):
    return model([graph], [protein_embedding],
                 identity_ids=pair_identity_ids(drug_smiles, protein_seq))


'''
    marker = "# ===============================================================\n# EXPLAINABILITY (unchanged — IG + SG + gate map + masking)\n# ===============================================================\n"
    code = once(code, marker, marker + helper, "explanation identity helper")
    for old, new in {
        'model([g], [x])': 'forward_pair(model, g, x, drug_smiles, protein_seq)',
        'model([g], [pemb])': 'forward_pair(model, g, pemb, drug_smiles, protein_seq)',
        'model([gm], [pemb])': 'forward_pair(model, gm, pemb, drug_smiles, protein_seq)',
        'model([g], [pm])': 'forward_pair(model, g, pm, drug_smiles, protein_seq)',
    }.items():
        code = code.replace(old, new)

    old_ensemble = '''V = np.vstack(validation_predictions); T = np.vstack(test_predictions); selected = None
for i in range(21):
    for j in range(21-i):
        weights = np.array([i,j,20-i-j], dtype=float)/20
        raw = weights @ V; slope, intercept = fit_affine_calibration(raw, validation_labels)
        vm = metrics_from_predictions(slope*raw+intercept, validation_labels)
        candidate = (vm["rmse"], weights, slope, intercept, vm)
        if selected is None or candidate[0] < selected[0]: selected = candidate
_, weights, slope, intercept, selected_validation = selected
selected_test = metrics_from_predictions(slope*(weights@T)+intercept, test_labels)'''

    new_ensemble = '''# Independent matrix factorization supplies deliberately different errors.
# Every seed is fitted on TRAIN only and early-stopped on VALIDATION RMSE.
class IndependentMatrixFactorization(nn.Module):
    def __init__(self, n_drugs, n_targets, dim=96):
        super().__init__(); self.dim = dim
        self.drug = nn.Embedding(n_drugs + 1, dim, padding_idx=0)
        self.target = nn.Embedding(n_targets + 1, dim, padding_idx=0)
        self.drug_bias = nn.Embedding(n_drugs + 1, 1, padding_idx=0)
        self.target_bias = nn.Embedding(n_targets + 1, 1, padding_idx=0)
        self.mean = nn.Parameter(torch.tensor(TRAIN_GLOBAL_MEAN))
        nn.init.normal_(self.drug.weight, std=0.04); nn.init.normal_(self.target.weight, std=0.04)
        nn.init.zeros_(self.drug.weight[0]); nn.init.zeros_(self.target.weight[0])
        nn.init.zeros_(self.drug_bias.weight); nn.init.zeros_(self.target_bias.weight)
    def forward(self, drug_ids, target_ids):
        interaction = (self.drug(drug_ids) * self.target(target_ids)).sum(-1) / math.sqrt(self.dim)
        return (self.mean + self.drug_bias(drug_ids).squeeze(-1)
                + self.target_bias(target_ids).squeeze(-1) + interaction)

def _matrix_tensors(frame):
    return (torch.tensor(frame["DrugIndex"].to_numpy(), dtype=torch.long, device=device),
            torch.tensor(frame["TargetIndex"].to_numpy(), dtype=torch.long, device=device),
            torch.tensor(frame["Y"].to_numpy(), dtype=torch.float32, device=device))

mf_train = _matrix_tensors(train_dataset.df); mf_valid = _matrix_tensors(valid_dataset.df)
mf_test = _matrix_tensors(test_dataset.df); mf_valid_predictions = []; mf_test_predictions = []
MF_SEEDS = (138, 139, 140, 141, 142)
for mf_seed in MF_SEEDS:
    torch.manual_seed(mf_seed)
    mf_model = IndependentMatrixFactorization(len(DRUG_TO_INDEX), len(TARGET_TO_INDEX), 96).to(device)
    mf_optimizer = torch.optim.AdamW(mf_model.parameters(), lr=0.015, weight_decay=2e-4)
    mf_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(mf_optimizer, 1200, eta_min=3e-4)
    mf_best = float("inf"); mf_state = None; mf_stale = 0
    for mf_step in range(1200):
        mf_model.train(); mf_optimizer.zero_grad()
        mf_loss = F.mse_loss(mf_model(mf_train[0], mf_train[1]), mf_train[2])
        mf_loss.backward(); mf_optimizer.step(); mf_scheduler.step()
        if mf_step % 10 == 9:
            mf_model.eval()
            with torch.no_grad():
                mf_rmse = float(torch.sqrt(F.mse_loss(
                    mf_model(mf_valid[0], mf_valid[1]), mf_valid[2])))
            if mf_rmse < mf_best - 1e-5:
                mf_best = mf_rmse
                mf_state = {key:value.detach().cpu().clone() for key,value in mf_model.state_dict().items()}
                mf_stale = 0
            else: mf_stale += 1
            if mf_stale >= 20: break
    mf_model.load_state_dict(mf_state); mf_model.eval()
    with torch.no_grad():
        mf_valid_predictions.append(mf_model(mf_valid[0], mf_valid[1]).cpu().numpy())
        mf_test_predictions.append(mf_model(mf_test[0], mf_test[1]).cpu().numpy())
    print(f"Matrix seed {mf_seed}: best validation RMSE={mf_best:.4f}")
mf_valid_mean = np.mean(mf_valid_predictions, axis=0)
mf_test_mean = np.mean(mf_test_predictions, axis=0)
mf_test_metrics = metrics_from_predictions(mf_test_mean, test_labels)
print(f"Matrix x5 raw -> RMSE={mf_test_metrics['rmse']:.4f} MSE={mf_test_metrics['mse']:.4f} "
      f"CI={mf_test_metrics['ci']:.4f} Pearson={mf_test_metrics['pearson']:.4f}")
validation_predictions.append(mf_valid_mean); test_predictions.append(mf_test_mean)
checkpoint_specs_for_weights = checkpoint_specs + [("Matrix factorization x5", None)]

V = np.vstack(validation_predictions); T = np.vstack(test_predictions)
from scipy.optimize import nnls
centered = (V - V.mean(axis=1, keepdims=True)).T
weights, _ = nnls(centered, validation_labels - validation_labels.mean())
weights = weights / weights.sum() if weights.sum() > 1e-12 else np.array([1.0,0,0,0])
raw_validation = weights @ V
slope, intercept = fit_affine_calibration(raw_validation, validation_labels)
selected_validation = metrics_from_predictions(slope*raw_validation+intercept, validation_labels)
selected_test = metrics_from_predictions(slope*(weights@T)+intercept, test_labels)'''
    code = once(code, old_ensemble, new_ensemble, "hybrid validation ensemble")
    code = code.replace('zip(checkpoint_specs,weights)',
                        'zip(checkpoint_specs_for_weights,weights)')
    code = code.replace('"raw_checkpoint_test_metrics":raw_test_results',
                        '"raw_checkpoint_test_metrics":raw_test_results,\n'
                        '        "matrix_x5_test_metrics":mf_test_metrics')

    code = code.replace(
        'print(f"v18.2 GCN + LOGIT_SHIFT={LOGIT_SHIFT:+.1f} — loss = MSE + sparsity + NCI")',
        'print("Optimized DAVIS hybrid — MSE + ranking + correlation + NCI")')
    code = code.replace(
        'print("v18.2 GCN + LOGIT_SHIFT — TRAINING + EXPLAINABILITY READY")',
        'print("OPTIMIZED DAVIS HYBRID GCN + ESM2 — READY")')
    code = code.replace(
        'print(f"  LAMBDA_NCI                 : {LAMBDA_NCI}")',
        'print(f"  LAMBDA_NCI                 : {LAMBDA_NCI}")\n'
        'print(f"  LAMBDA_RANK / CORR         : {LAMBDA_RANK} / {LAMBDA_CORR}")\n'
        'print(f"  Identity / factor dims     : {IDENTITY_DIM} / {FACTOR_DIM}")')
    notebook.cells[5].source = code

    diagnostic = nbformat.v4.new_code_cell('''# Held-out gate and hybrid diagnostics from the validation split.
net = getattr(model, "_orig_mod", model)
net.eval()
batch = next(iter(valid_loader))
graphs, proteins, labels, px, pm, sequences, smiles, dids, tids = batch
with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
    diagnostic_prediction, diagnostic_info = net(
        graphs, proteins, prepadded=(px, pm), identity_ids=(dids, tids))
diagnostic_gates = diagnostic_info["gates"].float()
diagnostic_stats = compute_gate_stats(diagnostic_gates, pm.to(device))
matrix_magnitude = diagnostic_info["matrix_term"].float().abs().mean().item()
print("Held-out validation diagnostic")
print(f"  G (mean gate) : {diagnostic_stats['mean_gate']:.4f}")
print(f"  A (active)    : {diagnostic_stats['active']:.1f}")
print(f"  Ne (effective): {diagnostic_stats['n_eff']:.1f}")
print(f"  gate entropy  : {diagnostic_stats['entropy']:.4f}")
print(f"  |matrix term| : {matrix_magnitude:.4f}")
print("Healthy gates are non-constant and non-collapsed; G/A/Ne are diagnostics, not maximize-only scores.")''')
    notebook.cells.insert(6, diagnostic)

    # After the insertion: explanations are cells 8 and 9, final marker is cell 10.
    for explanation_index in (8, 9):
        explanation = notebook.cells[explanation_index].source.replace(
            'fresh = DTIModel(device).to(device)',
            'fresh = DTIModel(device, len(DRUG_TO_INDEX), len(TARGET_TO_INDEX)).to(device)')
        notebook.cells[explanation_index].source = explanation

    for index, cell in enumerate(notebook.cells):
        cell["id"] = f"davis-best-{index:03d}"
        if cell.cell_type == "code":
            cell.outputs = []; cell.execution_count = None
    notebook.metadata.kernelspec = {
        "display_name": "DAVIS GCN (.venv)", "language": "python", "name": "bindingdb-gcn"}
    nbformat.write(notebook, NOTEBOOK)
    print(f"Optimized {NOTEBOOK.name}; backup retained as {BACKUP.name}")


if __name__ == "__main__":
    main()
