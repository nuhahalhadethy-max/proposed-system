"""Create the high-performance KIBA notebook while retaining the prior version."""

from pathlib import Path
import shutil
import nbformat

ROOT=Path(__file__).resolve().parent
NOTEBOOK=ROOT/"kiba-gcn-esm2.ipynb"
BACKUP=ROOT/"kiba-gcn-esm2.pre-best.ipynb"

def once(text,old,new,label):
    count=text.count(old)
    if count!=1:raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old,new,1)

def main():
    if not BACKUP.exists():shutil.copy2(NOTEBOOK,BACKUP)
    notebook=nbformat.read(BACKUP,4)
    notebook.cells[0]=nbformat.v4.new_markdown_cell("""# KIBA — optimized GCN + ESM2 warm-split pipeline

This configuration uses all 117,657 hash-verified observations and optimizes
validation RMSE, CI and Pearson without touching test labels. KIBA's fully warm
entity coverage is used through train-only drug/target embeddings and shrunk
entity priors alongside the molecular GCN and protein ESM2 interaction model.

Gate statistics (`G`, `A`, `Ne`) are monitored for healthy, non-collapsed
localization; they are not artificially maximized because they are not accuracy
metrics. The previous interrupted configuration and checkpoints remain intact.
""")
    notebook.cells[4]=nbformat.v4.new_markdown_cell("""## Full optimized KIBA training

The cell below keeps the fixed label-stratified 80/10/10 warm split, kinase-aware
long-protein windows, length-bucketed batches and crash-safe resume. It adds
train-only identity features, ranking/correlation guidance, improved optimization,
four-source validation-only ensembling, affine calibration and complete manifests.
""")
    code="".join(notebook.cells[5].source)

    code=once(code,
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
            torch.tensor(dids, dtype=torch.long), torch.tensor(tids, dtype=torch.long))''',
"identity-aware dataset")

    code=once(code,
'''HIDDEN     = 384
HEADS      = 8
N_GCN      = 3
N_CROSS    = 2
BINDING_AA = set("HDEKRNQSTCYW")''',
'''HIDDEN     = 384
HEADS      = 8
N_GCN      = 3
N_CROSS    = 2
IDENTITY_DIM = cfg("DTI_IDENTITY_DIM", 64, int)
MODEL_DROPOUT = cfg("DTI_DROPOUT", 0.12, float)
BINDING_AA = set("HDEKRNQSTCYW")''',"optimized constants")
    code=code.replace("LAMBDA_NCI           = 0.0005","LAMBDA_NCI           = cfg(\"DTI_LAMBDA_NCI\", 0.0002, float)\nLAMBDA_RANK          = cfg(\"DTI_LAMBDA_RANK\", 0.02, float)\nLAMBDA_CORR          = cfg(\"DTI_LAMBDA_CORR\", 0.02, float)")

    old_model='''class DTIModel(nn.Module):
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
    new_model='''class DTIModel(nn.Module):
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
        self.drug_bias = nn.Embedding(n_drugs + 1, 1, padding_idx=0)
        self.target_bias = nn.Embedding(n_targets + 1, 1, padding_idx=0)
        self.identity_fusion = nn.Sequential(
            nn.Linear(dim + 2 * IDENTITY_DIM, dim), nn.GELU(),
            nn.Dropout(MODEL_DROPOUT), nn.LayerNorm(dim))
        nn.init.normal_(self.drug_identity.weight, std=0.02)
        nn.init.normal_(self.target_identity.weight, std=0.02)
        nn.init.zeros_(self.drug_identity.weight[0]); nn.init.zeros_(self.target_identity.weight[0])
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
        out = self.fc(fused) + self.drug_bias(did) + self.target_bias(tid)
        return out, {"gates": gates, "drug_pool_w": dw, "prot_pool_w": pw,
                     "attn_d2p": ad, "attn_p2d": ap, "fusion_gate": fgate}

    def _cross_ckpt(self, dx, px, dm, pm):
        for layer in self.cross.layers:
            def run(d, p, lr=layer):
                d2, p2, _, _ = lr(d, p, dm, pm, False); return d2, p2
            dx, px = grad_checkpoint(run, dx, px, use_reentrant=False)
        return dx, px, [], []'''
    code=once(code,old_model,new_model,"identity-aware model")

    code=once(code,
'''def compute_gate_stats(gates, prot_mask):''',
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

def compute_gate_stats(gates, prot_mask):''',"multi-objective losses")

    split_marker='''valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")'''
    split_new='''valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)

# KIBA is a fully warm matrix split: every validation/test entity occurs in train.
# Index maps and label priors use TRAINING LABELS ONLY.
DRUG_TO_INDEX = {value: i + 1 for i, value in enumerate(sorted(train_df["Drug"].unique()))}
TARGET_TO_INDEX = {value: i + 1 for i, value in enumerate(sorted(train_df["Target"].unique()))}
for _frame in (train_df, valid_df, test_df):
    _frame["DrugIndex"] = _frame["Drug"].map(DRUG_TO_INDEX).fillna(0).astype(int)
    _frame["TargetIndex"] = _frame["Target"].map(TARGET_TO_INDEX).fillna(0).astype(int)
TRAIN_GLOBAL_MEAN = float(train_df["Y"].mean())
def _shrunk_effect(column, alpha=3.0):
    stats = train_df.groupby(column)["Y"].agg(["mean", "count"])
    return ((stats["mean"] - TRAIN_GLOBAL_MEAN) * stats["count"] /
            (stats["count"] + alpha)).to_dict()
DRUG_EFFECT = _shrunk_effect("Drug", 3.0); TARGET_EFFECT = _shrunk_effect("Target", 3.0)
def entity_prior(frame):
    return (TRAIN_GLOBAL_MEAN + frame["Drug"].map(DRUG_EFFECT).fillna(0).to_numpy() +
            frame["Target"].map(TARGET_EFFECT).fillna(0).to_numpy()).astype(np.float64)

print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")'''
    code=once(code,split_marker,split_new,"train-only entity setup")

    code=code.replace('BATCH = cfg("DTI_BATCH_SIZE", 8, int)','BATCH = cfg("DTI_BATCH_SIZE", 12, int)')
    code=once(code,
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
        model.target_bias.weight[index, 0] = float(TARGET_EFFECT.get(value, 0.0))''',"model construction")

    old_optimizer='''decay, no_decay = [], []
for name, parameter in model.named_parameters():
    (no_decay if parameter.ndim < 2 or name.endswith("bias") else decay).append(parameter)
LEARNING_RATE = cfg("DTI_LR", 5e-5, float)
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 1e-4},
    {"params": no_decay, "weight_decay": 0.0}], lr=LEARNING_RATE)
EPOCHS = cfg("DTI_EPOCHS", 60, int)
WARMUP_EPOCHS = min(cfg("DTI_WARMUP_EPOCHS", 4, int), EPOCHS)'''
    new_optimizer='''decay, no_decay, identity_parameters = [], [], []
for name, parameter in model.named_parameters():
    if "identity" in name or name.endswith("_bias.weight"):
        identity_parameters.append(parameter)
    elif parameter.ndim < 2 or name.endswith("bias"):
        no_decay.append(parameter)
    else:
        decay.append(parameter)
LEARNING_RATE = cfg("DTI_LR", 8e-5, float)
IDENTITY_LR = cfg("DTI_IDENTITY_LR", 2e-4, float)
WEIGHT_DECAY = cfg("DTI_WEIGHT_DECAY", 2e-4, float)
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": WEIGHT_DECAY, "lr": LEARNING_RATE},
    {"params": no_decay, "weight_decay": 0.0, "lr": LEARNING_RATE},
    {"params": identity_parameters, "weight_decay": 0.0, "lr": IDENTITY_LR}],
    fused=(device.type == "cuda"))
EPOCHS = cfg("DTI_EPOCHS", 90, int)
WARMUP_EPOCHS = min(cfg("DTI_WARMUP_EPOCHS", 5, int), EPOCHS)'''
    code=once(code,old_optimizer,new_optimizer,"optimizer")
    code=code.replace('return 0.5 * (1.0 + math.cos(math.pi * p))','return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p))')

    code=once(code,
'''    "n_gcn": N_GCN, "n_cross": N_CROSS, "logit_shift": LOGIT_SHIFT,
    "lambda_gate": LAMBDA_GATE, "lambda_nci": LAMBDA_NCI,
    "learning_rate": LEARNING_RATE, "epochs": EPOCHS,
    "warmup_epochs": WARMUP_EPOCHS,''',
'''    "n_gcn": N_GCN, "n_cross": N_CROSS, "logit_shift": LOGIT_SHIFT,
    "identity_features": True, "identity_dim": IDENTITY_DIM,
    "dropout": MODEL_DROPOUT, "lambda_gate": LAMBDA_GATE,
    "lambda_nci": LAMBDA_NCI, "lambda_rank": LAMBDA_RANK,
    "lambda_corr": LAMBDA_CORR, "learning_rate": LEARNING_RATE,
    "identity_lr": IDENTITY_LR, "weight_decay": WEIGHT_DECAY,
    "epochs": EPOCHS, "warmup_epochs": WARMUP_EPOCHS,
    "entity_prior": "train_only_shrunk_drug_plus_target_alpha3",''',"manifest config")

    code=code.replace('PATIENCE = cfg("DTI_PATIENCE", 10, int)','PATIENCE = cfg("DTI_PATIENCE", 15, int)')
    code=code.replace('MIN_EPOCHS = min(cfg("DTI_MIN_EPOCHS", 25, int), EPOCHS)','MIN_EPOCHS = min(cfg("DTI_MIN_EPOCHS", 30, int), EPOCHS)')

    code=code.replace('''                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                y = y.to(device).float()
                out, _ = model(g, prot, prepadded=(px, pm))''',
'''                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                dids, tids = bd[7], bd[8]
                y = y.to(device).float()
                out, _ = model(g, prot, prepadded=(px, pm), identity_ids=(dids, tids))''')
    code=code.replace('''                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                out, _ = model(g, prot, prepadded=(px, pm))''',
'''                g, prot, y, px, pm = bd[0], bd[1], bd[2], bd[3], bd[4]
                dids, tids = bd[7], bd[8]
                out, _ = model(g, prot, prepadded=(px, pm), identity_ids=(dids, tids))''')

    code=once(code,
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
                              identity_ids=(dids, tids))''',"training identities")
    code=once(code,
'''            loss = (main_loss
                    + LAMBDA_GATE * gate_sparsity_loss(gates, pm)
                    + LAMBDA_NCI  * nci_guided_loss(gates, smis, seqs, pm))''',
'''            rank_loss = pairwise_ranking_loss(out, y)
            corr_loss = correlation_loss(out, y)
            loss = (main_loss
                    + LAMBDA_GATE * gate_sparsity_loss(gates, pm)
                    + LAMBDA_NCI  * nci_guided_loss(gates, smis, seqs, pm)
                    + LAMBDA_RANK * rank_loss
                    + LAMBDA_CORR * corr_loss)''',"optimized objective")
    code=once(code,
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
        count += len(y)''',"sample-weighted training accounting")

    # Add identity-aware helpers for all post-training direct pair calls.
    helper='''def pair_identity_ids(drug_smiles, protein_seq):
    return (torch.tensor([DRUG_TO_INDEX.get(drug_smiles, 0)], dtype=torch.long),
            torch.tensor([TARGET_TO_INDEX.get(protein_seq, 0)], dtype=torch.long))

def forward_pair(model, graph, protein_embedding, drug_smiles, protein_seq):
    return model([graph], [protein_embedding],
                 identity_ids=pair_identity_ids(drug_smiles, protein_seq))


'''
    marker="# ===============================================================\n# EXPLAINABILITY (unchanged — IG + SG + gate map + masking)\n# ===============================================================\n"
    code=once(code,marker,marker+helper,"explanation identity helper")
    replacements={
        'model([g], [x])':'forward_pair(model, g, x, drug_smiles, protein_seq)',
        'model([g], [pemb])':'forward_pair(model, g, pemb, drug_smiles, protein_seq)',
        'model([gm], [pemb])':'forward_pair(model, gm, pemb, drug_smiles, protein_seq)',
        'model([g], [pm])':'forward_pair(model, g, pm, drug_smiles, protein_seq)',
    }
    for old,new in replacements.items():code=code.replace(old,new)

    # Four-source validation-only ensemble: three neural checkpoints + train-only entity prior.
    old_ensemble='''V = np.vstack(validation_predictions); T = np.vstack(test_predictions); selected = None
for i in range(21):
    for j in range(21-i):
        weights = np.array([i,j,20-i-j], dtype=float)/20
        raw = weights @ V; slope, intercept = fit_affine_calibration(raw, validation_labels)
        vm = metrics_from_predictions(slope*raw+intercept, validation_labels)
        candidate = (vm["rmse"], weights, slope, intercept, vm)
        if selected is None or candidate[0] < selected[0]: selected = candidate
_, weights, slope, intercept, selected_validation = selected
selected_test = metrics_from_predictions(slope*(weights@T)+intercept, test_labels)'''
    new_ensemble='''prior_valid = entity_prior(valid_dataset.df); prior_test = entity_prior(test_dataset.df)
prior_test_metrics = metrics_from_predictions(prior_test, test_labels)
print(f"Train-only entity prior raw -> RMSE={prior_test_metrics['rmse']:.4f} "
      f"CI={prior_test_metrics['ci']:.4f} Pearson={prior_test_metrics['pearson']:.4f}")
validation_predictions.append(prior_valid); test_predictions.append(prior_test)
checkpoint_specs_for_weights = checkpoint_specs + [("Entity prior", None)]
V = np.vstack(validation_predictions); T = np.vstack(test_predictions)
centered = (V - V.mean(axis=1, keepdims=True)).T
target_centered = validation_labels - validation_labels.mean()
from scipy.optimize import nnls
weights, _ = nnls(centered, target_centered)
weights = weights / weights.sum() if weights.sum() > 1e-12 else np.array([1.0,0,0,0])
raw_validation = weights @ V
slope, intercept = fit_affine_calibration(raw_validation, validation_labels)
selected_validation = metrics_from_predictions(slope*raw_validation+intercept, validation_labels)
selected_test = metrics_from_predictions(slope*(weights@T)+intercept, test_labels)'''
    code=once(code,old_ensemble,new_ensemble,"four-source ensemble")
    code=code.replace('zip(checkpoint_specs,weights)','zip(checkpoint_specs_for_weights,weights)')
    code=code.replace('"raw_checkpoint_test_metrics":raw_test_results','"raw_checkpoint_test_metrics":raw_test_results,\n        "entity_prior_test_metrics":prior_test_metrics')

    code=code.replace('print(f"v18.2 GCN + LOGIT_SHIFT={LOGIT_SHIFT:+.1f} — loss = MSE + sparsity + NCI")',
        'print("Optimized KIBA GCN+ESM2 — MSE + ranking + correlation + NCI")')
    code=code.replace('print("v18.2 GCN + LOGIT_SHIFT — TRAINING + EXPLAINABILITY READY")',
        'print("OPTIMIZED KIBA GCN + ESM2 — TRAINING + EXPLAINABILITY READY")')
    code=code.replace('print(f"  LAMBDA_NCI                 : {LAMBDA_NCI}")',
        'print(f"  LAMBDA_NCI                 : {LAMBDA_NCI}")\nprint(f"  LAMBDA_RANK / CORR         : {LAMBDA_RANK} / {LAMBDA_CORR}")\nprint(f"  Identity features          : {len(DRUG_TO_INDEX)} drugs / {len(TARGET_TO_INDEX)} targets, dim={IDENTITY_DIM}")')
    notebook.cells[5].source=code

    diagnostic="".join(notebook.cells[6].source)
    diagnostic=diagnostic.replace('graphs, proteins, labels, px, pm, sequences, smiles = batch',
        'graphs, proteins, labels, px, pm, sequences, smiles, dids, tids = batch')
    diagnostic=diagnostic.replace('net(graphs, proteins, prepadded=(px, pm))',
        'net(graphs, proteins, prepadded=(px, pm), identity_ids=(dids, tids))')
    notebook.cells[6].source=diagnostic

    for explanation_index in (8, 9):
        explanation = notebook.cells[explanation_index].source.replace(
            'fresh = DTIModel(device).to(device)',
            'fresh = DTIModel(device, len(DRUG_TO_INDEX), len(TARGET_TO_INDEX)).to(device)')
        notebook.cells[explanation_index].source = explanation

    for index,cell in enumerate(notebook.cells):
        cell["id"]=f"kiba-best-{index:03d}"
        if cell.cell_type=="code":cell.outputs=[];cell.execution_count=None
    notebook.metadata.kernelspec={"display_name":"KIBA GCN (.venv)","language":"python","name":"kiba-gcn"}
    nbformat.write(notebook,NOTEBOOK)
    print(f"Optimized {NOTEBOOK.name}; prior repaired notebook retained as {BACKUP.name}")

if __name__=="__main__":main()
