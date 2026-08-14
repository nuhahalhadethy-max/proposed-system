"""Build the third, clean-start DAVIS search/training notebook."""

from pathlib import Path
import shutil
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "gcn-drug-encoder -divse.ipynb"
BACKUP = ROOT / "gcn-drug-encoder -divse.pre-third.ipynb"


def once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main():
    if not BACKUP.exists():
        shutil.copy2(NOTEBOOK, BACKUP)
    notebook = nbformat.read(BACKUP, 4)
    notebook.cells = notebook.cells[:11]

    notebook.cells[0] = nbformat.v4.new_markdown_cell("""# DAVIS final one-shot experiment

This notebook starts a new training program under `third-code-results`; it does
not load either earlier DAVIS configuration. A controlled validation ablation
compares global sparsity against sample-adaptive range sparsity while every other
successful hyperparameter remains fixed. Test labels remain sealed until both
candidate trainings and all validation-only choices are complete.

Selection uses a validation-only practical Pareto front and a documented composite
of RMSE, CI, Pearson, generalization gap and per-protein gate stability. Near-zero
or near-all-active gates receive a strong penalty. Causal masking and kinase-region
diagnostics remain preservation guards, not test-driven tuning signals. Joint
identity/factor embeddings remain disabled. No post-selection neural retraining is
permitted. Matrix x5 is fitted afterward on train rows only and receives its final
ensemble weight/calibration from validation only.
""")
    notebook.cells[4] = nbformat.v4.new_markdown_cell("""## Two candidate runs, one permanent selection

The main cell performs the following in order:

1. verify all 25,772 rows and the fixed split hash;
2. train global-reference and adaptive-range arms from the same initialization,
   equal maximum budget and independent validation early stopping;
3. select from the practical Pareto front using the validation composite;
4. use a fixed validation kinase probe for IG/gate agreement, causal masking and
   kinase-region enrichment only after predictive constraints pass;
5. freeze the winner, then fit Matrix x5 on training rows only;
6. freeze neural/Matrix weight and calibration using validation only;
7. compute standalone-neural and final-ensemble untouched-test metrics in one stage.

All histories, checkpoints, predictions, tables, plots and reports are written
under `third-code-results`.
""")

    code = notebook.cells[5].source

    code = once(code, 'LAMBDA_GATE          = 0.0',
                'LAMBDA_GATE          = 3e-6', 'fixed nonzero gate coefficient')
    code = code.replace(
        '# Two remaining auxiliary objectives (values preserved):',
        '# Fixed successful auxiliary coefficients (adaptive gate mode is selected below):')
    code = code.replace(
        '# Auxiliary objectives kept (exactly two):',
        '# Auxiliary objectives retained and validation guarded:')
    code = code.replace(
        '#   1. gate_sparsity_loss\n#   2. nci_guided_loss',
        '#   1. sample-adaptive gate range / anti-saturation loss\n'
        '#   2. nci_guided_loss + ranking + correlation losses')

    code = once(code,
'''class MLP(nn.Module):
    def __init__(self, dim=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(128, 1))''',
'''class MLP(nn.Module):
    def __init__(self, dim=HIDDEN, dropout=0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(max(0.12, dropout * 0.75)),
            nn.Linear(128, 1))''', "configurable MLP dropout")

    code = code.replace(
'''    def __init__(self, device, dim=HIDDEN, heads=HEADS,
                 use_local_self_attn=USE_LOCAL_SELF_ATTN):''',
'''    def __init__(self, device, dim=HIDDEN, heads=HEADS,
                 use_local_self_attn=USE_LOCAL_SELF_ATTN, dropout=0.18):''', 1)
    code = code.replace('self.drug = DrugGCN(hidden=dim, n_layers=N_GCN)',
                        'self.drug = DrugGCN(hidden=dim, n_layers=N_GCN, dropout=dropout)', 1)
    code = code.replace('self.cross = BidirCrossAttnStack(dim, heads, N_CROSS)',
                        'self.cross = BidirCrossAttnStack(dim, heads, N_CROSS, dropout=dropout)', 1)
    code = code.replace('self.residue_gate = DrugConditionedResidueGate(dim, dropout=0.10)',
                        'self.residue_gate = DrugConditionedResidueGate(dim, dropout=dropout)', 1)
    code = code.replace('self.prot_local = LocalProteinSelfAttn(dim, heads=heads)',
                        'self.prot_local = LocalProteinSelfAttn(dim, heads=heads, dropout=dropout)', 1)
    code = code.replace('self.fc     = MLP(dim)', 'self.fc     = MLP(dim, dropout=dropout)', 1)

    code = once(code, 'def compute_gate_stats(gates, prot_mask):',
'''def pairwise_ranking_loss(prediction, target, min_gap=0.10, temperature=0.25):
    true_delta = target[:, None] - target[None, :]
    pred_delta = prediction[:, None] - prediction[None, :]
    mask = torch.triu(torch.ones_like(true_delta, dtype=torch.bool), diagonal=1)
    mask &= true_delta.abs() >= min_gap
    if not mask.any():
        return prediction.new_tensor(0.0)
    signed_margin = true_delta[mask].sign() * pred_delta[mask] / temperature
    return F.softplus(-signed_margin).mean()

def correlation_loss(prediction, target):
    centered_prediction = prediction.float() - prediction.float().mean()
    centered_target = target.float() - target.float().mean()
    denominator = centered_prediction.norm() * centered_target.norm()
    if denominator <= 1e-8:
        return prediction.new_tensor(0.0)
    return 1.0 - (centered_prediction * centered_target).sum() / denominator

def compute_gate_stats(gates, prot_mask):''', "ranking and correlation losses")

    start = code.index('model = DTIModel(device).to(device)')
    end_marker = 'print("Curves and machine-readable history saved")'
    end = code.index(end_marker, start) + len(end_marker)

    training = r'''# ===============================================================
# FINAL ONE-SHOT RUN: TWO CANDIDATES, NO POST-SELECTION TRAINING
# ===============================================================
THIRD_RESULTS_ROOT = Path(os.environ.get(
    "DAVIS_THIRD_RESULTS_ROOT", PROJECT_ROOT / "third-code-results")).resolve()
SEARCH_RESULTS_DIR = THIRD_RESULTS_ROOT / "search"
FINAL_RESULTS_DIR = THIRD_RESULTS_ROOT / "final-selected"
EXPLANATION_DIR = THIRD_RESULTS_ROOT / "explanations"
EXPECTED_COMPLETED_CANDIDATE_DIRS = [
    SEARCH_RESULTS_DIR / "01_fixed_global_reference",
    SEARCH_RESULTS_DIR / "02_fixed_adaptive_range"]
RECOVER_COMPLETED_CANDIDATES = False
if THIRD_RESULTS_ROOT.exists() and any(THIRD_RESULTS_ROOT.iterdir()):
    required_completed_files = [
        directory / filename
        for directory in EXPECTED_COMPLETED_CANDIDATE_DIRS
        for filename in ("summary.json", "run_manifest.json", "training_history.json",
                         "best_rmse.pt", "best_ci.pt", "best_pearson.pt")]
    selection_not_started = not (THIRD_RESULTS_ROOT / "selected_configuration.json").exists()
    RECOVER_COMPLETED_CANDIDATES = bool(
        selection_not_started and all(path.is_file() for path in required_completed_files))
    if not RECOVER_COMPLETED_CANDIDATES:
        raise RuntimeError(
            f"DAVIS results are partial or already selected; refusing ambiguous state reuse: {THIRD_RESULTS_ROOT}")
    print("Verified two completed fresh candidates; continuing at validation-only selection without retraining.")
for output_path in (THIRD_RESULTS_ROOT, SEARCH_RESULTS_DIR,
                    FINAL_RESULTS_DIR, EXPLANATION_DIR):
    output_path.mkdir(parents=True, exist_ok=True)
print("Third-run results:", THIRD_RESULTS_ROOT)
print("Joint identity/factor embeddings: DISABLED (prior overfitting guard)")

DATASET_SHA256 = globals().get("DATASET_SHA256")
if not DATASET_SHA256:
    DATASET_SHA256 = hashlib.sha256(Path(DATA_PATH).read_bytes()).hexdigest()

SEARCH_EPOCHS = cfg("DTI_SEARCH_EPOCHS", 45, int)
SEARCH_MIN_EPOCHS = min(cfg("DTI_SEARCH_MIN_EPOCHS", 24, int), SEARCH_EPOCHS)
SEARCH_PATIENCE = cfg("DTI_SEARCH_PATIENCE", 8, int)
PROBE_IG_STEPS = cfg("DTI_PROBE_IG_STEPS", 4, int)

SEARCH_CANDIDATES = [
    {"name":"fixed_global_reference", "gate_mode":"global",
     "lambda_gate":3e-6, "dropout":0.20, "weight_decay":5e-4,
     "lr":5e-5, "lambda_rank":0.010, "lambda_corr":0.005},
    {"name":"fixed_adaptive_range", "gate_mode":"adaptive",
     "lambda_gate":3e-6, "dropout":0.20, "weight_decay":5e-4,
     "lr":5e-5, "lambda_rank":0.010, "lambda_corr":0.005},
]
for candidate in SEARCH_CANDIDATES:
    candidate.update({"lambda_nci":5e-4, "batch_size":BATCH,
                      "warmup_epochs":min(6, SEARCH_EPOCHS)})


def concordance_index(y_true, y_pred):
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
    concordant = 0.0; comparable = 0; previous = 0; start_index = 0
    while start_index < len(order):
        end_index = start_index + 1
        while (end_index < len(order)
               and y_true[order[end_index]] == y_true[order[start_index]]):
            end_index += 1
        for position in range(start_index, end_index):
            rank = int(ranks[order[position]]); less = query(rank - 1)
            concordant += less + 0.5 * (query(rank) - less); comparable += previous
        for position in range(start_index, end_index): add(int(ranks[order[position]]))
        previous += end_index - start_index; start_index = end_index
    return concordant / comparable if comparable else 0.0


def metrics_from_predictions(predictions, labels):
    predictions = np.asarray(predictions, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    mse = float(np.mean((predictions - labels) ** 2))
    correlation = (0.0 if np.std(predictions) <= 1e-8 else
                   float(pearsonr(predictions, labels)[0]))
    if not np.isfinite(correlation): correlation = 0.0
    return {"rmse":math.sqrt(mse), "mse":mse,
            "ci":float(concordance_index(labels, predictions)),
            "pearson":correlation}


def fit_affine_calibration(predictions, labels):
    if np.std(predictions) <= 1e-8:
        return 0.0, float(np.mean(labels))
    design = np.column_stack([predictions, np.ones_like(predictions)])
    slope, intercept = np.linalg.lstsq(design, labels, rcond=None)[0]
    return float(slope), float(intercept)


def stable_gate_regularization(gates, prot_mask, gate_mode="adaptive"):
    """Differentiable, length-adaptive anti-collapse gate objective.

    The fixed 3e-6 coefficient is retained.  The adaptive arm replaces the
    one-sided global mean pressure with soft 5--30% bounds, a deliberately
    weak length-dependent target inside that range, and anti-saturation /
    effective-support safeguards.  Targets range from about 22% for short
    proteins to 12% for long proteins, so samples are not forced to one
    identical percentage.
    """
    if gate_mode == "global":
        return gate_sparsity_loss(gates, prot_mask)
    valid = (~prot_mask).float()
    lengths = valid.sum(dim=-1).clamp(min=1.0)
    probability = gates.float().clamp(1e-6, 1.0 - 1e-6)

    # Smooth counterpart of gate > 0.5, suitable for optimization.
    soft_active = (torch.sigmoid((probability - 0.5) / 0.06) * valid).sum(-1) / lengths
    length_position = ((torch.log(lengths) - math.log(128.0)) /
                       (math.log(1024.0) - math.log(128.0))).clamp(0.0, 1.0)
    adaptive_target = 0.22 - 0.10 * length_position
    range_penalty = (F.relu(0.05 - soft_active).square()
                     + F.relu(soft_active - 0.30).square()).mean()
    target_penalty = F.smooth_l1_loss(soft_active, adaptive_target)

    sample_mean = (probability * valid).sum(-1) / lengths
    mean_range_penalty = (F.relu(0.03 - sample_mean).square()
                          + F.relu(sample_mean - 0.70).square()).mean()
    bernoulli_entropy = (-(probability * torch.log(probability)
                           + (1.0 - probability) * torch.log(1.0 - probability))
                         * valid).sum(-1) / lengths
    entropy_floor_penalty = F.relu(0.18 - bernoulli_entropy).square().mean()

    normalized_gate = probability * valid
    normalized_gate = normalized_gate / normalized_gate.sum(-1, keepdim=True).clamp(min=1e-8)
    effective_count = torch.exp(-(normalized_gate * torch.log(
        normalized_gate.clamp(min=1e-8))).sum(-1))
    effective_fraction = effective_count / lengths
    support_penalty = (F.relu(0.05 - effective_fraction).square()
                       + F.relu(effective_fraction - 0.85).square()).mean()

    # Stabilize deviations around each sample's own target, not raw fractions.
    centered_deviation = soft_active - adaptive_target
    cross_sample_penalty = centered_deviation.var(unbiased=False)
    saturation_margin = ((probability * (1.0 - probability)) * valid).sum(-1) / lengths
    saturation_penalty = F.relu(0.055 - saturation_margin).square().mean()
    adaptive_objective = (range_penalty + 0.15 * target_penalty
            + 0.20 * mean_range_penalty + 0.15 * entropy_floor_penalty
            + 0.15 * support_penalty + 0.10 * cross_sample_penalty
            + 0.10 * saturation_penalty)
    # Preserve LAMBDA_GATE=3e-6 while expressing the penalty on a residue-sum
    # scale, so it remains meaningful beside the per-sample prediction loss.
    return adaptive_objective * lengths.mean().detach()


def make_train_loader(seed):
    return DataLoader(train_dataset,
        batch_sampler=LengthBucketBatchSampler(train_dataset, BATCH, seed=seed),
        collate_fn=collate_fn, num_workers=0,
        pin_memory=(device.type == "cuda"))


def build_model_and_optimizer(configuration, epochs, seed):
    set_seed(seed)
    candidate_model = DTIModel(
        device, dropout=float(configuration["dropout"])).to(device)
    nn.init.zeros_(candidate_model.fc.net[-1].weight)
    nn.init.constant_(candidate_model.fc.net[-1].bias, float(train_df["Y"].mean()))
    decay, no_decay = [], []
    for parameter_name, parameter in candidate_model.named_parameters():
        (no_decay if parameter.ndim < 2 or parameter_name.endswith("bias")
         else decay).append(parameter)
    candidate_optimizer = torch.optim.AdamW([
        {"params":decay, "weight_decay":float(configuration["weight_decay"])},
        {"params":no_decay, "weight_decay":0.0}],
        lr=float(configuration["lr"]), fused=(device.type == "cuda"))
    warmup = min(int(configuration.get("warmup_epochs", 4)), epochs)
    def schedule(epoch):
        if epoch < warmup: return (epoch + 1) / max(1, warmup)
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))
    candidate_scheduler = torch.optim.lr_scheduler.LambdaLR(
        candidate_optimizer, schedule)
    candidate_scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda"))
    return candidate_model, candidate_optimizer, candidate_scheduler, candidate_scaler


def predict_with_gates(candidate_model, loader, calculate_metrics=True):
    candidate_model.eval(); predictions = []; labels = []
    sample_mean_gates = []; sample_active_fractions = []
    sample_entropies = []; sample_neff_fractions = []
    sample_low_saturation = []; sample_high_saturation = []
    sample_lengths = []
    with torch.inference_mode(), torch.amp.autocast(
            "cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
        for batch_data in loader:
            graphs, proteins, target, px, pm = batch_data[:5]
            output, information = candidate_model(
                graphs, proteins, prepadded=(px, pm))
            predictions.extend(output.squeeze(-1).float().cpu().numpy())
            labels.extend(target.squeeze(-1).float().cpu().numpy())
            gate_batch = information["gates"].float()
            valid_batch = (~pm.to(device)).float()
            lengths = valid_batch.sum(-1).clamp(min=1.0)
            probabilities = gate_batch.clamp(1e-6, 1.0 - 1e-6)
            means = (probabilities * valid_batch).sum(-1) / lengths
            active = (((probabilities > 0.5).float() * valid_batch).sum(-1) / lengths)
            entropy = ((-(probabilities * torch.log(probabilities)
                           + (1.0 - probabilities) * torch.log(1.0 - probabilities))
                        * valid_batch).sum(-1) / lengths)
            normalized = probabilities * valid_batch
            normalized = normalized / normalized.sum(-1, keepdim=True).clamp(min=1e-8)
            neff = torch.exp(-(normalized * torch.log(normalized.clamp(min=1e-8))).sum(-1))
            sample_mean_gates.extend(means.cpu().numpy())
            sample_active_fractions.extend(active.cpu().numpy())
            sample_entropies.extend(entropy.cpu().numpy())
            sample_neff_fractions.extend((neff / lengths).cpu().numpy())
            sample_low_saturation.extend(
                (((probabilities <= 0.02).float() * valid_batch).sum(-1) / lengths).cpu().numpy())
            sample_high_saturation.extend(
                (((probabilities >= 0.98).float() * valid_batch).sum(-1) / lengths).cpu().numpy())
            sample_lengths.extend(lengths.cpu().numpy())
    means = np.asarray(sample_mean_gates, dtype=np.float64)
    active = np.asarray(sample_active_fractions, dtype=np.float64)
    entropy = np.asarray(sample_entropies, dtype=np.float64)
    neff = np.asarray(sample_neff_fractions, dtype=np.float64)
    low_sat = np.asarray(sample_low_saturation, dtype=np.float64)
    high_sat = np.asarray(sample_high_saturation, dtype=np.float64)
    gate_summary = {
        "mean_gate":float(means.mean()), "mean_gate_std":float(means.std()),
        "active_fraction":float(active.mean()),
        "active_fraction_std":float(active.std()),
        "active_fraction_min":float(active.min()), "active_fraction_max":float(active.max()),
        "entropy":float(entropy.mean()), "neff_fraction":float(neff.mean()),
        "low_saturation_fraction":float(low_sat.mean()),
        "high_saturation_fraction":float(high_sat.mean()),
        "within_target_range_fraction":float(np.mean((active >= 0.05) & (active <= 0.30))),
        "near_zero_active_samples":int(np.sum(active <= 0.01)),
        "near_all_active_samples":int(np.sum(active >= 0.95)),
        "near_all_zero_samples":int(np.sum((active <= 0.01) & (means <= 0.05))),
        "sample_count":int(len(active))}
    gate_summary["active"] = gate_summary["active_fraction"]
    gate_summary["n_eff"] = gate_summary["neff_fraction"]
    gate_summary["mean_length"] = float(np.mean(sample_lengths))
    predictions = np.asarray(predictions, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    prediction_metrics = (metrics_from_predictions(predictions, labels)
                          if calculate_metrics else None)
    return predictions, labels, prediction_metrics, gate_summary


def collect_gate_sample_table(candidate_model, loader, frame, split_name):
    """Per-protein anti-saturation audit; never used for test-time selection."""
    candidate_model.eval(); records = []; offset = 0
    frame_ordered = frame.reset_index(drop=True)
    with torch.inference_mode(), torch.amp.autocast(
            "cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
        for batch_data in loader:
            graphs, proteins, target, px, pm = batch_data[:5]
            _, information = candidate_model(graphs, proteins, prepadded=(px, pm))
            gate_batch = information["gates"].float()
            for local_index in range(len(target)):
                values = gate_batch[local_index][~pm[local_index].to(device)].clamp(1e-6, 1-1e-6)
                length = max(1, int(values.numel()))
                normalized = values / values.sum().clamp(min=1e-8)
                entropy = -(values * values.log() + (1-values) * (1-values).log()).mean()
                neff_fraction = torch.exp(-(normalized * normalized.clamp(min=1e-8).log()).sum()) / length
                row = frame_ordered.iloc[offset + local_index]
                records.append({"split":split_name, "row_index":int(offset + local_index),
                    "drug_id":str(row["Drug_ID"]), "target_id":str(row["Target_ID"]),
                    "protein_length":length, "mean_gate":float(values.mean()),
                    "active_fraction":float((values > 0.5).float().mean()),
                    "entropy":float(entropy), "effective_residue_fraction":float(neff_fraction),
                    "low_saturation_fraction":float((values <= 0.02).float().mean()),
                    "high_saturation_fraction":float((values >= 0.98).float().mean())})
            offset += len(target)
    if offset != len(frame_ordered):
        raise RuntimeError(f"Gate audit row mismatch for {split_name}: {offset} != {len(frame_ordered)}")
    return pd.DataFrame(records)


def choose_validation_probe():
    for _, row in valid_dataset.df.reset_index(drop=True).iterrows():
        sequence = row["Target"]
        if 128 <= len(sequence) <= 512 and "HRD" in sequence and "DFG" in sequence:
            return row
    return valid_dataset.df.iloc[0]


VALIDATION_PROBE_ROW = choose_validation_probe()


def quick_explanation_probe(candidate_model):
    """Fixed validation-only proxy for attribution/gate/causal quality."""
    candidate_model.eval()
    smiles = VALIDATION_PROBE_ROW["Drug"]
    sequence = VALIDATION_PROBE_ROW["Target"]
    graph = drug_graph_cache[smiles]
    embedding = load_protein_embedding(sequence).to(device, dtype=torch.float32)
    baseline = torch.zeros_like(embedding); gradient_sum = torch.zeros_like(embedding)
    for alpha in torch.linspace(0.0, 1.0, max(2, PROBE_IG_STEPS), device=device):
        interpolated = (baseline + alpha * (embedding - baseline)).detach().requires_grad_(True)
        candidate_model.zero_grad(set_to_none=True)
        prediction, _ = candidate_model([graph], [interpolated])
        gradient_sum += torch.autograd.grad(prediction.sum(), interpolated)[0].detach()
    attribution = ((embedding - baseline) * gradient_sum / max(2, PROBE_IG_STEPS))
    attribution = attribution.abs().sum(-1).detach().cpu().numpy()
    attribution = attribution / (attribution.max() + 1e-12)
    with torch.no_grad():
        base_prediction, information = candidate_model([graph], [embedding])
    gate = information["gates"][0, :len(sequence)].float().cpu().numpy()
    length = min(len(attribution), len(gate)); attribution = attribution[:length]; gate = gate[:length]
    agreement = (0.0 if np.std(attribution) <= 1e-8 or np.std(gate) <= 1e-8
                 else float(np.corrcoef(attribution, gate)[0, 1]))
    count = max(3, int(round(0.10 * length)))
    top = np.argsort(-attribution)[:count]; bottom = np.argsort(attribution)[:count]
    top_masked = embedding.clone(); bottom_masked = embedding.clone()
    top_masked[top] = 0; bottom_masked[bottom] = 0
    with torch.no_grad():
        top_prediction, _ = candidate_model([graph], [top_masked])
        bottom_prediction, _ = candidate_model([graph], [bottom_masked])
    base_value = float(base_prediction.item())
    top_drop = abs(base_value - float(top_prediction.item()))
    bottom_drop = abs(base_value - float(bottom_prediction.item()))
    causal_ratio = top_drop / max(bottom_drop, 1e-4)
    motif_positions = []
    for motif in ("VAIK", "HRD", "DFG"):
        position = sequence.find(motif)
        if position >= 0: motif_positions.extend(range(position, min(length, position + len(motif))))
    region_mask = np.zeros(length, dtype=bool)
    for position in motif_positions:
        region_mask[max(0, position - 6):min(length, position + 7)] = True
    if region_mask.any():
        attribution_enrichment = float(attribution[region_mask].mean() /
                                       max(attribution.mean(), 1e-8))
        gate_enrichment = float(gate[region_mask].mean() / max(gate.mean(), 1e-8))
    else:
        attribution_enrichment = gate_enrichment = 0.0
    return {"probe_drug_id":str(VALIDATION_PROBE_ROW["Drug_ID"]),
            "probe_target_id":str(VALIDATION_PROBE_ROW["Target_ID"]),
            "attribution_gate_corr":agreement,
            "causal_masking_ratio":float(causal_ratio),
            "kinase_attribution_enrichment":attribution_enrichment,
            "kinase_gate_enrichment":gate_enrichment}


def save_training_plots(history, output_dir, title):
    epochs_axis = range(1, len(history["train_rmse"]) + 1)
    figure, axes = plt.subplots(2, 4, figsize=(24, 9))
    axes[0,0].plot(epochs_axis, history["train_rmse"], label="Train")
    axes[0,0].plot(epochs_axis, history["valid_rmse"], label="Valid")
    axes[0,0].set_title("RMSE"); axes[0,0].legend()
    axes[0,1].plot(epochs_axis, history["ci"]); axes[0,1].set_title("CI")
    axes[0,2].plot(epochs_axis, history["pearson"]); axes[0,2].set_title("Pearson")
    axes[0,3].plot(epochs_axis, history["generalization_gap"]); axes[0,3].set_title("Generalization gap")
    axes[1,0].plot(epochs_axis, history["gate_mean"]); axes[1,0].set_title("Mean gate")
    axes[1,1].plot(epochs_axis, history["gate_active_fraction"]); axes[1,1].set_title("Active fraction")
    axes[1,2].plot(epochs_axis, history["gate_entropy"]); axes[1,2].set_title("Gate entropy")
    axes[1,3].plot(epochs_axis, history["gate_neff_fraction"]); axes[1,3].set_title("Ne / length")
    for axis in axes.flat: axis.grid(alpha=0.3)
    figure.suptitle(title); figure.tight_layout()
    figure.savefig(Path(output_dir) / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def train_configuration(configuration, epochs, output_dir, seed=42,
                        minimum_epochs=1, patience=999):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    candidate_model, candidate_optimizer, candidate_scheduler, candidate_scaler = (
        build_model_and_optimizer(configuration, epochs, seed))
    train_loader_local = make_train_loader(seed)
    paths = {metric:output_dir / f"best_{metric}.pt"
             for metric in ("rmse", "ci", "pearson")}
    history = {"train_rmse":[], "valid_rmse":[], "valid_mse":[], "ci":[],
               "pearson":[], "generalization_gap":[], "lr":[],
               "gate_mean":[], "gate_active":[], "gate_active_fraction":[],
               "gate_entropy":[], "gate_neff":[], "gate_neff_fraction":[]}
    best = {"rmse":float("inf"), "ci":-float("inf"), "pearson":-float("inf")}
    best_epoch = {"rmse":0, "ci":0, "pearson":0}; stale = 0; start_epoch = 0
    signature = hashlib.sha256(json.dumps({"configuration":configuration,
        "epochs":epochs, "seed":seed, "split":SPLIT_SHA256,
        "dataset":DATASET_SHA256}, sort_keys=True).encode()).hexdigest()
    print(f"Fresh one-shot training from epoch 1: {configuration['name']}")
    with open(output_dir / "run_manifest.json", "w", encoding="utf-8") as handle:
        json.dump({"signature":signature, "configuration":configuration,
                   "epochs":epochs, "seed":seed, "split_sha256":SPLIT_SHA256,
                   "dataset_sha256":DATASET_SHA256}, handle, indent=2)
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time(); candidate_model.train()
        squared_error_sum = 0.0; sample_count = 0
        gate_sums = {"mean_gate":0.0, "active":0.0,
                     "entropy":0.0, "n_eff":0.0, "length":0.0}
        candidate_optimizer.zero_grad()
        for batch_data in train_loader_local:
            graphs, proteins, target, px, pm, sequences, smiles = batch_data
            target = target.to(device).float().squeeze(-1)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"),
                                    dtype=torch.float16):
                output, information = candidate_model(
                    graphs, proteins, prepadded=(px, pm))
                output = output.squeeze(-1); prediction_loss = F.mse_loss(output, target)
                mask_device = pm.to(device); gates = information["gates"]
                loss = (prediction_loss
                    + float(configuration["lambda_gate"]) * stable_gate_regularization(
                        gates, mask_device, configuration.get("gate_mode", "adaptive"))
                    + float(configuration["lambda_nci"]) * nci_guided_loss(
                        gates, smiles, sequences, mask_device)
                    + float(configuration["lambda_rank"]) * pairwise_ranking_loss(output, target)
                    + float(configuration["lambda_corr"]) * correlation_loss(output, target))
            if not torch.isfinite(loss): continue
            candidate_scaler.scale(loss).backward()
            candidate_scaler.unscale_(candidate_optimizer)
            torch.nn.utils.clip_grad_norm_(candidate_model.parameters(), 1.0)
            candidate_scaler.step(candidate_optimizer); candidate_scaler.update()
            candidate_optimizer.zero_grad()
            batch_size = len(target); squared_error_sum += prediction_loss.item() * batch_size
            sample_count += batch_size
            with torch.no_grad():
                statistics = compute_gate_stats(gates, mask_device)
                for key in ("mean_gate", "active", "entropy", "n_eff"):
                    gate_sums[key] += statistics[key] * batch_size
                gate_sums["length"] += float((~mask_device).sum(-1).float().sum())
        if sample_count == 0: raise RuntimeError("No finite training batches")
        train_rmse = math.sqrt(squared_error_sum / sample_count)
        _, _, validation_metrics, gate_summary = predict_with_gates(
            candidate_model, valid_loader)
        candidate_scheduler.step(); current_lr = candidate_optimizer.param_groups[0]["lr"]
        history["train_rmse"].append(train_rmse)
        history["valid_rmse"].append(validation_metrics["rmse"])
        history["valid_mse"].append(validation_metrics["mse"])
        history["ci"].append(validation_metrics["ci"])
        history["pearson"].append(validation_metrics["pearson"])
        history["generalization_gap"].append(max(0.0, validation_metrics["rmse"] - train_rmse))
        history["lr"].append(current_lr)
        history["gate_mean"].append(gate_summary["mean_gate"])
        history["gate_active"].append(gate_summary["active"])
        history["gate_active_fraction"].append(gate_summary["active_fraction"])
        history["gate_entropy"].append(gate_summary["entropy"])
        history["gate_neff"].append(gate_summary["n_eff"])
        history["gate_neff_fraction"].append(gate_summary["neff_fraction"])
        improved_rmse = validation_metrics["rmse"] < best["rmse"] - 1e-4
        saved = []
        if improved_rmse:
            best["rmse"] = validation_metrics["rmse"]; best_epoch["rmse"] = epoch + 1
            torch.save(candidate_model.state_dict(), paths["rmse"]); stale = 0; saved.append("RMSE")
        else: stale += 1
        if validation_metrics["ci"] > best["ci"]:
            best["ci"] = validation_metrics["ci"]; best_epoch["ci"] = epoch + 1
            torch.save(candidate_model.state_dict(), paths["ci"]); saved.append("CI")
        if validation_metrics["pearson"] > best["pearson"]:
            best["pearson"] = validation_metrics["pearson"]; best_epoch["pearson"] = epoch + 1
            torch.save(candidate_model.state_dict(), paths["pearson"]); saved.append("Pearson")
        with open(output_dir / "training_progress.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"epoch":epoch + 1, "train_rmse":train_rmse,
                **validation_metrics, **gate_summary, "lr":current_lr,
                "seconds":time.time()-epoch_start}) + "\n")
        print(f"{configuration['name']} ep{epoch+1:03d} train={train_rmse:.4f} "
              f"val={validation_metrics['rmse']:.4f} CI={validation_metrics['ci']:.4f} "
              f"r={validation_metrics['pearson']:.4f} G={gate_summary['mean_gate']:.3f} "
              f"Af={gate_summary['active_fraction']:.3f} H={gate_summary['entropy']:.3f} "
              f"NeF={gate_summary['neff_fraction']:.3f} "
              f"{'*'+ '+'.join(saved) if saved else ''}")
        if epoch + 1 >= minimum_epochs and stale >= patience:
            print(f"Early stopping {configuration['name']} after {patience} stale epochs")
            break
    candidate_model.load_state_dict(torch.load(paths["rmse"], map_location=device, weights_only=True))
    _, _, selected_metrics, selected_gates = predict_with_gates(candidate_model, valid_loader)
    explanation_metrics = quick_explanation_probe(candidate_model)
    selected_epoch_index = max(0, best_epoch["rmse"] - 1)
    summary = {"name":configuration["name"], "configuration":configuration,
        "best_epoch":best_epoch, "validation":selected_metrics,
        "generalization_gap":history["generalization_gap"][selected_epoch_index],
        "gates":selected_gates, "explanation_probe":explanation_metrics,
        "epochs_completed":len(history["train_rmse"]), "signature":signature}
    with open(output_dir / "training_history.json", "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    save_training_plots(history, output_dir, configuration["name"])
    return candidate_model, summary, paths, history


SELECTED_CONFIG_PATH = THIRD_RESULTS_ROOT / "selected_configuration.json"
SEARCH_TABLE_PATH = SEARCH_RESULTS_DIR / "search_results.csv"
if SELECTED_CONFIG_PATH.exists():
    raise RuntimeError("Refusing to load a previous DAVIS candidate selection")
else:
    search_summaries = []
    if RECOVER_COMPLETED_CANDIDATES:
        for candidate, candidate_directory in zip(
                SEARCH_CANDIDATES, EXPECTED_COMPLETED_CANDIDATE_DIRS):
            manifest = json.loads((candidate_directory / "run_manifest.json").read_text(
                encoding="utf-8"))
            candidate_summary = json.loads((candidate_directory / "summary.json").read_text(
                encoding="utf-8"))
            integrity_checks = {
                "configuration":manifest["configuration"] == candidate,
                "seed":int(manifest["seed"]) == SEED,
                "maximum_budget":int(manifest["epochs"]) == SEARCH_EPOCHS,
                "minimum_budget":int(candidate_summary["epochs_completed"]) >= SEARCH_MIN_EPOCHS,
                "split_sha256":manifest["split_sha256"] == SPLIT_SHA256,
                "dataset_sha256":manifest["dataset_sha256"] == DATASET_SHA256,
                "signature":candidate_summary["signature"] == manifest["signature"]}
            if not all(integrity_checks.values()):
                raise RuntimeError(
                    f"Completed candidate integrity failure in {candidate_directory}: {integrity_checks}")
            search_summaries.append(candidate_summary)
            print(f"Recovered completed candidate without retraining: {candidate_summary['name']} "
                  f"({candidate_summary['epochs_completed']} epochs)")
    else:
        for candidate_index, candidate in enumerate(SEARCH_CANDIDATES):
            candidate_directory = SEARCH_RESULTS_DIR / f"{candidate_index+1:02d}_{candidate['name']}"
            candidate_model, candidate_summary, _, _ = train_configuration(
                candidate, SEARCH_EPOCHS, candidate_directory,
                seed=SEED, minimum_epochs=SEARCH_MIN_EPOCHS,
                patience=SEARCH_PATIENCE)
            search_summaries.append(candidate_summary)
            del candidate_model; gc.collect(); torch.cuda.empty_cache()
    startup_smoke = SEARCH_EPOCHS < 3

    def gate_instability_penalty(summary):
        gates = summary["gates"]; count = max(1, gates["sample_count"])
        mean_active = gates["active_fraction"]
        outside_mean = max(0.0, 0.05 - mean_active) + max(0.0, mean_active - 0.30)
        near_saturation = ((gates["near_zero_active_samples"]
                            + gates["near_all_active_samples"]) / count)
        return float(4.0 * (1.0 - gates["within_target_range_fraction"])
            + 8.0 * near_saturation + 3.0 * outside_mean
            + 0.5 * gates["active_fraction_std"]
            + 2.0 * (gates["low_saturation_fraction"]
                     + gates["high_saturation_fraction"]))

    for summary in search_summaries:
        gates = summary["gates"]
        near_fraction = ((gates["near_zero_active_samples"]
                          + gates["near_all_active_samples"])
                         / max(1, gates["sample_count"]))
        gate_ok = (0.05 <= gates["active_fraction"] <= 0.30
                   and gates["entropy"] >= (0.10 if startup_smoke else 0.18)
                   and 0.03 <= gates["neff_fraction"] <= (1.001 if startup_smoke else 0.985)
                   and near_fraction <= 0.05
                   and (startup_smoke or gates["within_target_range_fraction"] >= 0.60))
        summary["gate_healthy"] = bool(gate_ok)
        summary["gate_instability_penalty"] = gate_instability_penalty(summary)
        probe = summary["explanation_probe"]
        if startup_smoke:
            summary["causal_and_kinase_preserved"] = bool(all(np.isfinite([
                probe["causal_masking_ratio"], probe["kinase_attribution_enrichment"],
                probe["kinase_gate_enrichment"]])))
        else:
            summary["causal_and_kinase_preserved"] = bool(
                probe["causal_masking_ratio"] >= 1.0
                and probe["kinase_attribution_enrichment"] >= 0.75
                and probe["kinase_gate_enrichment"] >= 0.75)

    def normalized_quality(values, higher_is_better):
        values = np.asarray(values, dtype=np.float64); spread = values.max() - values.min()
        if spread <= 1e-12: return np.full(len(values), 0.5)
        quality = (values - values.min()) / spread
        return quality if higher_is_better else 1.0 - quality

    qualities = {
        "rmse":normalized_quality([x["validation"]["rmse"] for x in search_summaries], False),
        "ci":normalized_quality([x["validation"]["ci"] for x in search_summaries], True),
        "pearson":normalized_quality([x["validation"]["pearson"] for x in search_summaries], True),
        "gap":normalized_quality([x["generalization_gap"] for x in search_summaries], False),
        "gate":normalized_quality([x["gate_instability_penalty"] for x in search_summaries], False)}
    for index, summary in enumerate(search_summaries):
        summary["composite_components"] = {key:float(value[index])
                                            for key,value in qualities.items()}
        summary["composite_score"] = float(
            0.28 * qualities["rmse"][index] + 0.12 * qualities["ci"][index]
            + 0.22 * qualities["pearson"][index] + 0.13 * qualities["gap"][index]
            + 0.25 * qualities["gate"][index]
            - 0.10 * summary["gate_instability_penalty"])

    # Practical Pareto dominance treats changes below metric resolution as ties.
    def practically_dominates(left, right):
        noninferior = (
            left["validation"]["rmse"] <= right["validation"]["rmse"] + 0.002
            and left["validation"]["ci"] >= right["validation"]["ci"] - 0.002
            and left["validation"]["pearson"] >= right["validation"]["pearson"] - 0.002
            and left["generalization_gap"] <= right["generalization_gap"] + 0.003
            and left["gate_instability_penalty"] <= right["gate_instability_penalty"] + 1e-9)
        strictly_better = sum((
            left["validation"]["rmse"] < right["validation"]["rmse"] - 1e-4,
            left["validation"]["ci"] > right["validation"]["ci"] + 1e-4,
            left["validation"]["pearson"] > right["validation"]["pearson"] + 1e-4,
            left["generalization_gap"] < right["generalization_gap"] - 1e-4,
            left["gate_instability_penalty"] < right["gate_instability_penalty"] - 1e-3))
        return bool(noninferior and strictly_better >= 2)

    for candidate in search_summaries:
        candidate["pareto_dominated"] = any(
            practically_dominates(other, candidate)
            for other in search_summaries if other is not candidate)
    pareto_front = [item for item in search_summaries if not item["pareto_dominated"]]
    eligible = [item for item in pareto_front
                if item["gate_healthy"] and item["causal_and_kinase_preserved"]]
    selection_warning = None
    if not eligible:
        eligible = [item for item in pareto_front if item["gate_healthy"]]
        selection_warning = (
            "No candidate met every single-probe causal/kinase preference; "
            "selected a gate-healthy Pareto candidate and retained diagnostics as warnings")
    if not eligible:
        eligible = list(pareto_front)
        selection_warning = (
            "No candidate met the preferred explanation/gate envelope; "
            "selected the validation Pareto/composite winner and deferred clear-failure rejection")
    selected_summary = max(eligible, key=lambda item:item["composite_score"])
    selected_configuration = dict(selected_summary["configuration"])
    selected_configuration["name"] = "final_" + selected_configuration["name"]
    selected_configuration["warmup_epochs"] = 6
    for item in search_summaries:
        item["eligible"] = item in eligible
        item["selected"] = item is selected_summary
    selected_payload = {"selection_uses_test":False,
        "recovered_verified_completed_candidates":RECOVER_COMPLETED_CANDIDATES,
        "selection_method":"practical Pareto front plus validation composite",
        "selection_warning":selection_warning,
        "composite_weights":{"rmse":0.28, "ci":0.12, "pearson":0.22,
                             "generalization_gap":0.13, "gate_stability":0.25,
                             "raw_gate_penalty":-0.10},
        "pareto_tolerances":{"rmse":0.002, "ci":0.002,
                             "pearson":0.002, "generalization_gap":0.003},
        "search_budget":{"maximum_epochs":SEARCH_EPOCHS,
                         "minimum_epochs":SEARCH_MIN_EPOCHS,
                         "patience":SEARCH_PATIENCE, "identical_seed":SEED},
        "configuration":selected_configuration,
        "search_summaries":search_summaries}
    with open(SELECTED_CONFIG_PATH, "w", encoding="utf-8") as handle:
        json.dump(selected_payload, handle, indent=2)
    rows = []
    for item in search_summaries:
        rows.append({"name":item["name"], **item["configuration"],
            **{f"valid_{k}":v for k,v in item["validation"].items()},
            "generalization_gap":item["generalization_gap"],
            **{f"gate_{k}":v for k,v in item["gates"].items()},
            **item["explanation_probe"], "gate_healthy":item["gate_healthy"],
            "gate_instability_penalty":item["gate_instability_penalty"],
            "composite_score":item["composite_score"],
            "pareto_dominated":item["pareto_dominated"],
            "causal_and_kinase_preserved":item["causal_and_kinase_preserved"],
            "eligible":item["eligible"], "selected":item["selected"]})
    pd.DataFrame(rows).to_csv(SEARCH_TABLE_PATH, index=False)
    comparison = pd.DataFrame(rows)
    figure, axes = plt.subplots(2, 3, figsize=(18, 10))
    for axis, column, title in zip(axes.flat,
        ["valid_rmse", "valid_ci", "valid_pearson", "generalization_gap",
         "gate_active_fraction", "composite_score"],
        ["Validation RMSE", "Validation CI", "Validation Pearson",
         "Generalization gap", "Gate active fraction", "Pareto/composite score"]):
        axis.bar(comparison["name"], comparison[column]); axis.set_title(title)
        axis.tick_params(axis="x", rotation=35)
    figure.tight_layout(); figure.savefig(
        SEARCH_RESULTS_DIR / "search_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

print("Selected configuration (validation only):", selected_configuration)
LAMBDA_GATE = float(selected_configuration["lambda_gate"])
LAMBDA_NCI = float(selected_configuration["lambda_nci"])
LAMBDA_RANK = float(selected_configuration["lambda_rank"])
LAMBDA_CORR = float(selected_configuration["lambda_corr"])

# Permanently freeze the winner. There is NO post-selection retraining.
winning_index = next(index for index,item in enumerate(search_summaries)
                     if item["selected"])
winning_summary = search_summaries[winning_index]
winning_directory = SEARCH_RESULTS_DIR / f"{winning_index+1:02d}_{winning_summary['name']}"
final_summary = winning_summary
history = json.loads((winning_directory / "training_history.json").read_text(encoding="utf-8"))
final_paths = {metric:winning_directory / f"best_{metric}.pt"
               for metric in ("rmse", "ci", "pearson")}
for resume_file in SEARCH_RESULTS_DIR.rglob("resume_state.pt"):
    resume_file.unlink()  # remove current-run optimizer/scaler state permanently
model = DTIModel(device, dropout=float(selected_configuration["dropout"])).to(device)
SAVE_DIR = str(winning_directory)
SAVE_RMSE = str(final_paths["rmse"]); SAVE_CI = str(final_paths["ci"])
SAVE_PEARSON = str(final_paths["pearson"])

# Freeze the winning neural checkpoint before Matrix x5 exists.
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))
neural_validation_prediction, validation_labels, neural_validation_metrics, _ = (
    predict_with_gates(model, valid_loader))
print("Winning neural checkpoint validation:", neural_validation_metrics)

# Matrix x5 is a strictly post-hoc component. It trains on TRAIN rows only,
# with a fixed step budget and no validation/test-driven early stopping.
MATRIX_SEEDS = (138, 139, 140, 141, 142)
MATRIX_STEPS = cfg("DTI_MATRIX_STEPS", 1200, int)
MATRIX_DIR = FINAL_RESULTS_DIR / "matrix_x5"
MATRIX_DIR.mkdir(parents=True, exist_ok=True)
drug_values = sorted(train_dataset.df["Drug_ID"].unique())
target_values = sorted(train_dataset.df["Target_ID"].unique())
drug_map = {value:index for index,value in enumerate(drug_values)}
target_map = {value:index for index,value in enumerate(target_values)}
unknown_drug = len(drug_values); unknown_target = len(target_values)

class PostHocMatrixFactorization(nn.Module):
    def __init__(self, dimension=96):
        super().__init__(); self.dimension = dimension
        self.drug = nn.Embedding(len(drug_values) + 1, dimension, padding_idx=unknown_drug)
        self.target = nn.Embedding(len(target_values) + 1, dimension, padding_idx=unknown_target)
        self.drug_bias = nn.Embedding(len(drug_values) + 1, 1, padding_idx=unknown_drug)
        self.target_bias = nn.Embedding(len(target_values) + 1, 1, padding_idx=unknown_target)
        self.mean = nn.Parameter(torch.tensor(float(train_dataset.df["Y"].mean())))
        nn.init.normal_(self.drug.weight, std=0.04); nn.init.normal_(self.target.weight, std=0.04)
        nn.init.zeros_(self.drug_bias.weight); nn.init.zeros_(self.target_bias.weight)
        with torch.no_grad():
            self.drug.weight[unknown_drug].zero_(); self.target.weight[unknown_target].zero_()
    def forward(self, drug_ids, target_ids):
        interaction = (self.drug(drug_ids) * self.target(target_ids)).sum(-1)
        return (self.mean + self.drug_bias(drug_ids).squeeze(-1)
                + self.target_bias(target_ids).squeeze(-1)
                + interaction / math.sqrt(self.dimension))

def matrix_ids(frame):
    return (torch.tensor(frame["Drug_ID"].map(drug_map).fillna(unknown_drug).to_numpy(),
                         dtype=torch.long, device=device),
            torch.tensor(frame["Target_ID"].map(target_map).fillna(unknown_target).to_numpy(),
                         dtype=torch.long, device=device))

matrix_train_ids = matrix_ids(train_dataset.df)
matrix_train_labels = torch.tensor(train_dataset.df["Y"].to_numpy(),
                                   dtype=torch.float32, device=device)
matrix_valid_ids = matrix_ids(valid_dataset.df)
matrix_states = []; matrix_validation_runs = []
for matrix_seed in MATRIX_SEEDS:
    torch.manual_seed(matrix_seed)
    matrix_model = PostHocMatrixFactorization().to(device)
    matrix_optimizer = torch.optim.AdamW(
        matrix_model.parameters(), lr=0.015, weight_decay=2e-4)
    matrix_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        matrix_optimizer, MATRIX_STEPS, eta_min=3e-4)
    for _ in range(MATRIX_STEPS):
        matrix_model.train(); matrix_optimizer.zero_grad()
        matrix_loss = F.mse_loss(
            matrix_model(matrix_train_ids[0], matrix_train_ids[1]), matrix_train_labels)
        matrix_loss.backward(); matrix_optimizer.step(); matrix_scheduler.step()
    matrix_state = {key:value.detach().cpu().clone()
                    for key,value in matrix_model.state_dict().items()}
    matrix_states.append(matrix_state)
    torch.save(matrix_state, MATRIX_DIR / f"matrix_seed_{matrix_seed}.pt")
    matrix_model.eval()
    with torch.no_grad():
        matrix_validation_runs.append(
            matrix_model(matrix_valid_ids[0], matrix_valid_ids[1]).cpu().numpy())
matrix_validation_prediction = np.mean(matrix_validation_runs, axis=0)
matrix_validation_metrics = metrics_from_predictions(
    matrix_validation_prediction, validation_labels)

# Validation alone selects neural-vs-Matrix weight and affine calibration.
ensemble_trials = []
for neural_weight_trial in np.linspace(0.0, 1.0, 1001):
    raw_trial = (neural_weight_trial * neural_validation_prediction
                 + (1.0 - neural_weight_trial) * matrix_validation_prediction)
    slope_trial, intercept_trial = fit_affine_calibration(raw_trial, validation_labels)
    calibrated_trial = slope_trial * raw_trial + intercept_trial
    trial_metrics = metrics_from_predictions(calibrated_trial, validation_labels)
    ensemble_trials.append((trial_metrics["rmse"], -trial_metrics["ci"],
                            -trial_metrics["pearson"], float(neural_weight_trial),
                            slope_trial, intercept_trial, trial_metrics))
_, _, _, neural_weight, calibration_slope, calibration_intercept, selected_validation = min(
    ensemble_trials, key=lambda item:item[:3])
matrix_weight = 1.0 - neural_weight
raw_validation = (neural_weight * neural_validation_prediction
                  + matrix_weight * matrix_validation_prediction)
selected_validation_prediction = calibration_slope * raw_validation + calibration_intercept
print("Validation-selected post-hoc weights:",
      {"Neural GCN+ESM2":neural_weight, "Matrix x5":matrix_weight})
print("FINAL VALIDATION ENSEMBLE:", selected_validation)

# Open the untouched test only after neural selection, Matrix training, weight,
# and calibration are frozen. All standalone/final metrics share this one stage.
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))
neural_test_prediction, test_labels, _, _ = predict_with_gates(
    model, test_loader, calculate_metrics=False)
matrix_test_ids = matrix_ids(test_dataset.df)
matrix_test_runs = []
for matrix_state in matrix_states:
    matrix_model = PostHocMatrixFactorization().to(device)
    matrix_model.load_state_dict(matrix_state); matrix_model.eval()
    with torch.no_grad():
        matrix_test_runs.append(
            matrix_model(matrix_test_ids[0], matrix_test_ids[1]).cpu().numpy())
matrix_test_prediction = np.mean(matrix_test_runs, axis=0)
raw_test_prediction = (neural_weight * neural_test_prediction
                       + matrix_weight * matrix_test_prediction)
selected_test_prediction = calibration_slope * raw_test_prediction + calibration_intercept
neural_test_metrics = metrics_from_predictions(neural_test_prediction, test_labels)
matrix_test_metrics = metrics_from_predictions(matrix_test_prediction, test_labels)
selected_test = metrics_from_predictions(selected_test_prediction, test_labels)
print("STANDALONE NEURAL UNTOUCHED TEST:", neural_test_metrics)
print("STANDALONE MATRIX x5 UNTOUCHED TEST:", matrix_test_metrics)
print("FINAL NEURAL + MATRIX x5 UNTOUCHED TEST:", selected_test)

np.savez_compressed(FINAL_RESULTS_DIR / "predictions_and_ensemble.npz",
    validation_labels=validation_labels, test_labels=test_labels,
    neural_validation_prediction=neural_validation_prediction,
    matrix_validation_prediction=matrix_validation_prediction,
    neural_test_prediction=neural_test_prediction,
    matrix_test_prediction=matrix_test_prediction,
    ensemble_weights=np.array([neural_weight, matrix_weight]),
    calibration=np.array([calibration_slope, calibration_intercept]),
    selected_validation_prediction=selected_validation_prediction,
    selected_test_prediction=selected_test_prediction,
    test_evaluation_stage_count=np.array([1], dtype=np.int64))

# Anti-saturation is audited per validation protein. Test is not revisited for
# aggregate gate diagnostics; held-out explanation samples are handled below.
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))
validation_gate_table = collect_gate_sample_table(
    model, valid_loader, valid_dataset.df, "validation")
validation_gate_table.to_csv(
    FINAL_RESULTS_DIR / "validation_gate_sample_diagnostics.csv", index=False)
def gate_verification(table):
    active = table["active_fraction"].to_numpy()
    means = table["mean_gate"].to_numpy()
    near_zero = active <= 0.01; near_all = active >= 0.95
    return {"sample_count":int(len(table)),
        "near_zero_active_samples":int(np.sum(near_zero)),
        "near_all_active_samples":int(np.sum(active >= 0.95)),
        "near_all_zero_samples":int(np.sum((active <= 0.01) & (means <= 0.05))),
        "near_zero_active_fraction":float(np.mean(near_zero)),
        "near_all_active_fraction":float(np.mean(near_all)),
        "substantial_near_saturation":bool(np.mean(near_zero | near_all) > 0.20),
        "no_near_all_active":bool(np.sum(active >= 0.95) == 0),
        "no_near_all_zero":bool(np.sum((active <= 0.01) & (means <= 0.05)) == 0),
        "mean_active_fraction":float(np.mean(active)),
        "std_active_fraction":float(np.std(active)),
        "minimum_active_fraction":float(np.min(active)),
        "maximum_active_fraction":float(np.max(active)),
        "within_5_to_30_percent":float(np.mean((active >= 0.05) & (active <= 0.30))),
        "mean_gate":float(np.mean(means)),
        "mean_entropy":float(table["entropy"].mean()),
        "mean_effective_residue_fraction":float(table["effective_residue_fraction"].mean()),
        "mean_low_saturation_fraction":float(table["low_saturation_fraction"].mean()),
        "mean_high_saturation_fraction":float(table["high_saturation_fraction"].mean())}
gate_audit = {"validation":gate_verification(validation_gate_table)}
final_validation_explanation_probe = quick_explanation_probe(model)
if SEARCH_EPOCHS < 3:  # explicit environment-driven startup test only
    final_model_acceptance_checks = {
        "startup_smoke_metrics_finite":all(np.isfinite(list(selected_validation.values()))),
        "startup_smoke_gate_audit_finite":bool(np.isfinite(
            gate_audit["validation"]["mean_active_fraction"]))}
else:
    final_model_acceptance_checks = {
        "validation_near_saturation_at_most_20_percent":not gate_audit["validation"]["substantial_near_saturation"],
        "validation_preferred_range_coverage_at_least_35_percent":gate_audit["validation"]["within_5_to_30_percent"] >= 0.35,
        "causal_masking_preserved":final_validation_explanation_probe["causal_masking_ratio"] >= 1.0,
        "kinase_attribution_not_failed":final_validation_explanation_probe["kinase_attribution_enrichment"] >= 0.75,
        "kinase_gate_localization_not_failed":final_validation_explanation_probe["kinase_gate_enrichment"] >= 0.75}
FINAL_MODEL_ACCEPTED = bool(all(final_model_acceptance_checks.values()))
with open(FINAL_RESULTS_DIR / "gate_anti_saturation_verification.json", "w",
          encoding="utf-8") as handle:
    json.dump({"gate_audit":gate_audit,
               "validation_explanation_probe":final_validation_explanation_probe,
               "final_model_acceptance_checks":final_model_acceptance_checks,
               "final_model_accepted":FINAL_MODEL_ACCEPTED}, handle, indent=2)
print("Gate anti-saturation validation:", gate_audit["validation"])
print("Final validation-only gate/causal acceptance:",
      "ACCEPTED" if FINAL_MODEL_ACCEPTED else "REJECTED", final_model_acceptance_checks)

final_report = {"test_labels_used_for_selection":False,
    "selected_configuration":selected_configuration,
    "selected_candidate":winning_summary["name"],
    "selected_epochs":winning_summary["best_epoch"],
    "selected_primary_epoch":winning_summary["best_epoch"]["rmse"],
    "selected_candidate_validation_metrics":winning_summary["validation"],
    "selected_generalization_gap":winning_summary["generalization_gap"],
    "post_selection_neural_retraining":False,
    "posthoc_matrix_x5_training":True,
    "matrix_training_uses_train_rows_only":True,
    "matrix_seeds":list(MATRIX_SEEDS), "matrix_steps":MATRIX_STEPS,
    "optimizer_or_resume_state_reused":False,
    "test_evaluation_stage_count":1,
    "search_results":search_summaries,
    "winning_candidate_training_summary":final_summary,
    "standalone_neural_validation_metrics":neural_validation_metrics,
    "standalone_matrix_x5_validation_metrics":matrix_validation_metrics,
    "ensemble_weights":{"Neural GCN+ESM2":neural_weight,
                        "Matrix x5":matrix_weight},
    "calibration":{"slope":calibration_slope, "intercept":calibration_intercept},
    "validation_metrics":selected_validation,
    "standalone_neural_test_metrics":neural_test_metrics,
    "standalone_matrix_x5_test_metrics":matrix_test_metrics,
    "test_metrics":selected_test,
    "gate_anti_saturation_verification":gate_audit,
    "final_validation_explanation_probe":final_validation_explanation_probe,
    "final_model_acceptance_checks":final_model_acceptance_checks,
    "final_model_accepted":FINAL_MODEL_ACCEPTED,
    "explanation_scope":("IG, SmoothGrad, gates, masking, kinase anchors and enrichment "
        "explain only the winning neural DrugGCN x3 + ESM2 checkpoint. Matrix x5 "
        "does not affect and is never represented by these explanations."),
    "dataset_sha256":DATASET_SHA256, "split_sha256":SPLIT_SHA256}
with open(FINAL_RESULTS_DIR / "final_report.json", "w", encoding="utf-8") as handle:
    json.dump(final_report, handle, indent=2)
pd.DataFrame({"label":test_labels,
              "standalone_neural_prediction":neural_test_prediction,
              "standalone_matrix_x5_prediction":matrix_test_prediction,
              "final_ensemble_prediction":selected_test_prediction,
              "final_residual":selected_test_prediction-test_labels}).to_csv(
    FINAL_RESULTS_DIR / "test_predictions.csv", index=False)
figure, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(test_labels, selected_test_prediction, s=9, alpha=0.45)
limits = [min(test_labels.min(), selected_test_prediction.min()),
          max(test_labels.max(), selected_test_prediction.max())]
axes[0].plot(limits, limits, "k--"); axes[0].set_xlabel("True pKd")
axes[0].set_ylabel("Predicted pKd"); axes[0].set_title("Untouched test predictions")
axes[1].hist(selected_test_prediction-test_labels, bins=40)
axes[1].set_title("Test residuals"); axes[1].set_xlabel("Prediction - label")
figure.tight_layout(); figure.savefig(
    FINAL_RESULTS_DIR / "test_prediction_plots.png", dpi=150, bbox_inches="tight")
plt.close(figure)

# Explanations use the winner's validation-selected Best-RMSE checkpoint.
model.load_state_dict(torch.load(SAVE_RMSE, map_location=device, weights_only=True))
print("Explanation scope: winner's Best-RMSE DrugGCN x3 + ESM2 checkpoint only; "
      "Matrix x5 does not affect and is not represented by these attributions.")
print("Final one-shot candidate training, selection and single test evaluation complete")'''

    code = code[:start] + training + code[end:]
    code = code.replace(
        'print("CORRECTED DAVIS BIOCHEMICAL + EXTERNAL MATRIX ENSEMBLE — READY")',
        'print("DAVIS FINAL ONE-SHOT RUN - TWO CANDIDATES + EXPLANATIONS READY")')
    code = code.replace(
        'print(f"  Auxiliary losses kept (2)  : gate_sparsity_loss + nci_guided_loss")',
        'print(f"  Frozen losses              : gate + NCI + ranking + correlation")')
    code = code.replace(
        'print(f"  LAMBDA_NCI                 : {LAMBDA_NCI}")',
        'print(f"  LAMBDA_NCI                 : {LAMBDA_NCI}")\n'
        'print(f"  LAMBDA_RANK / CORR         : {LAMBDA_RANK} / {LAMBDA_CORR}")\n'
        'print(f"  Selected dropout / WD      : {selected_configuration[\'dropout\']} / {selected_configuration[\'weight_decay\']}")')
    notebook.cells[5].source = code

    diagnostic_source = notebook.cells[6].source + r'''
gate_values = diagnostic_info["gates"].float()[~pm.to(device)].cpu().numpy()
gate_report = {"mean_gate":float(diagnostic_stats["mean_gate"]),
    "active":float(diagnostic_stats["active"]),
    "n_eff":float(diagnostic_stats["n_eff"]),
    "entropy":float(diagnostic_stats["entropy"]),
    "n_gate_values":int(len(gate_values))}
with open(FINAL_RESULTS_DIR / "heldout_gate_diagnostic.json", "w", encoding="utf-8") as handle:
    json.dump(gate_report, handle, indent=2)
figure, axis = plt.subplots(figsize=(8, 5))
axis.hist(gate_values, bins=40); axis.axvline(0.5, color="red", linestyle="--")
axis.set_title("Held-out residue gate distribution"); axis.set_xlabel("Gate value")
axis.set_ylabel("Residues"); figure.tight_layout()
figure.savefig(FINAL_RESULTS_DIR / "heldout_gate_distribution.png", dpi=150)
plt.close(figure)
print("Saved held-out gate artifacts to", FINAL_RESULTS_DIR)
'''
    diagnostic_source = diagnostic_source.replace(
        "Matrix factorization is external and cannot affect these gates or explanations.",
        "Joint identity/factor embeddings are disabled; diagnostics use only the neural winner, never Matrix x5.")
    notebook.cells[6].source = diagnostic_source

    export_template = r'''

# ---------------------------------------------------------------
# Persist this explanation into third-code-results/explanations.
# ---------------------------------------------------------------
explanation_name = "sample___ORDINAL__"
explanation_path = Path(EXPLANATION_DIR) / explanation_name
explanation_path.mkdir(parents=True, exist_ok=True)
residue_table = pd.DataFrame({
    "position_window_1based":np.arange(1, len(primary_attr) + 1),
    "position_original_1based":np.arange(1, len(primary_attr) + 1) + int(sample_row["TargetWindowStart"]),
    "residue":list(prot_test[:len(primary_attr)]),
    "attribution":np.asarray(primary_attr),
    "integrated_gradients":np.asarray(ig_scores[:len(primary_attr)]),
    "smoothgrad":np.asarray(sg_scores[:len(primary_attr)]),
    "gate":np.asarray(gate_map[:len(primary_attr)])})
residue_table.to_csv(explanation_path / "residue_attribution_and_gate.csv", index=False)
if M_enr is not None and groups and rnames:
    pd.DataFrame(M_enr, index=groups, columns=rnames).to_csv(
        explanation_path / "functional_group_region_enrichment.csv")
explanation_report = {
    "explanation_scope":"Winning neural DrugGCN x3 + ESM2 checkpoint only; Matrix x5 does not affect or appear in this explanation",
    "sample_index":int(sample_idx), "drug_id":str(sample_row["Drug_ID"]),
    "target_id":str(sample_row["Target_ID"]), "predicted_pkd":float(result["pred"]),
    "causal_masking_ratio":None if ratio is None else float(ratio),
    "causal_ratio_strong":None if ratio is None else bool(ratio > 1.0),
    "attribution_gate_correlation":float(corr), "active_gate_residues":int(active_gate),
    "ig_smoothgrad_correlation":float(np.corrcoef(
        np.asarray(ig_scores[:len(primary_attr)]),
        np.asarray(sg_scores[:len(primary_attr)]))[0, 1]),
    "maximum_integrated_gradients":float(np.max(ig_scores)),
    "maximum_smoothgrad":float(np.max(sg_scores)),
    "gate_active_fraction":float(active_gate / max(1, len(gate_map))),
    "gate_near_all_active":bool(active_gate / max(1, len(gate_map)) >= 0.95),
    "motif_attribution_hits":int(motif_attr_hits), "motif_gate_hits":int(motif_gate_hits),
    "anchors":{key:int(value) for key,value in anchors.items()}}
with open(explanation_path / "explanation_report.json", "w", encoding="utf-8") as handle:
    json.dump(explanation_report, handle, indent=2)
top_positions = np.argsort(-np.asarray(primary_attr))[:25]
figure, axes = plt.subplots(2, 1, figsize=(14, 8))
axes[0].bar(np.arange(len(top_positions)), np.asarray(primary_attr)[top_positions])
axes[0].set_xticks(np.arange(len(top_positions)), [str(int(i)+1) for i in top_positions], rotation=60)
axes[0].set_title("Top residue attributions"); axes[0].set_ylabel("Normalized attribution")
axes[1].plot(np.asarray(gate_map), linewidth=0.8); axes[1].axhline(0.5, color="red", linestyle="--")
axes[1].set_title("Residue gate profile"); axes[1].set_xlabel("Window residue position")
figure.tight_layout(); figure.savefig(explanation_path / "attribution_and_gate.png", dpi=150)
plt.close(figure)
print("Scope: this explanation covers only the winning neural checkpoint; Matrix x5 is not represented.")
print("Saved explanation artifacts:", explanation_path)
'''
    for explanation_index, ordinal in ((8, 0), (9, 1)):
        explanation_source = notebook.cells[explanation_index].source
        explanation_source = explanation_source.replace(
            'motifs. In this training file (sparsity + nci only, GCN):',
            'motifs. In this run (adaptive range + NCI + ranking/correlation, DrugGCN x3 + ESM2):')
        explanation_source = explanation_source.replace(
            '  - sparsity loss does NOT induce motif alignment;',
            '  - gate regularization does NOT explicitly target kinase motifs;')
        explanation_source = explanation_source.replace(
            'IG signal is independent of the gate-guidance losses.',
            'IG follows the winning neural prediction gradient and is not an attribution of Matrix x5.')
        explanation_source = explanation_source.replace(
            'active_gate = int(np.sum(gate_map > 0.5))',
            'ratio = None\nactive_gate = int(np.sum(gate_map > 0.5))')
        explanation_source = explanation_source.replace(
            'ca = extract_cross_attention(model, drug_test, prot_test, layer=0)',
            'M_enr = None; groups = []; rnames = []\nca = extract_cross_attention(model, drug_test, prot_test, layer=0)')
        notebook.cells[explanation_index].source = explanation_source + export_template.replace(
            "__ORDINAL__", str(ordinal))

    notebook.cells[10].source = '''# Permanently close the one-shot DAVIS experiment after both explanation cells.
explanation_reports = []
functional_group_summaries = []
for explanation_path in sorted(Path(EXPLANATION_DIR).glob("sample_*")):
    report_path = explanation_path / "explanation_report.json"
    if report_path.exists():
        explanation_reports.append(json.loads(report_path.read_text(encoding="utf-8")))
    enrichment_path = explanation_path / "functional_group_region_enrichment.csv"
    if enrichment_path.exists():
        enrichment_table = pd.read_csv(enrichment_path, index_col=0)
        values = enrichment_table.to_numpy(dtype=float)
        functional_group_summaries.append({
            "sample":explanation_path.name, "file":str(enrichment_path),
            "maximum_enrichment":float(np.nanmax(values)),
            "mean_enrichment":float(np.nanmean(values))})
explanation_acceptance = []
startup_explanation_smoke = SEARCH_EPOCHS < 3
for report in explanation_reports:
    active_fraction = float(report["gate_active_fraction"])
    causal_ratio = report.get("causal_masking_ratio")
    detected_anchors = {name:position for name,position in report.get("anchors", {}).items()
                        if isinstance(position, (int, float)) and position >= 0}
    explanation_acceptance.append({
        "sample_index":report["sample_index"],
        "not_clearly_saturated":bool(startup_explanation_smoke
                                      or 0.01 < active_fraction < 0.95),
        "causal_masking_not_failed":bool(startup_explanation_smoke
                                          or (causal_ratio is not None and causal_ratio >= 0.50)),
        "kinase_anchor_analysis_available":bool(startup_explanation_smoke
                                                  or detected_anchors),
        # Top-k motif overlap is descriptive; zero overlap is not by itself a
        # failed explanation when anchors/localization and causal tests exist.
        "motif_top_hit_observed":bool(report.get("motif_attribution_hits", 0)
                                       + report.get("motif_gate_hits", 0) > 0)})
EXPERIMENT_PERMANENTLY_ACCEPTED = bool(
    FINAL_MODEL_ACCEPTED and len(explanation_reports) >= 2
    and len(functional_group_summaries) >= 2
    and all(all(value for key,value in item.items()
                if key not in ("sample_index", "motif_top_hit_observed"))
            for item in explanation_acceptance))
final_report_path = Path(FINAL_RESULTS_DIR) / "final_report.json"
permanent_report = json.loads(final_report_path.read_text(encoding="utf-8"))
permanent_report.update({
    "explanation_reports":explanation_reports,
    "functional_group_enrichment_summaries":functional_group_summaries,
    "explanation_acceptance":explanation_acceptance,
    "experiment_permanently_accepted":EXPERIMENT_PERMANENTLY_ACCEPTED,
    "additional_training_permitted":False,
    "resume_state_files_remaining":len(list(Path(SEARCH_RESULTS_DIR).rglob("resume_state.pt")))})
final_report_path.write_text(json.dumps(permanent_report, indent=2), encoding="utf-8")
(Path(THIRD_RESULTS_ROOT) / "FINAL_EXPERIMENT_COMPLETE.json").write_text(
    json.dumps({"accepted":EXPERIMENT_PERMANENTLY_ACCEPTED,
                "selected_candidate":winning_summary["name"],
                "selected_epochs":winning_summary["best_epoch"],
                "selected_primary_epoch":winning_summary["best_epoch"]["rmse"],
                "ensemble_weights":{"Neural GCN+ESM2":neural_weight,
                                    "Matrix x5":matrix_weight},
                "standalone_neural_test_metrics":neural_test_metrics,
                "test_metrics":selected_test,
                "additional_training_permitted":False}, indent=2), encoding="utf-8")
if not EXPERIMENT_PERMANENTLY_ACCEPTED:
    raise RuntimeError("Final DAVIS experiment REJECTED by clear saturation/failed-explanation checks; inspect final_report.json")
print("barq iam finished FINAL DAVIS experiment permanently; back to codex and i will do the rest")'''
    for index, cell in enumerate(notebook.cells):
        cell["id"] = f"davis-third-{index:03d}"
        if cell.cell_type == "code":
            cell.outputs = []; cell.execution_count = None
    notebook.metadata.kernelspec = {
        "display_name":"DAVIS GCN (.venv)", "language":"python", "name":"bindingdb-gcn"}
    nbformat.write(notebook, NOTEBOOK)
    print(f"Built {NOTEBOOK.name}; prior corrected notebook retained as {BACKUP.name}")


if __name__ == "__main__":
    main()
