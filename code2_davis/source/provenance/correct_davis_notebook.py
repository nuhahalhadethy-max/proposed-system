"""Create the corrected DAVIS notebook from the proven biochemical baseline."""

from pathlib import Path
import shutil
import nbformat

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "gcn-drug-encoder -divse.ipynb"
PROVEN_BASE = ROOT / "gcn-drug-encoder -divse.pre-best.ipynb"
FAILED_BACKUP = ROOT / "gcn-drug-encoder -divse.failed-hybrid.ipynb"


def once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main():
    if not FAILED_BACKUP.exists():
        shutil.copy2(NOTEBOOK, FAILED_BACKUP)
    notebook = nbformat.read(PROVEN_BASE, 4)

    notebook.cells[0] = nbformat.v4.new_markdown_cell("""# DAVIS — corrected biochemical GCN + ESM2 ensemble

This notebook uses all 25,772 observations from the hash-verified DAVIS matrix.
The neural pathway is the proven GCN+ESM2 configuration that produced the best
stable biochemical result. Matrix factorization is trained separately and may
contribute only through validation-selected ensembling; it cannot bypass or
distort the structural model, residue gates, or explanations.

The fixed censor-aware split is hash-verified. Test labels are never used for
checkpoint, matrix-seed, ensemble-weight, or calibration selection. `G`, `A`,
and `Ne` are monitored as gate diagnostics rather than maximize-only metrics.
""")
    notebook.cells[4] = nbformat.v4.new_markdown_cell("""## Proven biochemical training and corrected ensemble

The long cell preserves the successful architecture and exact optimizer values,
so the verified completed checkpoints in `config_92659bbf7bbf` are reused when
available. If they are absent, the same 80-epoch crash-safe training protocol is
run. Five small matrix models are then fitted independently on training labels,
early-stopped on validation RMSE, averaged, and combined with neural checkpoints
using validation-only non-negative weights and affine calibration.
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
'''def affinity_strata(frame, bins=9):
    values = frame["Y"]
    result = pd.Series(0, index=frame.index, dtype=int)''',
'''def affinity_strata(frame, bins=9):
    # Full DAVIS uses nine bins; only tiny opt-in smoke subsets adapt.
    bins = min(bins, max(2, len(frame) // 20))
    values = frame["Y"]
    result = pd.Series(0, index=frame.index, dtype=int)''',
        "smoke-safe affinity strata")

    split_marker = '''valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")'''
    split_new = '''valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_strata)
SPLIT_SHA256 = hashlib.sha256(json.dumps({
    "train": sorted(int(i) for i in train_df.index),
    "valid": sorted(int(i) for i in valid_df.index),
    "test": sorted(int(i) for i in test_df.index),
}, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
EXPECTED_SPLIT_SHA256 = "b9f47da3e4b77ed999444c7416bfc1b086ce22b9429b05de97ea139c18aeb3f3"
if max_rows == 0 and SPLIT_SHA256 != EXPECTED_SPLIT_SHA256:
    raise RuntimeError(f"DAVIS split changed: {SPLIT_SHA256}")
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")
print("Split SHA-256:", SPLIT_SHA256)'''
    code = once(code, split_marker, split_new, "fixed split verification")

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

    corrected_ensemble = '''# Separate collaborative source: never part of neural training or explanations.
# Stable experimental IDs make seed behavior independent of SMILES/sequence sorting.
MATRIX_DIM = 96
MATRIX_SEEDS = (138, 139, 140, 141, 142)
drug_id_values = sorted(train_dataset.df["Drug_ID"].unique())
target_id_values = sorted(train_dataset.df["Target_ID"].unique())
matrix_drug_map = {value:index for index,value in enumerate(drug_id_values)}
matrix_target_map = {value:index for index,value in enumerate(target_id_values)}

class IndependentMatrixFactorization(nn.Module):
    def __init__(self):
        super().__init__()
        self.drug = nn.Embedding(len(drug_id_values), MATRIX_DIM)
        self.target = nn.Embedding(len(target_id_values), MATRIX_DIM)
        self.drug_bias = nn.Embedding(len(drug_id_values), 1)
        self.target_bias = nn.Embedding(len(target_id_values), 1)
        self.mean = nn.Parameter(torch.tensor(float(train_dataset.df["Y"].mean())))
        nn.init.normal_(self.drug.weight, std=0.04)
        nn.init.normal_(self.target.weight, std=0.04)
        nn.init.zeros_(self.drug_bias.weight); nn.init.zeros_(self.target_bias.weight)
    def forward(self, drug_ids, target_ids):
        interaction = (self.drug(drug_ids) * self.target(target_ids)).sum(-1)
        interaction = interaction / math.sqrt(MATRIX_DIM)
        return (self.mean + self.drug_bias(drug_ids).squeeze(-1)
                + self.target_bias(target_ids).squeeze(-1) + interaction)

def matrix_tensors(frame):
    return (torch.tensor(frame["Drug_ID"].map(matrix_drug_map).to_numpy(),
                         dtype=torch.long, device=device),
            torch.tensor(frame["Target_ID"].map(matrix_target_map).to_numpy(),
                         dtype=torch.long, device=device),
            torch.tensor(frame["Y"].to_numpy(), dtype=torch.float32, device=device))

matrix_train = matrix_tensors(train_dataset.df)
matrix_valid = matrix_tensors(valid_dataset.df)
matrix_test = matrix_tensors(test_dataset.df)
matrix_valid_predictions, matrix_test_predictions = [], []
for matrix_seed in MATRIX_SEEDS:
    torch.manual_seed(matrix_seed)
    matrix_model = IndependentMatrixFactorization().to(device)
    matrix_optimizer = torch.optim.AdamW(
        matrix_model.parameters(), lr=0.015, weight_decay=2e-4)
    matrix_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        matrix_optimizer, 1200, eta_min=3e-4)
    matrix_best = float("inf"); matrix_state = None; matrix_stale = 0
    for matrix_step in range(1200):
        matrix_model.train(); matrix_optimizer.zero_grad()
        matrix_loss = F.mse_loss(
            matrix_model(matrix_train[0], matrix_train[1]), matrix_train[2])
        matrix_loss.backward(); matrix_optimizer.step(); matrix_scheduler.step()
        if matrix_step % 10 == 9:
            matrix_model.eval()
            with torch.no_grad():
                matrix_rmse = float(torch.sqrt(F.mse_loss(
                    matrix_model(matrix_valid[0], matrix_valid[1]), matrix_valid[2])))
            if matrix_rmse < matrix_best - 1e-5:
                matrix_best = matrix_rmse
                matrix_state = {key:value.detach().cpu().clone()
                                for key,value in matrix_model.state_dict().items()}
                matrix_stale = 0
            else:
                matrix_stale += 1
            if matrix_stale >= 20:
                break
    matrix_model.load_state_dict(matrix_state); matrix_model.eval()
    with torch.no_grad():
        matrix_valid_predictions.append(
            matrix_model(matrix_valid[0], matrix_valid[1]).cpu().numpy())
        matrix_test_predictions.append(
            matrix_model(matrix_test[0], matrix_test[1]).cpu().numpy())
    print(f"Matrix seed {matrix_seed}: validation RMSE={matrix_best:.4f}")

matrix_valid_mean = np.mean(matrix_valid_predictions, axis=0)
matrix_test_mean = np.mean(matrix_test_predictions, axis=0)
matrix_test_metrics = metrics_from_predictions(matrix_test_mean, test_labels)
print(f"Matrix x5 raw -> RMSE={matrix_test_metrics['rmse']:.4f} "
      f"MSE={matrix_test_metrics['mse']:.4f} CI={matrix_test_metrics['ci']:.4f} "
      f"Pearson={matrix_test_metrics['pearson']:.4f}")
validation_predictions.append(matrix_valid_mean)
test_predictions.append(matrix_test_mean)
checkpoint_specs_for_weights = checkpoint_specs + [("Matrix factorization x5", None)]

# Continuous non-negative validation-only weighting, followed by validation calibration.
from scipy.optimize import nnls
V = np.vstack(validation_predictions); T = np.vstack(test_predictions)
centered = (V - V.mean(axis=1, keepdims=True)).T
weights, _ = nnls(centered, validation_labels - validation_labels.mean())
weights = (weights / weights.sum() if weights.sum() > 1e-12
           else np.array([1.0, 0.0, 0.0, 0.0]))
raw_validation = weights @ V
slope, intercept = fit_affine_calibration(raw_validation, validation_labels)
selected_validation = metrics_from_predictions(
    slope * raw_validation + intercept, validation_labels)
selected_test = metrics_from_predictions(
    slope * (weights @ T) + intercept, test_labels)
np.savez_compressed(Path(SAVE_DIR) / "corrected_hybrid_predictions.npz",
    validation_labels=validation_labels, test_labels=test_labels,
    matrix_validation=matrix_valid_mean, matrix_test=matrix_test_mean,
    ensemble_weights=weights, calibration=np.array([slope, intercept]))'''
    code = once(code, old_ensemble, corrected_ensemble, "separate matrix ensemble")
    code = code.replace('zip(checkpoint_specs,weights)',
                        'zip(checkpoint_specs_for_weights,weights)')
    code = code.replace(
        'Path(SAVE_DIR)/"validation_selected_test_report.json"',
        'Path(SAVE_DIR)/"corrected_hybrid_test_report.json"')
    code = code.replace('"raw_checkpoint_test_metrics":raw_test_results',
                        '"raw_checkpoint_test_metrics":raw_test_results,\n'
                        '        "matrix_x5_test_metrics":matrix_test_metrics,\n'
                        '        "split_sha256":SPLIT_SHA256')
    code = code.replace(
        'print(f"v18.2 GCN + LOGIT_SHIFT={LOGIT_SHIFT:+.1f} — loss = MSE + sparsity + NCI")',
        'print("PROVEN DAVIS BIOCHEMICAL MODEL — MSE + NCI")')
    code = code.replace(
        'print("v18.2 GCN + LOGIT_SHIFT — TRAINING + EXPLAINABILITY READY")',
        'print("CORRECTED DAVIS BIOCHEMICAL + EXTERNAL MATRIX ENSEMBLE — READY")')
    notebook.cells[5].source = code

    diagnostic = nbformat.v4.new_code_cell('''# Held-out biochemical gate diagnostic (matrix model is intentionally absent).
net = getattr(model, "_orig_mod", model)
net.eval()
batch = next(iter(valid_loader))
graphs, proteins, labels, px, pm, sequences, smiles = batch
with torch.inference_mode(), torch.amp.autocast(
        "cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
    diagnostic_prediction, diagnostic_info = net(
        graphs, proteins, prepadded=(px, pm))
diagnostic_stats = compute_gate_stats(
    diagnostic_info["gates"].float(), pm.to(device))
print("Held-out biochemical gate diagnostic")
print(f"  G (mean gate) : {diagnostic_stats['mean_gate']:.4f}")
print(f"  A (active)    : {diagnostic_stats['active']:.1f}")
print(f"  Ne (effective): {diagnostic_stats['n_eff']:.1f}")
print(f"  gate entropy  : {diagnostic_stats['entropy']:.4f}")
print("Matrix factorization is external and cannot affect these gates or explanations.")''')
    notebook.cells.insert(6, diagnostic)

    for index, cell in enumerate(notebook.cells):
        cell["id"] = f"davis-corrected-{index:03d}"
        if cell.cell_type == "code":
            cell.outputs = []; cell.execution_count = None
    notebook.metadata.kernelspec = {
        "display_name": "DAVIS GCN (.venv)",
        "language": "python", "name": "bindingdb-gcn"}
    nbformat.write(notebook, NOTEBOOK)
    print(f"Corrected {NOTEBOOK.name}; failed run preserved as {FAILED_BACKUP.name}")


if __name__ == "__main__":
    main()
