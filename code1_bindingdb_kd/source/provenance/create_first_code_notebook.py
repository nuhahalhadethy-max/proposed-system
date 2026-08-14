"""Create first-code.ipynb and its independent result folders."""

from pathlib import Path
import nbformat

from first_code_experiments import CASE_CATALOG

ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "first_code"


def main():
    RESULT_ROOT.mkdir(exist_ok=True)
    (RESULT_ROOT / "README.md").write_text(
        "# BindingDB standalone experiment results\n\n"
        "Each numbered directory is independent. No old-notebook metrics are loaded, "
        "and this suite does not create a cross-case ranking or comparison. Run a case "
        "from `first-code.ipynb`; its checkpoints, history, plots, predictions, manifests "
        "and final metrics remain inside that case directory.\n", encoding="utf-8")
    for name, config in CASE_CATALOG.items():
        folder = RESULT_ROOT / name; folder.mkdir(exist_ok=True)
        (folder / "README.md").write_text(
            f"# {name}\n\n{config.description}.\n\n"
            "After execution, this directory receives a protocol hash, run manifest, "
            "restart checkpoint, best checkpoints, history, training plot, test predictions "
            "and final metrics. Results here are standalone and are not compared with the "
            "old notebook or other cases.\n", encoding="utf-8")

    cells = [
        nbformat.v4.new_markdown_cell("""# First Code — independent BindingDB improvement experiments

This notebook runs the repaired BindingDB GCN + ESM2 pipeline as independent,
restart-safe experiment cases. Every case uses the exact hash-verified dataset,
the same deterministic cleaned rows, the same fixed 80/10/10 split and the same
pKd label transformation. It never reads or compares old-notebook results.

All implementation is in `first_code_experiments.py` and every output is written
under its own numbered folder inside `first_code/`.
"""),
        nbformat.v4.new_code_cell("""from pathlib import Path
import hashlib
import sys

PROJECT_ROOT = Path.cwd().resolve()
DATA_PATH = PROJECT_ROOT / "heret" / "BindingDB_Kd.csv"
if not DATA_PATH.is_file():
    raise FileNotFoundError(DATA_PATH)
digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
expected = "cab88dd05a2d0aec348fb83e0411d549f0526baa5d8f077454d270bc7448c924"
if digest != expected:
    raise RuntimeError(f"BindingDB dataset hash mismatch: {digest}")
print("Project:", PROJECT_ROOT)
print("Python:", sys.version.split()[0])
print("Exact BindingDB dataset verified:", digest)
print("Results root:", PROJECT_ROOT / "first_code")
"""),
        nbformat.v4.new_code_cell("""required = ["torch", "torch_geometric", "esm", "rdkit", "entmax",
            "numpy", "pandas", "scipy", "sklearn", "matplotlib", "tqdm"]
missing = []
for module in required:
    try: __import__(module)
    except Exception as exc: missing.append(f"{module}: {exc}")
if missing:
    raise RuntimeError("Missing project dependencies: " + "; ".join(missing))

import importlib
import torch
import first_code_experiments as _first_code

# Reload the local module so a notebook kernel that was open before an update
# immediately sees newly added training/diagnostic functions.
_first_code = importlib.reload(_first_code)
CASE_CATALOG = _first_code.CASE_CATALOG
run_cases = _first_code.run_cases
load_selected_case = _first_code.load_selected_case
run_selected_gate_diagnostics = _first_code.run_selected_gate_diagnostics
explain_selected_sample = _first_code.explain_selected_sample
print("All dependencies are installed.")
print("Torch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0))
for name, config in CASE_CATALOG.items(): print(f"{name}: {config.description}")
"""),
        nbformat.v4.new_markdown_cell("""## Select one case by number

Run the next cell, read the numbered menu, type one number from 1 to 10 and
press Enter. `SMOKE_MODE=False` and `MAX_ROWS=0` keep the selected experiment
on the complete validated 45,510-pair dataset.
"""),
        nbformat.v4.new_code_cell("""SMOKE_MODE = False
MAX_ROWS = 0

case_names = list(CASE_CATALOG)
print("Available independent BindingDB cases:")
print("-" * 78)
for number, name in enumerate(case_names, start=1):
    print(f"{number:>2}. {name:<38} | {CASE_CATALOG[name].description}")
print("-" * 78)

answer = input(f"Enter the case number (1-{len(case_names)}): ").strip()
if not answer.isdigit():
    raise ValueError("Please run this cell again and enter digits only, for example: 3")
case_number = int(answer)
if not 1 <= case_number <= len(case_names):
    raise ValueError(f"Please enter a number from 1 to {len(case_names)}")

selected_case = case_names[case_number - 1]
SELECTED_CASES = [selected_case]
print(f"\\nSelected case {case_number}: {selected_case}")
print("Mode:", "SMOKE TEST" if SMOKE_MODE else "FULL DATA / FULL TRAINING")
print("Selection accepted — go ahead and run the next cells.")
"""),
        nbformat.v4.new_markdown_cell("""## Run selected standalone cases

The runner saves a crash-safe resume state after every epoch. Restarting this
cell with the same case configuration continues that case. Hyperparameter trials
use validation labels only; multi-seed models use a fixed mean; calibration and
checkpoint weights are selected on validation only. Test labels are never used
to choose a model, seed, epoch, hyperparameter or calibration.
"""),
        nbformat.v4.new_code_cell("""case_results = run_cases(
    PROJECT_ROOT,
    selected_cases=SELECTED_CASES,
    max_rows=MAX_ROWS,
    smoke=SMOKE_MODE,
)
print("Selected cases completed:", list(case_results))
"""),
        nbformat.v4.new_markdown_cell("""## Reload the selected trained case

These post-training cells reconstruct the exact selected configuration and load
its saved validation-selected representative checkpoint. For the multi-seed
case, seed 42 is used as the representative explanation model. Explanations do
not change training, selection or test metrics.
"""),
        nbformat.v4.new_code_cell("""explanation_context = load_selected_case(
    PROJECT_ROOT, selected_case
)
print("Selected-case checkpoint is ready for diagnostics and explanations.")
"""),
        nbformat.v4.new_markdown_cell("""## Gate diagnostic

Runs a read-only numerical check on a held-out test pair and saves
`gate_diagnostics.json` inside the selected case's `explanations/` directory.
"""),
        nbformat.v4.new_code_cell("""gate_diagnostic = run_selected_gate_diagnostics(
    explanation_context
)
"""),
        nbformat.v4.new_markdown_cell("""## Held-out explanation sample 1

Computes integrated gradients, SmoothGrad, stabilized 75/25 protein attribution,
separate gate and attention rankings, top-vs-random causal residue masking,
drug gradients plus atom masking, functional groups, detailed atom–residue
cross-attention, signal-agreement measurements and guarded kinase motif/region
analysis. It saves JSON, CSV tables and PNG plots inside the selected case folder.
"""),
        nbformat.v4.new_code_cell("""explanation_sample_1 = explain_selected_sample(
    explanation_context, sample_number=1, top_k=15, ig_steps=8, mask_top_k=8
)
"""),
        nbformat.v4.new_markdown_cell("""## Held-out explanation sample 2"""),
        nbformat.v4.new_code_cell("""explanation_sample_2 = explain_selected_sample(
    explanation_context, sample_number=2, top_k=15, ig_steps=8, mask_top_k=8
)
"""),
        nbformat.v4.new_code_cell("""print("Saved selected-case explanation files:")
for path in sorted(explanation_context.output_dir.iterdir()):
    if path.is_file(): print(" -", path.name)
"""),
        nbformat.v4.new_markdown_cell("""## Result files

Open the selected directory under `first_code/`. Its `metrics.json` (or the
documented ensemble/refit metric file), `test_predictions.csv`, `history.json`,
`training_curves.png`, checkpoints, protocol manifest and the `explanations/`
directory form a self-contained result package. No combined ranking is produced.
"""),
        nbformat.v4.new_code_cell(
            'print("barq iam finished first-code back to codex and i will do the rest")'),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {
        "display_name": "BindingDB GCN (.venv)", "language": "python", "name": "bindingdb-gcn"}
    notebook.metadata.language_info = {"name": "python", "version": "3.11.9"}
    for index, cell in enumerate(notebook.cells):
        cell["id"] = f"first-code-{index:03d}"
        if cell.cell_type == "code": cell.outputs = []; cell.execution_count = None
    nbformat.write(notebook, ROOT / "first-code.ipynb")
    print("Created first-code.ipynb and", len(CASE_CATALOG), "standalone case folders")


if __name__ == "__main__":
    main()
