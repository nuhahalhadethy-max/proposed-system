from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "system-execution"
SEED = 42
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree(source: Path, destination: Path) -> None:
    if not source.exists():
        return
    shutil.copytree(source, destination, dirs_exist_ok=True, copy_function=shutil.copy2)


def hardlink_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def clean_smiles(value):
    mol = Chem.MolFromSmiles(value) if isinstance(value, str) else None
    return Chem.MolToSmiles(mol) if mol else None


def clean_protein(value):
    if not isinstance(value, str):
        return None
    cleaned = "".join(char for char in value.upper() if char in VALID_AA)
    return cleaned or None


def kinase_aware_window(sequence: str, max_len: int = 1024):
    if len(sequence) <= max_len:
        return sequence, 0
    h_motifs = ("HRD", "HCD", "HGD")
    d_motifs = ("DFG", "DYG", "DLG")
    k_motifs = ("VAIK", "VAVK")
    h_pos = [i for motif in h_motifs for i in range(len(sequence)) if sequence.startswith(motif, i)]
    d_pos = [i for motif in d_motifs for i in range(len(sequence)) if sequence.startswith(motif, i)]
    k_pos = [i for motif in k_motifs for i in range(len(sequence)) if sequence.startswith(motif, i)]
    coherent = [(h, d) for h in h_pos for d in d_pos if 10 <= d - h <= 140]
    if coherent:
        h, d = min(coherent, key=lambda pair: abs((pair[1] - pair[0]) - 25))
        center = (h + d) // 2
    else:
        kd = [(k, d) for k in k_pos for d in d_pos if 30 <= d - k <= 180]
        if kd:
            k, d = min(kd, key=lambda pair: abs((pair[1] - pair[0]) - 115))
            center = (k + d) // 2
        elif d_pos:
            center = d_pos[-1]
        elif h_pos:
            center = h_pos[-1]
        else:
            center = len(sequence) // 2
    start = max(0, min(center - max_len // 2, len(sequence) - max_len))
    return sequence[start:start + max_len], start


def save_partition(frame: pd.DataFrame, name: str, folder: Path, id_columns: list[str]) -> None:
    exported = frame.copy()
    exported.insert(0, "split_position", np.arange(len(exported), dtype=np.int64))
    exported.insert(1, "split", name)
    exported.to_csv(folder / f"{name}.csv", index=False, float_format="%.17g")
    index_columns = ["split_position", "split", "processed_index", *id_columns, "Y"]
    index_columns = [column for column in index_columns if column in exported.columns]
    exported[index_columns].to_csv(folder / f"{name}_indices.csv", index=False,
                                   float_format="%.17g")


def export_davis(destination: Path) -> dict:
    source = ROOT / "heret" / "DAVIS.csv"
    raw_destination = destination / "data" / "raw" / "DAVIS.csv"
    copy_file(source, raw_destination)
    required = ["Drug_ID", "Drug", "Target_ID", "Target", "Y"]
    frame = pd.read_csv(source, usecols=required)
    frame = frame.dropna(subset=["Drug", "Target", "Y"]).copy()
    frame["Y"] = pd.to_numeric(frame["Y"], errors="coerce")
    frame = frame[np.isfinite(frame["Y"]) & (frame["Y"] > 0)].copy()
    frame["source_row_index"] = frame.index.astype(np.int64)
    frame["Y_nM"] = frame["Y"].astype(np.float64)
    frame["Y"] = -np.log10(frame["Y_nM"] / 1e9)
    drug_map = {value: clean_smiles(value) for value in frame["Drug"].unique()}
    protein_map = {value: clean_protein(value) for value in frame["Target"].unique()}
    frame["Drug"] = frame["Drug"].map(drug_map)
    frame["Target"] = frame["Target"].map(protein_map)
    frame = frame.dropna(subset=["Drug", "Target"]).copy()
    frame["TargetFull"] = frame["Target"]
    frame["TargetFullLength"] = frame["Target"].str.len()
    windows = frame["Target"].map(kinase_aware_window)
    frame["Target"] = windows.map(lambda item: item[0])
    frame["TargetWindowStart"] = windows.map(lambda item: item[1]).astype(int)
    frame["processed_index"] = frame.index.astype(np.int64)
    frame["interaction_key"] = [
        hashlib.sha256(f"{drug_id}\n{target_id}".encode()).hexdigest()
        for drug_id, target_id in zip(frame["Drug_ID"], frame["Target_ID"])
    ]

    def strata(current: pd.DataFrame, bins: int = 9):
        bins = min(bins, max(2, len(current) // 20))
        result = pd.Series(0, index=current.index, dtype=int)
        uncensored = ~np.isclose(current["Y"], 5.0)
        if uncensored.sum() >= bins:
            result.loc[uncensored] = (
                pd.qcut(current.loc[uncensored, "Y"], q=bins, labels=False,
                        duplicates="drop").astype(int) + 1
            )
        return result

    train, temporary = train_test_split(frame, test_size=0.20, random_state=SEED,
                                        stratify=strata(frame))
    valid, test = train_test_split(temporary, test_size=0.50, random_state=SEED,
                                   stratify=strata(temporary))
    payload = {
        "train": sorted(int(index) for index in train.index),
        "valid": sorted(int(index) for index in valid.index),
        "test": sorted(int(index) for index in test.index),
    }
    split_hash = hashlib.sha256(json.dumps(
        payload, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    expected = "b9f47da3e4b77ed999444c7416bfc1b086ce22b9429b05de97ea139c18aeb3f3"
    if split_hash != expected:
        raise RuntimeError(f"Davis split mismatch: {split_hash}")
    processed = destination / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed / "processed_interactions.csv", index=False,
                 float_format="%.17g")
    split_folder = destination / "splits"
    split_folder.mkdir(parents=True, exist_ok=True)
    save_partition(train, "train", split_folder, ["Drug_ID", "Target_ID", "interaction_key"])
    save_partition(valid, "valid", split_folder, ["Drug_ID", "Target_ID", "interaction_key"])
    save_partition(test, "test", split_folder, ["Drug_ID", "Target_ID", "interaction_key"])
    write_json(split_folder / "split_manifest.json", {
        "seed": SEED,
        "protocol": "label-stratified pair-wise 80/10/10",
        "sizes": {"train": len(train), "valid": len(valid), "test": len(test)},
        "split_sha256": split_hash,
        "split_hash_definition": "SHA-256 of compact sorted JSON containing original processed dataframe indices",
        "dataset_sha256": sha256(source),
        "interaction_key_note": "Package-generated Drug_ID/Target_ID key; not a training input",
    })
    return {"frame": frame, "train": train, "valid": valid, "test": test,
            "dataset_sha256": sha256(source), "split_sha256": split_hash}


def export_kiba(destination: Path) -> dict:
    source = ROOT / "heret" / "KIBA_data.csv"
    copy_file(source, destination / "data" / "raw" / "KIBA_data.csv")
    required = ["Drug_ID", "Drug", "Target_ID", "Target", "Y"]
    frame = pd.read_csv(source, usecols=required)
    if frame[required].isna().any().any():
        raise RuntimeError("Unexpected KIBA missing values")
    frame["Y"] = pd.to_numeric(frame["Y"], errors="coerce")
    if not np.isfinite(frame["Y"]).all():
        raise RuntimeError("Unexpected KIBA non-finite labels")
    frame["source_row_index"] = frame.index.astype(np.int64)
    drug_map = {value: clean_smiles(value) for value in frame["Drug"].unique()}
    protein_map = {value: clean_protein(value) for value in frame["Target"].unique()}
    frame["Drug"] = frame["Drug"].map(drug_map)
    frame["Target"] = frame["Target"].map(protein_map)
    if frame[["Drug", "Target"]].isna().any().any():
        raise RuntimeError("KIBA canonicalization failed")
    frame["TargetFull"] = frame["Target"]
    frame["TargetFullLength"] = frame["Target"].str.len()
    window_map = {sequence: kinase_aware_window(sequence)
                  for sequence in frame["Target"].unique()}
    frame["TargetWindowStart"] = frame["Target"].map(
        {sequence: value[1] for sequence, value in window_map.items()}).astype(int)
    frame["Target"] = frame["Target"].map(
        {sequence: value[0] for sequence, value in window_map.items()})
    frame["processed_index"] = frame.index.astype(np.int64)
    frame["interaction_key"] = [
        hashlib.sha256(f"{drug_id}\n{target_id}".encode()).hexdigest()
        for drug_id, target_id in zip(frame["Drug_ID"], frame["Target_ID"])
    ]

    def strata(current: pd.DataFrame, bins: int = 10):
        q = min(bins, max(2, len(current) // 25))
        return pd.qcut(current["Y"].rank(method="first"), q=q,
                       labels=False, duplicates="drop")

    train, temporary = train_test_split(frame, test_size=0.20, random_state=SEED,
                                        stratify=strata(frame))
    valid, test = train_test_split(temporary, test_size=0.50, random_state=SEED,
                                   stratify=strata(temporary))
    package_payload = {
        "train": sorted(int(index) for index in train.index),
        "valid": sorted(int(index) for index in valid.index),
        "test": sorted(int(index) for index in test.index),
    }
    package_split_hash = hashlib.sha256(json.dumps(
        package_payload, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    processed = destination / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed / "processed_interactions.csv", index=False,
                 float_format="%.17g")
    split_folder = destination / "splits"
    split_folder.mkdir(parents=True, exist_ok=True)
    save_partition(train, "train", split_folder, ["Drug_ID", "Target_ID", "interaction_key"])
    save_partition(valid, "valid", split_folder, ["Drug_ID", "Target_ID", "interaction_key"])
    save_partition(test, "test", split_folder, ["Drug_ID", "Target_ID", "interaction_key"])
    write_json(split_folder / "split_manifest.json", {
        "seed": SEED,
        "protocol": "warm_label_stratified_80_10_10_v1",
        "sizes": {"train": len(train), "valid": len(valid), "test": len(test)},
        "original_execution_split_sha256": None,
        "package_generated_split_sha256": package_split_hash,
        "package_hash_definition": "SHA-256 of compact sorted JSON containing original processed dataframe indices",
        "dataset_sha256": sha256(source),
        "warm_overlap": {
            "valid_drugs_seen": float(valid.Drug.isin(set(train.Drug)).mean()),
            "valid_targets_seen": float(valid.Target.isin(set(train.Target)).mean()),
            "test_drugs_seen": float(test.Drug.isin(set(train.Drug)).mean()),
            "test_targets_seen": float(test.Target.isin(set(train.Target)).mean()),
        },
        "interaction_key_note": "Package-generated Drug_ID/Target_ID key; not a training input",
    })
    return {"frame": frame, "train": train, "valid": valid, "test": test,
            "dataset_sha256": sha256(source), "split_sha256": package_split_hash}


def export_bindingdb(destination: Path) -> dict:
    source = ROOT / "heret" / "BindingDB_Kd.csv"
    copy_file(source, destination / "data" / "raw" / "BindingDB_Kd.csv")
    raw = pd.read_csv(source, usecols=["Drug", "Target", "Y"])
    raw_count = len(raw)
    raw = raw.dropna().copy()
    raw = raw[pd.to_numeric(raw.Y, errors="coerce").notna()].copy()
    raw["Y_nM"] = raw.Y.astype(float)
    raw = raw[raw.Y_nM > 0].copy()
    raw["Y"] = -np.log10(raw.Y_nM / 1e9)
    raw = raw[raw.Y.between(2.0, 12.0)].copy()
    drug_map = {value: clean_smiles(value) for value in raw.Drug.unique()}
    protein_map = {value: clean_protein(value) for value in raw.Target.unique()}
    raw["Drug"] = raw.Drug.map(drug_map)
    raw["Target"] = raw.Target.map(protein_map)
    raw = raw.dropna(subset=["Drug", "Target"])
    raw = raw[raw.Target.str.len().between(30, 2000)]
    frame = (raw.groupby(["Drug", "Target"], as_index=False, sort=False)
             .agg(Y=("Y", "median"), replicate_count=("Y", "size")))
    frame["pair_key"] = [hashlib.sha256(f"{drug}\n{target}".encode()).hexdigest()
                         for drug, target in zip(frame.Drug, frame.Target)]
    frame["TargetFullLength"] = frame.Target.str.len()
    frame["processed_index"] = frame.index.astype(np.int64)
    strata = pd.qcut(frame.Y.rank(method="first"),
                     q=min(20, max(2, len(frame) // 100)), labels=False)
    train, temporary = train_test_split(frame, test_size=0.20, random_state=SEED,
                                        stratify=strata)
    temporary_strata = pd.qcut(temporary.Y.rank(method="first"),
                               q=min(10, max(2, len(temporary) // 50)), labels=False)
    valid, test = train_test_split(temporary, test_size=0.50, random_state=SEED,
                                   stratify=temporary_strata)
    payload = {name: sorted(part.pair_key.tolist())
               for name, part in (("train", train), ("valid", valid), ("test", test))}
    split_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    expected = "3f2d69381979ba0ad379a11a305715d52008dd6a8701f265fdf37012ccdfd944"
    if split_hash != expected:
        raise RuntimeError(f"BindingDB split mismatch: {split_hash}")
    processed = destination / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed / "processed_interactions.csv", index=False,
                 float_format="%.17g")
    split_folder = destination / "splits"
    split_folder.mkdir(parents=True, exist_ok=True)
    save_partition(train, "train", split_folder, ["pair_key"])
    save_partition(valid, "valid", split_folder, ["pair_key"])
    save_partition(test, "test", split_folder, ["pair_key"])
    write_json(split_folder / "split_manifest.json", {
        "seed": SEED,
        "protocol": "fixed stratified canonical-pair 80/10/10",
        "sizes": {"train": len(train), "valid": len(valid), "test": len(test)},
        "split_sha256": split_hash,
        "split_hash_definition": "SHA-256 of sorted split-name to sorted pair_key lists using json.dumps(sort_keys=True)",
        "dataset_sha256": sha256(source),
        "raw_rows": raw_count,
        "retained_preaggregation_rows": int(frame.replicate_count.sum()),
        "aggregation": "median pKd by canonical SMILES and cleaned full protein",
    })
    return {"frame": frame, "train": train, "valid": valid, "test": test,
            "dataset_sha256": sha256(source), "split_sha256": split_hash}


def capture_environment(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    copy_file(ROOT / "requirements.txt", destination / "requirements.txt")
    executable = ROOT / ".venv" / "Scripts" / "python.exe"
    if not executable.exists():
        executable = Path(sys.executable)
    freeze = subprocess.run([str(executable), "-m", "pip", "freeze"],
                            text=True, capture_output=True, check=True).stdout
    write_text(destination / "pip-freeze.txt", freeze)
    version_script = (
        "import json,platform,sys\n"
        "mods=['torch','torch_geometric','numpy','pandas','scipy','sklearn','rdkit','esm','entmax','matplotlib']\n"
        "out={'python':sys.version,'platform':platform.platform()}\n"
        "for name in mods:\n"
        " try:\n"
        "  m=__import__(name); out[name]=getattr(m,'__version__','NOT_EXPOSED')\n"
        " except Exception as e: out[name]='UNAVAILABLE: '+str(e)\n"
        "try:\n"
        " import torch; out['cuda_available']=torch.cuda.is_available(); out['cuda_runtime']=torch.version.cuda\n"
        " if torch.cuda.is_available(): out['gpu']=torch.cuda.get_device_name(0)\n"
        "except Exception: pass\n"
        "print(json.dumps(out,indent=2))\n"
    )
    versions = subprocess.run([str(executable), "-c", version_script], text=True,
                              capture_output=True, check=True).stdout
    write_text(destination / "software_versions.json", versions)


def copy_sources() -> None:
    code1 = PACKAGE / "code1_bindingdb_kd"
    for name in ["first-code.ipynb", "first_code_experiments.py", "bindingdb-kd-gcn.ipynb",
                 "notetttttttt.bat", "requirements.txt"]:
        copy_file(ROOT / name, code1 / "source" / name)
    copy_tree(ROOT / "first_code", code1 / "outputs" / "first_code")
    copy_tree(ROOT / "result1", code1 / "outputs" / "legacy_result1")
    for name in ["create_first_code_notebook.py", "prepare_bindingdb.py",
                 "execute_bindingdb_resume.py", "repair_notebook.py"]:
        if (ROOT / name).exists(): copy_file(ROOT / name, code1 / "source" / "provenance" / name)

    code2 = PACKAGE / "code2_davis"
    for name in ["gcn-drug-encoder -divse.ipynb", "requirements.txt"]:
        copy_file(ROOT / name, code2 / "source" / name)
    copy_tree(ROOT / "third-code-results", code2 / "outputs" / "third-code-results")
    copy_tree(ROOT / "artifacts" / "davis", code2 / "outputs" / "artifacts_davis")
    for name in ["third-code-results-before-adaptive-20260811",
                 "third-code-results-before-pareto-20260812", "third-code-results-etttt"]:
        copy_tree(ROOT / name, code2 / "outputs" / "legacy" / name)
    for name in ["gcn-drug-encoder -divse.original.ipynb", "gcn-drug-encoder -divse.pre-best.ipynb",
                 "gcn-drug-encoder -divse.pre-third.ipynb", "gcn-drug-encoder -divse.failed-hybrid.ipynb",
                 "build_third_davis_notebook.py", "correct_davis_notebook.py", "optimize_davis_notebook.py",
                 "repair_davis_notebook.py"]:
        if (ROOT / name).exists(): copy_file(ROOT / name, code2 / "source" / "provenance" / name)

    code3 = PACKAGE / "code3_kiba"
    for name in ["kiba-gcn-esm2.ipynb", "requirements.txt"]:
        copy_file(ROOT / name, code3 / "source" / name)
    copy_tree(ROOT / "artifacts" / "kiba", code3 / "outputs" / "artifacts_kiba")
    for name in ["kiba-gcn-esm2.original.ipynb", "kiba-gcn-esm2.pre-best.ipynb",
                 "optimize_kiba_notebook.py", "repair_kiba_notebook.py"]:
        if (ROOT / name).exists(): copy_file(ROOT / name, code3 / "source" / "provenance" / name)

    code4 = PACKAGE / "code4_davis_ablation"
    copy_tree(ROOT / "abliations-results-final", code4 / "outputs" / "abliations-results-final")
    copy_file(ROOT / "abliations-results-final" / "davis-unified-ablation-final.ipynb",
              code4 / "source" / "davis-unified-ablation-final.ipynb")
    for name in ["cat-dv-pv.ipynb", "bilinear-dv-pv.ipynb",
                 "bidirectional-cross-attention.ipynb"]:
        copy_file(ROOT / "Ablation Study" / name, code4 / "source" / "original_baselines" / name)
    copy_file(ROOT / "requirements.txt", code4 / "source" / "requirements.txt")


def copy_shared_resources() -> None:
    shared = PACKAGE / "shared-resources"
    copy_tree(ROOT / "artifacts" / "protein_embeddings_esm2_t30",
              shared / "protein_embeddings_esm2_t30")
    copy_tree(ROOT / "artifacts" / "torch", shared / "torch")
    write_text(shared / "README.txt",
               "Shared immutable ESM2 layer-30 residue cache and pretrained-model files.\n"
               "All four experiment folders reference these resources; they are stored once to avoid\n"
               "duplicating several gigabytes. Cache files are checksummed in the package manifest.\n")


def link_davis_data_to_ablation() -> None:
    source_root = PACKAGE / "code2_davis"
    target_root = PACKAGE / "code4_davis_ablation"
    for relative in [Path("data/raw/DAVIS.csv"),
                     Path("data/processed/processed_interactions.csv")]:
        hardlink_or_copy(source_root / relative, target_root / relative)
    for source in (source_root / "splits").glob("*"):
        if source.is_file():
            hardlink_or_copy(source, target_root / "splits" / source.name)


def write_configuration_summaries() -> None:
    binding_manifest = json.loads((ROOT / "first_code" / "08_calibrated_checkpoint_ensemble" /
                                   "run" / "run_manifest.json").read_text(encoding="utf-8"))
    binding_protocol = json.loads((ROOT / "first_code" / "08_calibrated_checkpoint_ensemble" /
                                   "protocol_integrity.json").read_text(encoding="utf-8"))
    write_json(PACKAGE / "code1_bindingdb_kd" / "configuration" / "executed_configuration.json",
               {"authoritative_case": "08_calibrated_checkpoint_ensemble",
                "run_manifest": binding_manifest, "protocol_integrity": binding_protocol})

    davis_report = json.loads((ROOT / "third-code-results" / "final-selected" /
                               "final_report.json").read_text(encoding="utf-8"))
    write_json(PACKAGE / "code2_davis" / "configuration" / "executed_configuration.json",
               {"authoritative_candidate": "fixed_adaptive_range",
                "selected_configuration": davis_report["selected_configuration"],
                "selected_epochs": davis_report["selected_epochs"],
                "dataset_sha256": davis_report["dataset_sha256"],
                "split_sha256": davis_report["split_sha256"],
                "posthoc": {"matrix_seeds": davis_report["matrix_seeds"],
                            "matrix_steps": davis_report["matrix_steps"],
                            "ensemble_weights": davis_report["ensemble_weights"],
                            "calibration": davis_report["calibration"]},
                "loss_coefficients": {"lambda_gate": 3e-6, "lambda_nci": 5e-4,
                                      "lambda_rank": 0.01, "lambda_corr": 0.005,
                                      "lambda_gate_locality": 0.0, "lambda_motif": 0.0,
                                      "lambda_diversity": 0.0, "lambda_align": 0.0}})

    kiba_manifest = json.loads((ROOT / "artifacts" / "kiba" / "exact_4b14ce9839dc" /
                                "config_15477670093d" / "run_manifest.json").read_text(encoding="utf-8"))
    kiba_report = json.loads((ROOT / "artifacts" / "kiba" / "exact_4b14ce9839dc" /
                              "config_15477670093d" / "validation_selected_test_report.json").read_text(encoding="utf-8"))
    write_json(PACKAGE / "code3_kiba" / "configuration" / "executed_configuration.json",
               {"authoritative_run": "config_15477670093d", "run_manifest": kiba_manifest,
                "validation_selected_report": kiba_report})

    ablation = json.loads((ROOT / "abliations-results-final" /
                           "ablation_results.json").read_text(encoding="utf-8"))
    write_json(PACKAGE / "code4_davis_ablation" / "configuration" /
               "all_ablation_configurations_and_results.json", ablation)
    preprocessing = {
        "code1_bindingdb_kd": {"raw_affinity_unit": "Kd_nM", "target_transform": "pKd = -log10(Kd_nM / 1e9)",
            "filters": ["non-missing", "numeric finite positive Kd", "pKd in [2,12]", "protein length 30..2000"],
            "drug_preprocessing": "RDKit canonical SMILES", "protein_preprocessing": "standard 20 amino acids",
            "duplicate_rule": "median pKd per canonical-SMILES/cleaned-protein pair", "split": "label-stratified pair-wise 80/10/10", "seed": 42},
        "code2_davis": {"raw_affinity_unit": "Kd_nM", "target_transform": "pKd = -log10(Kd_nM / 1e9)",
            "drug_preprocessing": "RDKit canonical SMILES and molecular graph", "protein_limit": 1024,
            "protein_window": "kinase-aware", "split": "censor-aware label-stratified pair-wise 80/10/10", "seed": 42},
        "code3_kiba": {"target_representation": "KIBA score, unchanged",
            "drug_preprocessing": "RDKit canonical SMILES and molecular graph", "protein_limit": 1024,
            "protein_window": "kinase-aware", "split": "warm label-stratified pair-wise 80/10/10 v1", "seed": 42},
        "code4_davis_ablation": {"shared_protocol": "identical to code2_davis", "matrix_x5": False,
            "identity_factor_embeddings": False, "residue_gate_penalty": False, "nci_guidance": False,
            "explanation_modules": False, "seed": 42},
    }
    for folder, settings in preprocessing.items():
        write_json(PACKAGE / folder / "configuration" / "preprocessing_settings.json", settings)


def write_package_documentation() -> None:
    write_text(PACKAGE / "README.txt", """SYSTEM-EXECUTION REPRODUCIBILITY PACKAGE
========================================

This directory contains the exact code, processed interactions, fixed split membership,
stored checkpoints, logs, histories, configurations, predictions, metrics and plots for
the three main DTA experiments and the unified Davis ablation study.

Authoritative experiments
-------------------------
1. code1_bindingdb_kd: first-code.ipynb + first_code_experiments.py;
   final case 08_calibrated_checkpoint_ensemble.
2. code2_davis: gcn-drug-encoder -divse.ipynb; final adaptive-gate neural checkpoint
   and separately reported validation-selected Matrix x5 post-hoc ensemble.
3. code3_kiba: kiba-gcn-esm2.ipynb; validation-selected calibrated checkpoint ensemble.
4. code4_davis_ablation: davis-unified-ablation-final.ipynb; concatenation, bilinear,
   and bidirectional-cross-attention baselines.

The large immutable ESM2 residue cache and torch pretrained-model cache are kept once
under shared-resources. They are not duplicated into each code folder.

Reproduction
------------
- Run reproduction\\regenerate_reported_results.py to regenerate metric tables,
  rankings, and stored-result percentage improvements without manually entered values.
- Run reproduction\\verify_system_execution.py --write-checksums to verify predictions,
  dataset hashes, split counts, and generate SHA256SUMS.csv.
- Run reproduction\\prepare_system_execution_runtime.py once to create a hard-linked
  compatibility view, allowing the exact unmodified notebooks to run from the package root.
- Full-precision KIBA predictions are exported by deterministic reevaluation of the
  exact stored checkpoints; the export manifest explicitly records this provenance.

The untouched test labels were never used for checkpoint, ensemble-weight, calibration,
or hyperparameter selection. See each run manifest and configuration directory.
""")
    descriptions = {
        "code1_bindingdb_kd": "BindingDB_Kd main experiment. Authoritative run: 08_calibrated_checkpoint_ensemble. Historical result1 is preserved as non-authoritative legacy material.\n",
        "code2_davis": "Davis main experiment. Authoritative neural run: fixed_adaptive_range; Matrix x5 is post-hoc. Superseded runs are explicitly stored under outputs/legacy.\n",
        "code3_kiba": "KIBA main experiment. Authoritative run: exact_4b14ce9839dc/config_15477670093d.\n",
        "code4_davis_ablation": "Davis ablations: concatenation, bilinear fusion, and bidirectional cross-attention.\n",
    }
    for folder, description in descriptions.items():
        write_text(PACKAGE / folder / "README.txt", description +
                   "source/ contains executable code; data/ and splits/ contain exact inputs;\n"
                   "configuration/ records executed settings; outputs/ preserves all stored artifacts.\n")
    write_text(PACKAGE / "regenerate_results.bat",
               "@echo off\r\n..\\.venv\\Scripts\\python.exe reproduction\\regenerate_reported_results.py\r\npause\r\n")
    write_text(PACKAGE / "verify_package.bat",
               "@echo off\r\n..\\.venv\\Scripts\\python.exe reproduction\\verify_system_execution.py\r\npause\r\n")
    write_text(PACKAGE / "prepare_runtime_layout.bat",
               "@echo off\r\n..\\.venv\\Scripts\\python.exe reproduction\\prepare_system_execution_runtime.py\r\npause\r\n")


def main() -> None:
    if PACKAGE.exists():
        raise RuntimeError(f"Refusing to overwrite existing package: {PACKAGE}")
    PACKAGE.mkdir()
    copy_sources()
    davis = export_davis(PACKAGE / "code2_davis")
    kiba = export_kiba(PACKAGE / "code3_kiba")
    binding = export_bindingdb(PACKAGE / "code1_bindingdb_kd")
    link_davis_data_to_ablation()
    copy_shared_resources()
    capture_environment(PACKAGE / "shared-resources" / "environment")
    write_configuration_summaries()
    write_package_documentation()

    manuscript_files = [
        "Reviewer3_Experimental_Evidence.txt", "section4.txt", "4sectiont3.txt",
        "4sectioon4.txt", "4section5.txt", "4section6.txt", "4section7.txt",
        "4section8-t.txt", "4section9-t.txt", "4section10.txt", "4section11.txt",
        "4section12.txt", "4section13.txt", "4section14.txt", "415algo.txt", "t5.txt",
    ]
    for name in manuscript_files:
        if (ROOT / name).exists():
            copy_file(ROOT / name, PACKAGE / "manuscript-evidence" / name)

    for name in ["build_system_execution.py", "regenerate_reported_results.py",
                 "verify_system_execution.py", "export_kiba_full_precision_predictions.py",
                 "prepare_system_execution_runtime.py"]:
        if (ROOT / name).exists():
            copy_file(ROOT / name, PACKAGE / "reproduction" / name)

    summary = {
        "package": "system-execution",
        "created_by": "build_system_execution.py",
        "seed": SEED,
        "experiments": {
            "code1_bindingdb_kd": {"dataset_sha256": binding["dataset_sha256"],
                                    "split_sha256": binding["split_sha256"]},
            "code2_davis": {"dataset_sha256": davis["dataset_sha256"],
                             "split_sha256": davis["split_sha256"]},
            "code3_kiba": {"dataset_sha256": kiba["dataset_sha256"],
                            "full_precision_predictions": "inference-only checkpoint reevaluation; see outputs/full_precision_predictions/prediction_export_manifest.json",
                            "original_split_sha256": None,
                            "package_generated_split_sha256": kiba["split_sha256"]},
            "code4_davis_ablation": {"uses_exact_code2_davis_dataset_and_split": True},
        },
        "shared_resources": ["protein_embeddings_esm2_t30", "torch"],
        "test_labels_used_for_selection": False,
    }
    write_json(PACKAGE / "PACKAGE_MANIFEST.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
