from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_package() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here / "system-execution", here.parent if here.name == "reproduction" else here]:
        if (candidate / "PACKAGE_MANIFEST.json").exists():
            return candidate
    raise FileNotFoundError("system-execution/PACKAGE_MANIFEST.json was not found")


def metrics(label, prediction):
    from scipy.stats import pearsonr
    label = np.asarray(label, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    mse = float(np.mean((prediction - label) ** 2))
    return {"mse": mse, "rmse": float(np.sqrt(mse)),
            "pearson": float(pearsonr(label, prediction).statistic)}


def close_dict(calculated, expected, tolerance=1e-9):
    return {key: abs(float(calculated[key]) - float(expected[key])) <= tolerance
            for key in calculated if key in expected}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-checksums", action="store_true")
    args = parser.parse_args()
    package = locate_package()
    manifest = json.loads((package / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    checks = []

    required = [
        "code1_bindingdb_kd/source/first-code.ipynb",
        "code1_bindingdb_kd/source/first_code_experiments.py",
        "code2_davis/source/gcn-drug-encoder -divse.ipynb",
        "code3_kiba/source/kiba-gcn-esm2.ipynb",
        "code4_davis_ablation/source/davis-unified-ablation-final.ipynb",
        "code1_bindingdb_kd/splits/split_manifest.json",
        "code2_davis/splits/split_manifest.json",
        "code3_kiba/splits/split_manifest.json",
        "code4_davis_ablation/splits/split_manifest.json",
    ]
    for relative in required:
        checks.append({"check": f"exists:{relative}", "passed": (package / relative).exists()})

    for code in ["code1_bindingdb_kd", "code2_davis", "code3_kiba"]:
        split = json.loads((package / code / "splits/split_manifest.json").read_text(encoding="utf-8"))
        actual = {name: len(pd.read_csv(package / code / f"splits/{name}.csv")) for name in ["train", "valid", "test"]}
        checks.append({"check": f"split_counts:{code}", "passed": actual == split["sizes"],
                       "actual": actual, "expected": split["sizes"]})

    data_paths = {
        "code1_bindingdb_kd": "data/raw/BindingDB_Kd.csv",
        "code2_davis": "data/raw/DAVIS.csv",
        "code3_kiba": "data/raw/KIBA_data.csv",
    }
    for code, relative in data_paths.items():
        actual = sha256(package / code / relative)
        expected = manifest["experiments"][code]["dataset_sha256"]
        checks.append({"check": f"dataset_sha256:{code}", "passed": actual == expected,
                       "actual": actual, "expected": expected})

    davis_csv = package / "code2_davis/outputs/third-code-results/final-selected/test_predictions.csv"
    davis_report = json.loads((package / "code2_davis/outputs/third-code-results/final-selected/final_report.json").read_text(encoding="utf-8"))
    df = pd.read_csv(davis_csv)
    for column, expected_name in [("standalone_neural_prediction", "standalone_neural_test_metrics"),
                                  ("final_ensemble_prediction", "test_metrics")]:
        calculated = metrics(df["label"], df[column])
        comparison = close_dict(calculated, davis_report[expected_name], tolerance=2e-6)
        checks.append({"check": f"prediction_metrics:Davis:{column}", "passed": all(comparison.values()),
                       "calculated": calculated, "field_matches": comparison})

    binding_csv = package / "code1_bindingdb_kd/outputs/first_code/08_calibrated_checkpoint_ensemble/run/test_predictions.csv"
    binding_report = json.loads((binding_csv.parent / "metrics.json").read_text(encoding="utf-8"))
    df = pd.read_csv(binding_csv)
    calculated = metrics(df["label_pKd"], df["prediction_pKd"])
    comparison = close_dict(calculated, binding_report["test"], tolerance=2e-6)
    checks.append({"check": "prediction_metrics:BindingDB_Kd", "passed": all(comparison.values()),
                   "calculated": calculated, "field_matches": comparison})

    kiba_csv = package / "code3_kiba/outputs/full_precision_predictions/test_predictions_full_precision.csv"
    if kiba_csv.exists():
        kiba_report = json.loads((package / "code3_kiba/outputs/artifacts_kiba/exact_4b14ce9839dc/config_15477670093d/validation_selected_test_report.json").read_text(encoding="utf-8"))
        df = pd.read_csv(kiba_csv)
        calculated = metrics(df["label"], df["final_calibrated_prediction"])
        # CUDA reductions can differ by a few last-place digits during checkpoint
        # reevaluation. The export manifest preserves the exact reevaluated values.
        comparison = close_dict(calculated, kiba_report["test_metrics"], tolerance=1e-5)
        checks.append({"check": "prediction_metrics:KIBA", "passed": all(comparison.values()),
                       "calculated": calculated, "field_matches": comparison})
    else:
        checks.append({"check": "prediction_metrics:KIBA", "passed": False,
                       "reason": "full-precision export missing"})

    if args.write_checksums:
        excluded = {"SHA256SUMS.csv", "verification_report.json",
                    "checksum_audit_stdout.log", "checksum_audit_stderr.log"}
        rows = []
        for path in sorted(p for p in package.rglob("*") if p.is_file() and p.name not in excluded):
            rows.append({"relative_path": path.relative_to(package).as_posix(),
                         "size_bytes": path.stat().st_size, "sha256": sha256(path)})
        with (package / "SHA256SUMS.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["relative_path", "size_bytes", "sha256"])
            writer.writeheader(); writer.writerows(rows)

    report = {"package": str(package), "all_checks_passed": all(item["passed"] for item in checks),
              "checks": checks, "checksums_written": args.write_checksums}
    (package / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
