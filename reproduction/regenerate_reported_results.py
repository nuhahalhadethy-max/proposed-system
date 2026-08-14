from __future__ import annotations

import csv
import json
from pathlib import Path


def locate_package() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [here / "system-execution", here.parent if here.name == "reproduction" else here]
    for candidate in candidates:
        if (candidate / "PACKAGE_MANIFEST.json").exists():
            return candidate
    raise FileNotFoundError("system-execution/PACKAGE_MANIFEST.json was not found")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_metrics(dataset: str, configuration: str, split: str, metrics: dict, source: str) -> dict:
    return {
        "dataset": dataset,
        "configuration": configuration,
        "split": split,
        "rmse": metrics.get("rmse"),
        "mse": metrics.get("mse"),
        "ci": metrics.get("ci"),
        "pearson": metrics.get("pearson"),
        "source": source,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    package = locate_package()
    out = package / "generated-results"
    out.mkdir(exist_ok=True)

    binding_path = package / "code1_bindingdb_kd/outputs/first_code/08_calibrated_checkpoint_ensemble/run/metrics.json"
    davis_path = package / "code2_davis/outputs/third-code-results/final-selected/final_report.json"
    kiba_path = package / "code3_kiba/outputs/artifacts_kiba/exact_4b14ce9839dc/config_15477670093d/validation_selected_test_report.json"
    ablation_path = package / "code4_davis_ablation/outputs/abliations-results-final/ablation_results.json"
    binding, davis, kiba, ablation = map(load, [binding_path, davis_path, kiba_path, ablation_path])

    rows = []
    rows += [flatten_metrics("BindingDB_Kd", "08_calibrated_checkpoint_ensemble", "validation", binding["validation"], str(binding_path.relative_to(package))),
             flatten_metrics("BindingDB_Kd", "08_calibrated_checkpoint_ensemble", "test", binding["test"], str(binding_path.relative_to(package)))]
    neural_val = davis["selected_candidate_validation_metrics"]
    neural_test = davis["standalone_neural_test_metrics"]
    ensemble_test = davis["test_metrics"]
    rows += [flatten_metrics("Davis", "standalone_neural_main", "validation", neural_val, str(davis_path.relative_to(package))),
             flatten_metrics("Davis", "standalone_neural_main", "test", neural_test, str(davis_path.relative_to(package))),
             flatten_metrics("Davis", "neural_plus_matrix_x5", "test", ensemble_test, str(davis_path.relative_to(package)))]
    rows += [flatten_metrics("KIBA", "validation_selected_calibrated_ensemble", "validation", kiba["validation_metrics"], str(kiba_path.relative_to(package))),
             flatten_metrics("KIBA", "validation_selected_calibrated_ensemble", "test", kiba["test_metrics"], str(kiba_path.relative_to(package)))]
    write_csv(out / "main_experiment_metrics.csv", rows)

    ablation_rows = []
    raw_runs = ablation.get("baselines", ablation.get("runs", {}))
    if isinstance(raw_runs, list):
        iterable = [(item.get("slug", item.get("architecture", "unknown")), item) for item in raw_runs]
    else:
        iterable = list(raw_runs.items())
    for name, item in iterable:
        validation = item.get("validation", item.get("validation_metrics", {}))
        test = item.get("test", item.get("test_metrics", {}))
        if validation:
            ablation_rows.append(flatten_metrics("Davis", name, "validation", validation, str(ablation_path.relative_to(package))))
        if test:
            ablation_rows.append(flatten_metrics("Davis", name, "test", test, str(ablation_path.relative_to(package))))
    if ablation_rows:
        write_csv(out / "ablation_metrics.csv", ablation_rows)

    # All improvements below are derived directly from authoritative stored metrics.
    improvements = []
    comparisons = [
        ("Davis", "standalone_neural_main", neural_test, "neural_plus_matrix_x5", ensemble_test),
    ]
    if isinstance(raw_runs, list):
        test_runs = [(item.get("slug", item["architecture"]), item["test"]) for item in raw_runs]
        for (before_name, before), (after_name, after) in zip(test_runs, test_runs[1:]):
            comparisons.append(("Davis", before_name, before, after_name, after))
        main_reference = ablation.get("standalone_neural_main_reference")
        if main_reference:
            for before_name, before in test_runs:
                comparisons.append(("Davis", before_name, before, "standalone_neural_main", main_reference))
    for dataset, before_name, before, after_name, after in comparisons:
        improvements.append({
            "dataset": dataset,
            "from": before_name,
            "to": after_name,
            "absolute_rmse_reduction": before["rmse"] - after["rmse"],
            "relative_rmse_reduction_percent": (before["rmse"] - after["rmse"]) / before["rmse"] * 100,
            "absolute_mse_reduction": before["mse"] - after["mse"],
            "relative_mse_reduction_percent": (before["mse"] - after["mse"]) / before["mse"] * 100,
            "ci_difference": after["ci"] - before["ci"],
            "pearson_difference": after["pearson"] - before["pearson"],
        })
    write_csv(out / "derived_improvements.csv", improvements)

    test_rows = [row for row in rows if row["split"] == "test"]
    rankings = []
    for dataset in sorted({row["dataset"] for row in test_rows}):
        subset = [row for row in test_rows if row["dataset"] == dataset]
        for metric, reverse in [("rmse", False), ("mse", False), ("ci", True), ("pearson", True)]:
            ordered = sorted(subset, key=lambda row: float(row[metric]), reverse=reverse)
            for rank, row in enumerate(ordered, 1):
                rankings.append({"dataset": dataset, "metric": metric, "rank": rank,
                                 "configuration": row["configuration"], "value": row[metric]})
    write_csv(out / "rankings.csv", rankings)

    manifest = {
        "inputs": [str(path.relative_to(package)) for path in [binding_path, davis_path, kiba_path, ablation_path]],
        "outputs": ["main_experiment_metrics.csv", "ablation_metrics.csv", "derived_improvements.csv", "rankings.csv"],
        "manual_metric_values_used": False,
        "test_labels_used_for_selection": False,
    }
    (out / "regeneration_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Regenerated results in {out}")


if __name__ == "__main__":
    main()
