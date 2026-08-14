from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
if ROOT.name == "reproduction":
    ROOT = ROOT.parent.parent


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text); stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-evaluate the final KIBA checkpoints and export full-precision predictions.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    notebook_path = ROOT / "kiba-gcn-esm2.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    old_cwd = Path.cwd()
    os.chdir(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    log_path = output / "checkpoint_reevaluation.log"
    try:
        # Keep the long checkpoint reevaluation log file-backed. This also makes the
        # export safe when launched from a BAT file whose console is later closed.
        with log_path.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            for cell_number in [1, 2, 5]:
                source = "".join(notebook["cells"][cell_number].get("source", []))
                print(f"\n=== EXECUTING NOTEBOOK CELL {cell_number} ===")
                exec(compile(source, f"{notebook_path.name}:cell_{cell_number}", "exec"), namespace)
    finally:
        os.chdir(old_cwd)

    required = ["validation_predictions", "test_predictions", "validation_labels", "test_labels",
                "weights", "slope", "intercept", "valid_dataset", "test_dataset",
                "selected_validation", "selected_test", "checkpoint_specs_for_weights"]
    missing = [name for name in required if name not in namespace]
    if missing:
        raise RuntimeError(f"Notebook reevaluation did not expose required values: {missing}")

    weights = np.asarray(namespace["weights"], dtype=np.float64)
    slope, intercept = float(namespace["slope"]), float(namespace["intercept"])
    names = [name for name, _ in namespace["checkpoint_specs_for_weights"]]

    def export(split: str, dataset_name: str, labels_name: str, predictions_name: str):
        dataset = namespace[dataset_name]
        labels = np.asarray(namespace[labels_name], dtype=np.float64)
        predictions = [np.asarray(item, dtype=np.float64) for item in namespace[predictions_name]]
        frame = dataset.df.reset_index(drop=True).copy()
        result = pd.DataFrame({"split_position": np.arange(len(labels), dtype=np.int64)})
        for column in ["Drug_ID", "Target_ID"]:
            if column in frame:
                result[column] = frame[column].astype(str)
        result["label"] = labels
        safe_names = [name.lower().replace(" ", "_") for name in names]
        for name, values in zip(safe_names, predictions):
            result[f"prediction_{name}"] = values
        raw = weights @ np.vstack(predictions)
        final = slope * raw + intercept
        result["raw_weighted_prediction"] = raw
        result["final_calibrated_prediction"] = final
        result["final_residual"] = final - labels
        result.to_csv(output / f"{split}_predictions_full_precision.csv", index=False, float_format="%.17g")
        np.savez_compressed(output / f"{split}_predictions_full_precision.npz",
                            labels=labels, predictions=np.vstack(predictions), weights=weights,
                            raw_weighted_prediction=raw, final_calibrated_prediction=final)

    export("validation", "valid_dataset", "validation_labels", "validation_predictions")
    export("test", "test_dataset", "test_labels", "test_predictions")
    report = {
        "provenance": "Deterministic reevaluation of the exact validation-selected stored KIBA checkpoints; no training was performed.",
        "source_notebook": str(notebook_path),
        "checkpoint_names": names,
        "weights": {name: float(value) for name, value in zip(names, weights)},
        "calibration": {"slope": slope, "intercept": intercept},
        "validation_metrics": namespace["selected_validation"],
        "test_metrics": namespace["selected_test"],
        "test_labels_used_for_selection": False,
    }
    (output / "prediction_export_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full-precision KIBA predictions to {output}")


if __name__ == "__main__":
    main()
