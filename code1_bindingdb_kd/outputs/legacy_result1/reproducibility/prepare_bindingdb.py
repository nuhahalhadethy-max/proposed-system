"""Build the notebook's three-column BindingDB Kd input deterministically.

The original Kaggle dataset referenced by the notebook is no longer publicly
accessible.  This converts the public BindingDB-for-DTA Kd table without
discarding the supplied processed pKd values.  The notebook expects Kd in nM
and converts it back to pKd with ``-log10(Y / 1e9)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_URL = "https://www.kaggle.com/datasets/christang0002/bindingdb-for-dta"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/bindingdb-for-dta/Kd_bind.tsv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/BindingDB_Kd.csv")
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.source, sep="\t")
    required = {"smiles", "target_seq", "affinity"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing source columns: {sorted(missing)}")

    affinity = pd.to_numeric(frame["affinity"], errors="coerce")
    valid = (
        frame["smiles"].notna()
        & frame["target_seq"].notna()
        & affinity.notna()
        & np.isfinite(affinity)
    )
    if not valid.all():
        frame = frame.loc[valid].copy()
        affinity = affinity.loc[valid]

    # Convert supplied pKd to the nanomolar Kd expected by the notebook.
    kd_nm = np.power(10.0, 9.0 - affinity.to_numpy(dtype=np.float64))
    output = pd.DataFrame(
        {
            "Drug": frame["smiles"].astype(str).to_numpy(),
            "Target": frame["target_seq"].astype(str).to_numpy(),
            "Y": kd_nm,
        }
    )
    if not np.isfinite(output["Y"]).all() or not (output["Y"] > 0).all():
        raise ValueError("Derived Kd values must be finite and positive")

    round_trip = -np.log10(output["Y"].to_numpy() / 1e9)
    max_error = float(np.max(np.abs(round_trip - affinity.to_numpy())))
    if max_error > 1e-10:
        raise ValueError(f"pKd round-trip error too large: {max_error}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": SOURCE_URL,
        "source_file": str(args.source),
        "source_sha256": sha256(args.source),
        "output_file": str(args.output),
        "output_sha256": sha256(args.output),
        "rows": int(len(output)),
        "columns": output.columns.tolist(),
        "unique_drugs_raw": int(output["Drug"].nunique()),
        "unique_targets_raw": int(output["Target"].nunique()),
        "pkd_min": float(round_trip.min()),
        "pkd_max": float(round_trip.max()),
        "pkd_round_trip_max_abs_error": max_error,
        "conversion": "Y_nM = 10 ** (9 - affinity_pKd)",
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
