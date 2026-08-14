from __future__ import annotations

import os
import shutil
from pathlib import Path


def locate_package() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here / "system-execution", here.parent if here.name == "reproduction" else here]:
        if (candidate / "PACKAGE_MANIFEST.json").exists():
            return candidate
    raise FileNotFoundError("system-execution/PACKAGE_MANIFEST.json was not found")


def hardlink_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def mirror_files(source: Path, destination: Path) -> None:
    for path in source.rglob("*"):
        if path.is_file():
            hardlink_or_copy(path, destination / path.relative_to(source))


def main() -> None:
    package = locate_package()
    files = {
        package / "code1_bindingdb_kd/data/raw/BindingDB_Kd.csv": package / "heret/BindingDB_Kd.csv",
        package / "code2_davis/data/raw/DAVIS.csv": package / "heret/DAVIS.csv",
        package / "code3_kiba/data/raw/KIBA_data.csv": package / "heret/KIBA_data.csv",
        package / "code1_bindingdb_kd/source/first-code.ipynb": package / "first-code.ipynb",
        package / "code1_bindingdb_kd/source/first_code_experiments.py": package / "first_code_experiments.py",
        package / "code2_davis/source/gcn-drug-encoder -divse.ipynb": package / "gcn-drug-encoder -divse.ipynb",
        package / "code3_kiba/source/kiba-gcn-esm2.ipynb": package / "kiba-gcn-esm2.ipynb",
        package / "code4_davis_ablation/source/davis-unified-ablation-final.ipynb": package / "davis-unified-ablation-final.ipynb",
    }
    for source, destination in files.items():
        hardlink_or_copy(source, destination)
    mirror_files(package / "shared-resources/protein_embeddings_esm2_t30",
                 package / "artifacts/protein_embeddings_esm2_t30")
    mirror_files(package / "shared-resources/torch", package / "artifacts/torch")
    mirror_files(package / "code2_davis/outputs/artifacts_davis", package / "artifacts/davis")
    mirror_files(package / "code3_kiba/outputs/artifacts_kiba", package / "artifacts/kiba")
    mirror_files(package / "code1_bindingdb_kd/outputs/first_code", package / "first_code")
    mirror_files(package / "code4_davis_ablation/outputs/abliations-results-final",
                 package / "abliations-results-final")
    print(f"Runtime layout prepared at {package}")
    print("Start Jupyter with this directory as its working directory; the exact notebooks need no path edits.")


if __name__ == "__main__":
    main()
