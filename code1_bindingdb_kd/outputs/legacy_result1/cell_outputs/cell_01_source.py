from pathlib import Path
import importlib.metadata as metadata
import os
import platform
import sys

PROJECT_ROOT = Path.cwd().resolve()
DATA_PATH = Path(os.environ.get("BINDINGDB_DATA", PROJECT_ROOT / "data" / "BindingDB_Kd.csv"))
ARTIFACT_DIR = Path(os.environ.get("DTI_ARTIFACT_DIR", PROJECT_ROOT / "artifacts"))
TORCH_HOME = Path(os.environ.get("TORCH_HOME", ARTIFACT_DIR / "torch"))
PROTEIN_CACHE_DIR = Path(os.environ.get("PROTEIN_CACHE_DIR", ARTIFACT_DIR / "protein_embeddings_esm2_t30"))
for path in (ARTIFACT_DIR, TORCH_HOME, PROTEIN_CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("Project:", PROJECT_ROOT)
print("Data:", DATA_PATH)
print("Artifacts:", ARTIFACT_DIR)
