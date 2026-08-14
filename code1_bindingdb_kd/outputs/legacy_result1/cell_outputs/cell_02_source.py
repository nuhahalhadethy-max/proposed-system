required_packages = {
    "torch": "torch", "torch-geometric": "torch_geometric", "fair-esm": "esm",
    "rdkit": "rdkit", "numpy": "numpy", "pandas": "pandas",
    "scipy": "scipy", "scikit-learn": "sklearn", "entmax": "entmax",
}
missing = []
for distribution, module in required_packages.items():
    try:
        __import__(module)
    except Exception as exc:
        missing.append(f"{distribution}: {exc}")
if missing:
    raise RuntimeError("Environment is incomplete; run `.venv/Scripts/python -m pip install -r requirements.txt`\n" + "\n".join(missing))

import torch
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA runtime:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
