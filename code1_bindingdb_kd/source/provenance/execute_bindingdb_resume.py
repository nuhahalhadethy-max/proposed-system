"""Crash-aware notebook executor used by run_bindingdb.bat."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbconvert.preprocessors import ExecutePreprocessor


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "bindingdb-kd-gcn.ipynb"
RUNNING_NOTEBOOK = ROOT / "bindingdb-kd-gcn.running.ipynb"
FAILED_NOTEBOOK = ROOT / "bindingdb-kd-gcn.failed.ipynb"
STATUS_FILE = ROOT / "artifacts" / "execution_status.json"
PROGRESS_ROOT = ROOT / "artifacts" / "runs"
FINISH_MARKER = "barq iam finished back to codex and i will do the rest"
KERNEL_NAME = "bindingdb-gcn"


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def keep_windows_awake(enable: bool) -> None:
    if os.name != "nt":
        return
    es_continuous = 0x80000000
    es_system_required = 0x00000001
    flags = es_continuous | es_system_required if enable else es_continuous
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def validate() -> list[str]:
    required = [
        NOTEBOOK,
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / "requirements.txt",
        ROOT / "heret" / "BindingDB_Kd.csv",
        ROOT / "artifacts" / "torch" / "hub" / "checkpoints" / "esm2_t30_150M_UR50D.pt",
    ]
    problems = [f"Missing required file: {path}" for path in required if not path.is_file()]
    kernels = KernelSpecManager().find_kernel_specs()
    if KERNEL_NAME not in kernels:
        problems.append(f"Kernel {KERNEL_NAME!r} is not registered")
    try:
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(notebook)
        if notebook.metadata.get("kernelspec", {}).get("name") != KERNEL_NAME:
            problems.append("Notebook kernelspec does not select bindingdb-gcn")
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                compile(cell.source, f"cell_{index}", "exec")
        if FINISH_MARKER not in notebook.cells[-1].source:
            problems.append("Final finish-marker cell is missing")
    except Exception as exc:
        problems.append(f"Notebook validation failed: {exc}")
    return problems


def progress_monitor(stop: threading.Event, initial_offsets: dict[Path, int]) -> None:
    offsets = dict(initial_offsets)
    while not stop.wait(2.0):
        for progress_file in PROGRESS_ROOT.glob("**/training_progress.jsonl"):
            with progress_file.open("r", encoding="utf-8") as handle:
                handle.seek(offsets.get(progress_file, 0))
                for line in handle:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("event") == "epoch":
                        print(
                            "[progress] epoch {epoch}: train RMSE={train_rmse:.4f}, "
                            "valid RMSE={valid_rmse:.4f}, CI={ci:.4f}, "
                            "Pearson={pearson:.4f}, {seconds:.0f}s, saved={saved}".format(**item),
                            flush=True,
                        )
                    elif item.get("event") == "run_start":
                        print(
                            f"[progress] notebook run started; resume epoch="
                            f"{item.get('start_epoch', 0)} / {item.get('epoch_limit')}",
                            flush=True,
                        )
                offsets[progress_file] = handle.tell()


def output_contains_marker(notebook) -> bool:
    for output in notebook.cells[-1].get("outputs", []):
        if FINISH_MARKER in "".join(output.get("text", "")):
            return True
    return False


def execute() -> int:
    problems = validate()
    if problems:
        print("Preflight failed:")
        for problem in problems:
            print(f"  - {problem}")
        return 2

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    start_time = time.time()
    atomic_json(
        STATUS_FILE,
        {"status": "running", "started": start_time, "notebook": str(NOTEBOOK)},
    )
    print("Preflight passed.")
    print("Executing with the project-local bindingdb-gcn kernel.")
    print("The run is restart-safe after every completed epoch.")

    initial_offsets = {
        path: path.stat().st_size
        for path in PROGRESS_ROOT.glob("**/training_progress.jsonl")
    }
    stop_monitor = threading.Event()
    monitor = threading.Thread(
        target=progress_monitor, args=(stop_monitor, initial_offsets), daemon=True
    )
    monitor.start()
    keep_windows_awake(True)
    try:
        executor = ExecutePreprocessor(
            timeout=None,
            kernel_name=KERNEL_NAME,
            allow_errors=False,
        )
        executor.preprocess(notebook, {"metadata": {"path": str(ROOT)}})
        nbformat.write(notebook, RUNNING_NOTEBOOK)
        if not output_contains_marker(notebook):
            raise RuntimeError("Notebook ended without the required finish marker")
        os.replace(RUNNING_NOTEBOOK, NOTEBOOK)
        elapsed = time.time() - start_time
        atomic_json(
            STATUS_FILE,
            {
                "status": "complete",
                "started": start_time,
                "finished": time.time(),
                "elapsed_seconds": elapsed,
                "finish_marker": FINISH_MARKER,
            },
        )
        print(f"\n{FINISH_MARKER}")
        print(f"Notebook completed in {elapsed / 60:.1f} minutes.")
        return 0
    except BaseException as exc:
        nbformat.write(notebook, FAILED_NOTEBOOK)
        atomic_json(
            STATUS_FILE,
            {
                "status": "failed",
                "started": start_time,
                "failed": time.time(),
                "error": f"{type(exc).__name__}: {exc}",
                "resume_instruction": "Run run_bindingdb.bat again; completed epochs are preserved.",
            },
        )
        print("\nExecution stopped before completion.")
        traceback.print_exc()
        print("Run run_bindingdb.bat again to resume from the last completed epoch.")
        return 1
    finally:
        keep_windows_awake(False)
        stop_monitor.set()
        monitor.join(timeout=3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="validate without executing")
    args = parser.parse_args()
    if args.check:
        problems = validate()
        if problems:
            print("CHECK FAILED")
            print("\n".join(f"- {problem}" for problem in problems))
            return 2
        print("CHECK PASSED")
        print(f"Notebook: {NOTEBOOK.name}")
        print(f"Kernel: {KERNEL_NAME}")
        print("Dataset/config-isolated resume: ready")
        print(f"Finish marker: {FINISH_MARKER}")
        return 0
    return execute()


if __name__ == "__main__":
    raise SystemExit(main())
