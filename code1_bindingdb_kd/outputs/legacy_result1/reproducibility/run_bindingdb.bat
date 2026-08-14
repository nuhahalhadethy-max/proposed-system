@echo off
setlocal
cd /d "%~dp0"
title BindingDB GCN - crash-safe notebook runner

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: The project environment .venv is missing.
    pause
    exit /b 2
)

set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "JUPYTER_PATH=%CD%\.venv\share\jupyter"
set "BINDINGDB_DATA=%CD%\data\BindingDB_Kd.csv"
set "DTI_ARTIFACT_DIR=%CD%\artifacts"
set "TORCH_HOME=%CD%\artifacts\torch"
set "PROTEIN_CACHE_DIR=%CD%\artifacts\protein_embeddings_esm2_t30"
set "DTI_RESUME=1"
set "DTI_EPOCHS=30"
set "DTI_MIN_EPOCHS=5"
set "DTI_PATIENCE=7"
set "DTI_WARMUP_EPOCHS=2"
set "DTI_LR=0.00004"
set "DTI_BATCH_SIZE=8"
set "DTI_MAX_PROTEIN_LEN=1024"
set "DTI_COMPILE=0"
set "DTI_MAX_ROWS="

if /I "%~1"=="--check" (
    ".venv\Scripts\python.exe" execute_bindingdb_resume.py --check
    echo.
    pause
    exit /b %ERRORLEVEL%
)

echo ==============================================================
echo BindingDB GCN automatic resume runner
echo ==============================================================
echo This will resume from the last saved model/state, run all cells,
echo verify the finish marker, and then open the finished notebook.
echo Progress is also saved to artifacts\training_progress.jsonl.
echo Closing this window stops the run; launching this BAT again resumes it.
echo ==============================================================
echo.

".venv\Scripts\python.exe" execute_bindingdb_resume.py
if errorlevel 1 (
    echo.
    echo The run did not finish. Read artifacts\execution_status.json.
    echo Your completed epoch checkpoint is preserved; run this BAT again.
    pause
    exit /b 1
)

echo.
echo barq iam finished back to codex and i will do the rest
echo Opening JupyterLab with bindingdb-kd-gcn.ipynb...
start "BindingDB JupyterLab" ".venv\Scripts\jupyter-lab.exe" "bindingdb-kd-gcn.ipynb"
exit /b 0
