@echo off
setlocal
title KIBA Notebook Launcher

cd /d "%~dp0"

set "JUPYTER_EXE=%~dp0.venv\Scripts\jupyter.exe"
set "NOTEBOOK=%~dp0kiba-gcn-esm2.ipynb"

if not exist "%JUPYTER_EXE%" (
    echo ERROR: Project Jupyter executable was not found:
    echo %JUPYTER_EXE%
    echo.
    pause
    exit /b 1
)

if not exist "%NOTEBOOK%" (
    echo ERROR: Notebook was not found:
    echo %NOTEBOOK%
    echo.
    pause
    exit /b 1
)

echo ==============================================================
echo Opening KIBA notebook with the project .venv
echo ==============================================================
echo Notebook: kiba-gcn-esm2.ipynb
echo.
echo Jupyter will open it in your default browser.
echo You can select any installed kernel from the Kernel menu.
echo Keep this window open while using Jupyter.
echo Press Ctrl+C here when you want to stop the Jupyter server.
echo ==============================================================
echo.

"%JUPYTER_EXE%" lab "%NOTEBOOK%"

if errorlevel 1 (
    echo.
    echo Jupyter stopped with an error.
    pause
)

endlocal
