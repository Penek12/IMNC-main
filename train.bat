@echo off
rem Training: fine-tunes the baseline AE with the RD loss for b = 1..4 (300 epochs each).
rem If the environment does not exist yet, setup_env.bat is run first (it downloads Python if needed).
rem Extra arguments are passed to the script, e.g.  train.bat --bits 2 --epochs 5 --out-dir output_demo
rem Without --out-dir the trained models in output\models_rdloss are overwritten.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo .venv not found, running setup_env.bat first ...
    call setup_env.bat --no-pause
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" utilities\AE_RDLoss.py train --bits 1 2 3 4 --loss ssim --lmbda 0.1 --init baseline --epochs 300 --lr 1e-4 --lr-decay cosine %*
set "RC=%errorlevel%"
if "%~1"=="" pause
exit /b %RC%
