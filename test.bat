@echo off
rem Test: compresses the test images with the baseline AE, the new models and JPEG; prints SSIM, bpp and BD metrics.
rem If the environment does not exist yet, setup_env.bat is run first (it downloads Python if needed).
rem Results: output\rdloss_results.md, figures: doc\*.png
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo .venv not found, running setup_env.bat first ...
    call setup_env.bat --no-pause
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" utilities\AE_RDLoss.py eval %*
set "RC=%errorlevel%"
if "%~1"=="" pause
exit /b %RC%
