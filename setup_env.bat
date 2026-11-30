@echo off
rem Creates a virtual environment .venv in the repository root and installs requirements.txt.
rem Usage: double-click setup_env.bat, or run it from cmd / PowerShell.
rem Needs Python 3.12 or 3.13 (64-bit) from python.org; the "py" launcher is used when available.

setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "VENV=.venv"
set "PY="

rem ---- find a suitable Python: py launcher first, then python from PATH
for %%V in (3.12 3.13) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys, struct; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) and struct.calcsize('P')==8 else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python 3.12 or 3.13 ^(64-bit^) not found.
    echo         Install it from https://www.python.org/downloads/windows/
    echo         and tick "Add python.exe to PATH" in the installer.
    goto :fail
)
echo Using: %PY%
%PY% --version

rem ---- create the virtual environment
if exist "%VENV%\Scripts\python.exe" (
    echo Virtual environment %VENV% already exists, reusing it.
) else (
    echo Creating virtual environment %VENV% ...
    %PY% -m venv "%VENV%" || goto :fail
)
set "VPY=%VENV%\Scripts\python.exe"

rem ---- install packages
"%VPY%" -m pip install --upgrade pip || goto :fail
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] pip install failed.
    echo         If the error mentions a path that is too long, enable long paths ^(PowerShell as admin^):
    echo         New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
    echo         or move the repository to a short path such as C:\IMNC and run this script again.
    goto :fail
)

rem ---- check that everything imports
"%VPY%" -c "import tensorflow as tf, keras, numba, scipy, skimage, matplotlib, PIL; print('TensorFlow', tf.__version__, '| Keras', keras.__version__, '| GPUs:', len(tf.config.list_physical_devices('GPU')))" || goto :fail

echo.
echo Environment is ready.
echo Activate it:   %VENV%\Scripts\activate        ^(cmd^)
echo                %VENV%\Scripts\Activate.ps1    ^(PowerShell^)
echo Evaluate:      python utilities\AE_RDLoss.py eval
echo Train:         python utilities\AE_RDLoss.py train --bits 1 2 3 4 --loss ssim --lmbda 0.1 --init baseline --epochs 300 --lr 1e-4 --lr-decay cosine
echo Note: on native Windows TensorFlow runs on CPU only; for GPU training use WSL2 or Linux.
endlocal
pause
exit /b 0

:fail
endlocal
pause
exit /b 1
