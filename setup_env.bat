@echo off
rem Creates .venv in the project folder and installs requirements.txt.
rem If Python 3.12/3.13 is not on this computer, it is downloaded automatically into the .tools folder
rem of the project (with uv, or with the python.org installer as a fallback): no admin rights needed,
rem PATH and system settings are not changed. To remove everything, delete .venv and .tools.
rem Usage: double-click setup_env.bat   (other scripts call it as: setup_env.bat --no-pause)
rem Needs internet: about 0.5-1 GB is downloaded (TensorFlow is large).

setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

set "PAUSE_AT_END=1"
if /I "%~1"=="--no-pause" set "PAUSE_AT_END="

set "ROOT=%CD%"
set "TOOLS=%ROOT%\.tools"
set "VENV=%ROOT%\.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "PY_VERSION=3.12"
set "PY_FULL=3.12.10"
set "PY_URL=https://www.python.org/ftp/python/%PY_FULL%/python-%PY_FULL%-amd64.exe"
set "PY_DIR=%TOOLS%\python-%PY_FULL%"
set "CHECK=import sys, struct; sys.exit(0 if sys.version_info[:2] in ((3, 12), (3, 13)) and struct.calcsize('P') == 8 else 1)"
set "PY="
set "UV="

echo === Environment setup ===
echo Project folder: %ROOT%
echo.

rem ---- 0. a working .venv already exists: only (re)install packages
if exist "%VPY%" (
    "!VPY!" -c "!CHECK!" >nul 2>&1
    if not errorlevel 1 (
        echo Found existing .venv, reusing it.
        goto :install_packages
    )
    echo Existing .venv uses an unsupported Python, recreating it.
)
if exist "%VENV%" rmdir /s /q "%VENV%"

rem ---- 1. Python 3.12 / 3.13 already installed on the computer?
for %%V in (3.12 3.13) do (
    if not defined PY (
        py -%%V -c "!CHECK!" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "!CHECK!" >nul 2>&1 && set "PY=python"
)
if not defined PY if exist "%PY_DIR%\python.exe" set "PY="%PY_DIR%\python.exe""
if defined PY (
    echo Using installed Python: !PY!
    goto :make_venv
)

rem ---- 2. no suitable Python: download it with uv into .tools
echo Python 3.12/3.13 was not found on this computer.
echo It will be downloaded into: %TOOLS%
echo.
if not exist "%TOOLS%" mkdir "%TOOLS%"
set "UV_PYTHON_INSTALL_DIR=%TOOLS%\python"
set "UV_CACHE_DIR=%TOOLS%\uv-cache"
where uv >nul 2>&1 && set "UV=uv"
if not defined UV if exist "%TOOLS%\uv\uv.exe" set "UV=%TOOLS%\uv\uv.exe"
if not defined UV (
    echo Downloading uv ...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; $env:UV_INSTALL_DIR='!TOOLS!\uv'; $env:UV_NO_MODIFY_PATH='1'; $env:INSTALLER_NO_MODIFY_PATH='1'; irm https://astral.sh/uv/install.ps1 | iex"
    if exist "!TOOLS!\uv\uv.exe" set "UV=!TOOLS!\uv\uv.exe"
)
if defined UV (
    echo Downloading Python %PY_VERSION% and creating .venv with uv ...
    "!UV!" venv --seed --python %PY_VERSION% "!VENV!"
    if not errorlevel 1 goto :check_venv
    echo uv could not create the environment, trying the python.org installer.
    if exist "!VENV!" rmdir /s /q "!VENV!"
    set "UV="
) else (
    echo uv could not be downloaded, trying the python.org installer.
)

rem ---- 3. fallback: official python.org installer, per user, into .tools
if not exist "%PY_DIR%\python.exe" (
    echo Downloading Python %PY_FULL% from python.org ...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri '%PY_URL%' -OutFile '!TOOLS!\python-installer.exe'"
    if not exist "!TOOLS!\python-installer.exe" goto :no_python
    echo Installing Python %PY_FULL% for the current user into .tools ^(1-2 min^) ...
    "!TOOLS!\python-installer.exe" /quiet InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0 Shortcuts=0 AssociateFiles=0 TargetDir="!PY_DIR!"
)
if not exist "%PY_DIR%\python.exe" goto :no_python
set "PY="%PY_DIR%\python.exe""

:make_venv
echo Creating virtual environment .venv ...
%PY% -m venv "%VENV%"
if errorlevel 1 goto :fail

:check_venv
"%VPY%" -c "%CHECK%"
if errorlevel 1 goto :fail

:install_packages
echo.
echo Installing packages from requirements.txt. TensorFlow is large, this can take several minutes ...
if defined UV (
    "!UV!" pip install --python "!VPY!" -r requirements.txt
) else (
    "!VPY!" -m pip install --upgrade pip
    "!VPY!" -m pip install -r requirements.txt
)
if errorlevel 1 goto :pip_fail

rem ---- check that everything imports
"%VPY%" -c "import tensorflow as tf, keras, numba, scipy, skimage, matplotlib, PIL; print('TensorFlow', tf.__version__, '| Keras', keras.__version__)"
if errorlevel 1 goto :fail

echo.
echo Environment is ready.
echo   Test ^(compression, SSIM, bpp, BD-Rate; 1-2 min^):  test.bat
echo   Training ^(many hours on CPU^):                       train.bat
echo Note: on Windows TensorFlow runs on CPU only.
goto :done

:no_python
echo.
echo [ERROR] Python could not be downloaded. Check the internet connection, or install
echo         Python 3.12 from https://www.python.org/downloads/windows/ with
echo         "Add python.exe to PATH" ticked, then run this script again.
goto :fail

:pip_fail
echo.
echo [ERROR] Package installation failed.
echo         If the error mentions a path that is too long, or the folder name has non-Latin letters,
echo         copy the project to a short path such as C:\IMNC, delete .venv there and run again.
goto :fail

:fail
echo.
echo [ERROR] Setup failed, see the messages above.
if defined PAUSE_AT_END pause
endlocal & exit /b 1

:done
if defined PAUSE_AT_END pause
endlocal & exit /b 0
