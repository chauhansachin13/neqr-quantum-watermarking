@echo off
rem PhotoShield for Windows: double-click this file.
rem The first run sets everything up (a few minutes); later runs start at once.
setlocal
cd /d "%~dp0"
title PhotoShield

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto :nopython
%PY% -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>nul
if errorlevel 1 goto :nopython

if exist ".venv\Scripts\qwm.exe" goto :ready
echo Setting up PhotoShield. This happens once and takes a few minutes ...
%PY% -m venv .venv
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto :failed

:ready
if defined PHOTOSHIELD_CHECK goto :check
echo.
echo Starting PhotoShield. Your browser opens by itself.
echo Close this window to stop the app.
".venv\Scripts\qwm.exe" ui
if errorlevel 1 goto :failed
exit /b 0

:check
".venv\Scripts\qwm.exe" demo
if errorlevel 1 goto :failed
echo PhotoShield is installed correctly.
exit /b 0

:nopython
echo Python 3.10 or newer was not found.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH" in the installer.
echo Then run this file again.
if not defined PHOTOSHIELD_CHECK pause
exit /b 1

:failed
echo.
echo Something went wrong. The messages above say what.
if not defined PHOTOSHIELD_CHECK pause
exit /b 1
