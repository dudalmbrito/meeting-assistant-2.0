@echo off
setlocal
cd /d "%~dp0"
REM Checkout MOVER: variavel MOVER_ROOT, senao "mover_root" do config.json, senao ..\MeetingAssistant
if not defined MOVER_ROOT if exist config.json (
  for /f "usebackq delims=" %%R in (`powershell -NoProfile -Command "try { (Get-Content -Raw 'config.json' | ConvertFrom-Json).mover_root } catch {}"`) do set "MOVER_ROOT=%%R"
)
if not defined MOVER_ROOT set "MOVER_ROOT=..\MeetingAssistant"
REM caminhos relativos partem desta pasta
pushd "%MOVER_ROOT%" 2>nul || (
  echo Pasta MOVER nao encontrada: %MOVER_ROOT%
  echo Defina MOVER_ROOT ou "mover_root" no config.json.
  exit /b 1
)
set "MOVER_ROOT=%CD%"
popd
REM Python do ambiente MOVER: variavel MOVER_PYTHON, senao .venv-diarization do checkout
if not defined MOVER_PYTHON set "MOVER_PYTHON=%MOVER_ROOT%\.venv-diarization\Scripts\python.exe"
if not exist "%MOVER_PYTHON%" (
  echo Python do MOVER nao encontrado: %MOVER_PYTHON%
  echo Defina MOVER_PYTHON ou crie o ambiente .venv-diarization no checkout MOVER.
  exit /b 1
)
"%MOVER_PYTHON%" -B web.py
