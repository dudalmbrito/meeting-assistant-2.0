@echo off
setlocal
cd /d "%~dp0"
if not defined MOVER_ROOT set "MOVER_ROOT=%~dp0..\MeetingAssistant"
if not exist "%MOVER_ROOT%\.venv-diarization\Scripts\python.exe" (
  echo MOVER Python environment not found. Set MOVER_ROOT to the existing checkout.
  exit /b 1
)
"%MOVER_ROOT%\.venv-diarization\Scripts\python.exe" -B web.py
