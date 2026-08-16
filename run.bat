@echo off
title Ascon AI Assistant
cd /d "%~dp0"

:: ─────────────────────────────────────────────────────────────
::  Ascon — Windows Launcher
::  Activates the virtual environment (creates it if missing)
::  then hands control to start_ascon.py.
:: ─────────────────────────────────────────────────────────────

:: If venv already exists, activate it first so start_ascon.py
:: detects it immediately and skips the re-launch step.
if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
)

python start_ascon.py
pause
