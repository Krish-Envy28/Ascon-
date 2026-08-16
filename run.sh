#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  Ascon — Raspberry Pi / Linux Launcher
#  Activates the virtual environment (creates it if missing)
#  then hands control to start_ascon.py.
# ─────────────────────────────────────────────────────────────

cd "$(dirname "$0")"

echo ""
echo "  Starting Ascon..."
echo ""

# If venv already exists, activate it so start_ascon.py detects
# it's already in the venv and skips the re-launch step.
if [ -f "venv/bin/activate" ]; then
    source "venv/bin/activate"
    python start_ascon.py
else
    # No venv yet — run with python3 so start_ascon.py creates it
    python3 start_ascon.py
fi

read -p "Press Enter to exit..."
