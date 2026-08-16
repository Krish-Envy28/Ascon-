#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  Ascon Auto-Start Service Installer for Raspberry Pi
# ─────────────────────────────────────────────────────────────
#  Sets up a systemd service so Ascon starts automatically
#  whenever the Raspberry Pi boots.
#
#  What this does
#  --------------
#  1. Waits for network AND sound hardware to be ready.
#  2. Runs Ascon using the isolated venv Python (not system Python).
#  3. Restarts automatically if Ascon crashes.
#  4. Streams logs to journalctl for easy debugging.
#
#  Usage
#  -----
#    sudo bash install_service.sh
# ─────────────────────────────────────────────────────────────

# Must be run as root
if [ "$EUID" -ne 0 ]; then
  echo "Please run as root: sudo bash install_service.sh"
  exit 1
fi

# Get the absolute path to the Ascon project directory
ASCON_DIR=$(dirname "$(readlink -f "$0")")
USER_NAME=$(logname 2>/dev/null || echo "${SUDO_USER:-pi}")
VENV_PYTHON="$ASCON_DIR/venv/bin/python"

echo ""
echo "========================================================"
echo "  Ascon — Raspberry Pi Auto-Start Installer"
echo "========================================================"
echo ""
echo "  Directory : $ASCON_DIR"
echo "  User      : $USER_NAME"
echo "  Python    : $VENV_PYTHON"
echo ""

# ── Check that venv exists ───────────────────────────────────
if [ ! -f "$VENV_PYTHON" ]; then
  echo "[!!] Virtual environment not found at: $VENV_PYTHON"
  echo ""
  echo "  Please run the launcher first to create it:"
  echo "    bash $ASCON_DIR/run.sh"
  echo ""
  exit 1
fi

echo "  [OK]  Virtual environment found"

# ── Check that .env exists ───────────────────────────────────
if [ ! -f "$ASCON_DIR/.env" ]; then
  echo "[!!] .env file not found at: $ASCON_DIR/.env"
  echo ""
  echo "  Copy the example and check your OLLAMA_BASE_URL:"
  echo "    cp $ASCON_DIR/.env.example $ASCON_DIR/.env"
  echo "    nano $ASCON_DIR/.env"
  echo ""
  exit 1
fi

echo "  [OK]  .env file found"

# ── Create systemd service file ───────────────────────────────
SERVICE_FILE="/etc/systemd/system/ascon.service"

cat > "$SERVICE_FILE" << EOF
[Unit]
Description=Ascon AI Voice Assistant
# Wait for sound hardware and network before starting.
# 'sound.target' ensures ALSA/PulseAudio is ready for the mic and speaker.
# 'network-online.target' ensures WiFi/Ethernet is up (if needed for external services).
After=sound.target network-online.target
Wants=sound.target network-online.target

[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$ASCON_DIR

# Use the venv Python directly — never the system Python.
# This ensures all packages (piper-tts, faster-whisper, etc.) are available.
ExecStart=$VENV_PYTHON $ASCON_DIR/start_ascon.py

# Restart Ascon automatically if it crashes, after a 10-second delay.
Restart=on-failure
RestartSec=10

# Make Python output appear in journalctl immediately (no buffering)
Environment=PYTHONUNBUFFERED=1

# Suppress the HuggingFace symlink warning on Pi
Environment=HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Allow ALSA/PulseAudio access from this service
SupplementaryGroups=audio

[Install]
WantedBy=multi-user.target
EOF

echo "  [OK]  Service file written to $SERVICE_FILE"

# ── Enable and reload ─────────────────────────────────────────
systemctl daemon-reload
systemctl enable ascon.service

echo ""
echo "========================================================"
echo "  [OK]  Ascon service installed successfully!"
echo "========================================================"
echo ""
echo "  Ascon will now start automatically on every boot."
echo ""
echo "  Useful commands:"
echo "    Start now    : sudo systemctl start ascon.service"
echo "    Stop         : sudo systemctl stop ascon.service"
echo "    Restart      : sudo systemctl restart ascon.service"
echo "    Check status : sudo systemctl status ascon.service"
echo "    Live logs    : journalctl -u ascon.service -f"
echo ""
echo "  To test audio devices before running as a service:"
echo "    $VENV_PYTHON -c \"import sounddevice; print(sounddevice.query_devices())\""
echo ""
