#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  Ascon Auto-Start Service Installer for Raspberry Pi
# ─────────────────────────────────────────────────────────────
#  Sets up a systemd service so Ascon starts automatically
#  whenever the Raspberry Pi boots, AND grants passwordless
#  sudo permissions for voice-triggered shutdown & reboot.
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
USER_NAME="${SUDO_USER:-$(logname 2>/dev/null || echo pi)}"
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
  echo "  Copy the example and add your GROQ_API_KEY and LLM_MODEL:"
  echo "    cp $ASCON_DIR/.env.example $ASCON_DIR/.env"
  echo "    nano $ASCON_DIR/.env"
  echo ""
  exit 1
fi

echo "  [OK]  .env file found"

# ── Configure passwordless sudo for voice shutdown & reboot ──
SUDOERS_FILE="/etc/sudoers.d/ascon-power"
POWER_CMDS=""

add_power_cmd() {
  local cmd="$1"
  local bin="${cmd%% *}"
  if [ -x "$bin" ]; then
    if [ -z "$POWER_CMDS" ]; then
      POWER_CMDS="$cmd"
    elif [[ ", $POWER_CMDS," != *", $cmd,"* ]]; then
      POWER_CMDS="$POWER_CMDS, $cmd"
    fi
  fi
}

for p in /sbin/shutdown /usr/sbin/shutdown; do
  add_power_cmd "$p -h now"
done
for p in /sbin/reboot /usr/sbin/reboot; do
  add_power_cmd "$p"
done
for p in /bin/systemctl /usr/bin/systemctl; do
  add_power_cmd "$p poweroff"
  add_power_cmd "$p reboot"
done

if [ -n "$POWER_CMDS" ]; then
  echo "$USER_NAME ALL=(root) NOPASSWD: $POWER_CMDS" > "$SUDOERS_FILE"
  chmod 0440 "$SUDOERS_FILE"
  if command -v visudo >/dev/null 2>&1; then
    if visudo -cf "$SUDOERS_FILE" >/dev/null 2>&1; then
      echo "  [OK]  Passwordless shutdown/reboot enabled ($SUDOERS_FILE)"
    else
      echo "  [!!]  visudo validation failed — removing $SUDOERS_FILE"
      rm -f "$SUDOERS_FILE"
    fi
  else
    echo "  [OK]  Sudoers rule written to $SUDOERS_FILE"
  fi
else
  echo "  [WARN] Could not locate shutdown/reboot binaries for sudoers rule."
fi

# ── Create systemd service file ───────────────────────────────
SERVICE_FILE="/etc/systemd/system/ascon.service"

cat > "$SERVICE_FILE" << EOF
[Unit]
Description=Ascon AI Voice Assistant
# Wait for sound hardware and network before starting.
After=sound.target network-online.target
Wants=sound.target network-online.target

[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$ASCON_DIR

# Run headless (--service) using the venv Python so no interactive prompts run.
ExecStart=$VENV_PYTHON $ASCON_DIR/start_ascon.py --service

# Restart Ascon automatically if it crashes (does not restart on clean exit code 0).
Restart=on-failure
RestartSec=10

# Stream Python logs to journalctl immediately
Environment=PYTHONUNBUFFERED=1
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
