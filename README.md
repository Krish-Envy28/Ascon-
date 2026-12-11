# Ascon AI Voice Assistant

Ascon is a lightweight voice assistant designed for the Sri Ramakrishna Institute of Technology (SRIT). It runs wake-word detection (OpenWakeWord), speech-to-text (Faster Whisper), and text-to-speech (Piper) locally, and uses the **Groq API** for fast LLM reasoning.

## 🚀 Quick Start Guide

Ascon is designed to be plug-and-play across Windows PCs and Raspberry Pi. The launcher scripts handle dependency checks, auto-installation, and cross-platform compatibility.

### On Windows (PC / Laptop)
1. Open `.env` and set your `GROQ_API_KEY` and `LLM_MODEL`.
2. Double-click **`run.bat`** (or run `python start_ascon.py`).

*If dependencies are missing, the launcher will prompt you to install them automatically.*

### On Raspberry Pi (Linux)
Open a terminal in the Ascon folder and run:
```bash
bash run.sh
```
*The launcher will automatically detect the Pi, ask for `sudo` to install required system audio libraries, and then install the Python dependencies.*

---

## ⚙️ Configuration (`.env`)

All settings are controlled via the `.env` file. You can open it in any text editor.

### Key Settings
- **`GROQ_API_KEY`**: Your Groq API key.
- **`LLM_MODEL`**: Your Groq model ID (Default: `openai/gpt-oss-20b`).
- **`WAKE_WORD`**: The wake word(s) to listen for (Default: `hey_ascon,ass_con`).
- **`WAKEWORD_MODEL_PATH`**: Path to the custom `.onnx` file(s) (Default: `hey ascon/hey_ascon.onnx,hey ascon/ass_con.onnx`).
- **`PIPER_VOICE_MODEL`**: The output voice model (Default: `en_US-danny-low`).
- **`WHISPER_MODEL_SIZE`**: Speech recognition model (Default: `base.en`).

### Wake Word & Voice Commands
Ascon runs **OpenWakeWord** entirely locally. When you say **"Hey Ascon"**, a short beep tone plays immediately from the speakers to let you know it's listening.

After saying **"Hey Ascon"** and hearing the beep, you can also speak built-in control commands:
- **Shut down Raspberry Pi**: *"shutdown system"*, *"shutdown raspberry pi"*, *"power off"*
- **Reboot Raspberry Pi**: *"reboot system"*, *"reboot raspberry pi"*, *"restart pi"*
- **Stop Ascon only**: *"stop assistant"*, *"exit assistant"*
- **Reset chat history**: *"clear memory"*, *"new conversation"*

*(Note: OS shutdown/reboot commands are disabled on Windows by default for safety unless `VOICE_POWER_ALLOW_WINDOWS=true` is set in `.env`.)*

---

## 🍓 Raspberry Pi Permanent Deployment (Auto-Start)

When you move this project to your Raspberry Pi, you likely want it to act like a real smart speaker — meaning it turns on, auto-detects your USB mic/speaker, and starts listening automatically on boot.

### Step 1: Audio Setup (Auto-Detection + Optional Override)
When `AUDIO_INPUT_DEVICE` and `AUDIO_OUTPUT_DEVICE` are left commented out in `.env`, Ascon automatically detects USB/ReSpeaker microphones and USB/3.5mm speakers on Raspberry Pi (and adapts sample rates automatically if a device doesn't support 16 kHz natively).

If you ever want to pin specific device IDs manually:
```bash
python3 -c "import sounddevice; print(sounddevice.query_devices())"
```
Then uncomment and set `AUDIO_INPUT_DEVICE` / `AUDIO_OUTPUT_DEVICE` in `.env`.

### Step 2: Test Manually (Don't skip this)
Run the launcher script:
```bash
bash run.sh
```
* **What happens:** Creates `./venv/`, installs missing system audio libraries (`libportaudio2`, `espeak-ng`, etc.) and Python packages (`groq`, `faster-whisper`, `piper-tts`, `openwakeword`), and starts Ascon.
* **How you know it worked:** You hear Ascon run its spoken boot diagnostics. When you say **"Hey Ascon"**, you hear a beep, and it responds to your question!

### Step 3: Install the Auto-Start Service
Once you confirm Ascon works, stop it (`Ctrl+C`) and run:
```bash
sudo bash install_service.sh
```
* **What this does:**
  1. Registers `ascon.service` in `systemd` running `start_ascon.py --service` (headless, no interactive prompts).
  2. Configures `/etc/sudoers.d/ascon-power` so voice-triggered shutdown and reboot work without asking for a password.

### Useful Service Commands
* **Live logs:** `journalctl -u ascon.service -f`
* **Stop service:** `sudo systemctl stop ascon.service`
* **Start service:** `sudo systemctl start ascon.service`

---

## 🛠️ Project Structure
- `start_ascon.py` - Cross-platform launcher (setup, checks, `--service` headless mode).
- `run.bat` / `run.sh` - Shortcuts for the launcher.
- `install_service.sh` - Installs `ascon.service` and passwordless power rules on Raspberry Pi.
- `main.py` - Core application orchestrator.
- `.env` - Your configuration file.
- `SRIT_Knowledge_Base.md` - Ground-truth reference data about SRIT.
- `voice/` - Modules for wake word, audio recording, STT (Faster Whisper), and TTS (Piper).
- `core/` - State machine, Groq LLM brain, voice command router, personality, memory, and diagnostics.
- `hardware/` - Abstractions for microphone, speaker (with auto-detection & resampling), and display.
- `data/` - TTS voice models (`data/models/`) and persistent `memory.json`.
- `hey ascon/` - Custom OpenWakeWord models for wake word detection.
