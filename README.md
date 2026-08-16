# Ascon AI Voice Assistant

Ascon is a lightweight, offline-first voice assistant designed for the Sri Ramakrishna Institute of Technology (SRIT). It uses local AI models for wake word detection, speech-to-text (Whisper), text-to-speech (Piper), and reasoning (Ollama) for a 100% offline, private experience.

## 🚀 Quick Start Guide

Ascon is designed to be plug-and-play across Windows PCs and Raspberry Pi. The launcher scripts handle dependency checks, auto-installation, and cross-platform compatibility.

### On Windows (PC / Laptop)
Just double-click the file to launch:
- **`run.bat`** (or `start_ascon.py`)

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
- **`OLLAMA_BASE_URL`**: Your Ollama API URL (Default: `http://localhost:11434/v1`).
- **`WAKE_WORD`**: The wake word to listen for (Default: `hey_ascon`).
- **`WAKEWORD_MODEL_PATH`**: Path to the custom `.onnx` file (Default: `hey ascon/hey_ascon.onnx`).
- **`PIPER_VOICE_MODEL`**: The output voice model (Default: `en_US-danny-low`).
- **`WHISPER_MODEL_SIZE`**: Speech recognition model (Default: `base.en`).

### Wake Word Detection
Ascon runs **OpenWakeWord** entirely locally. When you say **"Hey Ascon"**, a short beep tone will play immediately from the speakers to let you know it's listening.

---

## 🍓 Raspberry Pi Permanent Deployment (Auto-Start)

When you move this project to your Raspberry Pi, you likely want it to act like a real smart speaker — meaning it should turn on and start listening automatically as soon as you plug it into power, without you needing to open a terminal or type any commands. 

Follow these 3 easy steps to set that up:

### Step 1: CRITICAL! Set up your Microphone & Speaker
When you move from a PC to a Raspberry Pi, the audio hardware completely changes. You **must** tell Ascon which microphone and speaker to use, otherwise it will hear silence and output nothing.

**1. Find your Audio Device IDs:**
Open a terminal in the Ascon folder and run this exact command:
```bash
python3 -c "import sounddevice; print(sounddevice.query_devices())"
```

**2. Read the Output:**
You will see a numbered list of audio devices. 
Look for your USB Microphone (it usually says `in`) and your Speaker/Headphones (it usually says `out`).
For example, it might look like this:
> `  0 bcm2835 Headphones: - (hw:0,0), ALSA (0 in, 2 out)`  **<-- This is your speaker (ID 0)**
> `  1 USB PnP Sound Device: Audio (hw:1,0), ALSA (1 in, 0 out)` **<-- This is your mic (ID 1)**

**3. Update the `.env` file:**
Open the `.env` file in the Ascon folder and change these two lines to match the ID numbers you just found:
```env
AUDIO_INPUT_DEVICE=1    # Example: Your USB Mic ID
AUDIO_OUTPUT_DEVICE=0   # Example: Your Speaker ID
```

### Step 2: Test Manually (Don't skip this)
Run the launcher script:
```bash
bash run.sh
```
* **What happens:** It runs a one-time check, installs missing audio libraries (like `libportaudio`), installs Python packages, and starts Ascon.
* **How you know it worked:** You should hear Ascon perform its self-check diagnostics via speech. When you say **"Hey Ascon"**, you should hear a clear **beep**, and it will respond to you!
* *If it doesn't work, press `Ctrl+C` to stop it, and double-check your audio IDs from Step 1.*

### Step 3: Install the Auto-Start Service
Once you confirm Ascon is working from Step 1, stop it (press `Ctrl+C`). Then, run this command:
```bash
sudo bash install_service.sh
```
* **What this does:** It tells the Raspberry Pi's core system (systemd) to register Ascon as a background background "Service". 
* **The Result:** The next time you reboot the Pi, Ascon will wait for the internet to connect, and then start silently in the background. If the app ever crashes, the Pi will automatically restart it after 10 seconds.

### Step 3: Useful Commands (How to control it)
Because Ascon is now running invisibly in the background, you can use these commands to interact with it:

* **👀 See what it's thinking/saying:**
  ```bash
  journalctl -u ascon.service -f
  ```
  *(This shows the live logs. Press `Ctrl+C` to exit the logs).*

* **🛑 Stop the assistant temporarily:**
  ```bash
  sudo systemctl stop ascon.service
  ```

* **▶️ Start the assistant again:**
  ```bash
  sudo systemctl start ascon.service
  ```

---

## 🛠️ Project Structure
- `start_ascon.py` - The smart cross-platform launcher (handles setup).
- `run.bat` / `run.sh` - Simple shortcuts for the launcher.
- `install_service.sh` - Installs the background service on Raspberry Pi.
- `main.py` - The core application entry point.
- `.env` - Your configuration file.
- `voice/` - Modules for wake word, STT (Whisper), and TTS (Piper).
- `core/` - The state machine and LLM reasoning logic.
- `hardware/` - Abstractions for microphone and speaker.
