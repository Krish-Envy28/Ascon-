"""
Ascon — One-Click Launcher
==============================
Double-click this file (or run via run.bat / run.sh) to start Ascon.

What this launcher does
-----------------------
1. Detects the platform (Windows / Raspberry Pi / Linux).
2. Creates a virtual environment at ./venv/ if one doesn't exist.
3. Re-launches itself INSIDE the venv so all pip installs go there,
   never to the global/system Python.
4. Checks and installs Python dependencies into the venv.
5. Validates the .env config (GROQ_API_KEY, LLM_MODEL, audio devices).
6. Launches main.py (pass --service for headless systemd execution).

Works on both Windows and Raspberry Pi — zero manual setup required.
"""

from __future__ import annotations

import os
import sys
import subprocess
import platform
import shutil
import time

# ── Always run from the script's own directory ──────────────
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── Console styling ─────────────────────────────────────────
CYAN  = "\033[96m"
GREEN = "\033[92m"
YELLOW= "\033[93m"
RED   = "\033[91m"
BOLD  = "\033[1m"
DIM   = "\033[2m"
RESET = "\033[0m"

IS_WINDOWS = sys.platform == "win32"
IS_LINUX   = sys.platform.startswith("linux")
IS_RPI     = False

LOGO = rf"""
{CYAN}{BOLD}
     █████╗ ███████╗ ██████╗ ██████╗ ███╗   ██╗
    ██╔══██╗██╔════╝██╔════╝██╔═══██╗████╗  ██║
    ███████║███████╗██║     ██║   ██║██╔██╗ ██║
    ██╔══██║╚════██║██║     ██║   ██║██║╚██╗██║
    ██║  ██║███████║╚██████╗╚██████╔╝██║ ╚████║
    ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚═════╝ ╚═╝  ╚═══╝
{RESET}
{BOLD}         AI Voice Assistant for SRIT{RESET}
"""


# ═════════════════════════════════════════════════════════════
#  VIRTUAL  ENVIRONMENT  MANAGEMENT
# ═════════════════════════════════════════════════════════════

VENV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv")

def _venv_python() -> str:
    """Return the path to the Python executable inside the venv."""
    if IS_WINDOWS:
        return os.path.join(VENV_DIR, "Scripts", "python.exe")
    return os.path.join(VENV_DIR, "bin", "python")

def _venv_pip() -> str:
    """Return the path to pip inside the venv."""
    if IS_WINDOWS:
        return os.path.join(VENV_DIR, "Scripts", "pip.exe")
    return os.path.join(VENV_DIR, "bin", "pip")

def _is_running_in_venv() -> bool:
    """Return True if the current interpreter is inside our project venv."""
    return sys.executable.startswith(VENV_DIR)

def ensure_venv() -> bool:
    """
    Create the venv if it doesn't exist, then re-launch inside it.

    Returns True if already inside the venv (caller should proceed).
    Returns False (and re-launches) if the venv needed to be set up.
    """
    if _is_running_in_venv():
        return True  # We are already inside the project venv — proceed

    venv_python = _venv_python()

    if not os.path.isfile(venv_python):
        # Venv doesn't exist — create it
        print(f"\n{CYAN}  >>> Creating virtual environment at ./venv/ ...{RESET}")
        result = subprocess.run(
            [sys.executable, "-m", "venv", VENV_DIR],
        )
        if result.returncode != 0:
            print(f"{RED}  [!!]  Failed to create virtual environment.{RESET}")
            print(f"        Make sure 'python -m venv' works on your system.")
            if IS_LINUX:
                print(f"        Try: sudo apt install python3-venv")
            return False

        print(f"{GREEN}  [OK]  Virtual environment created at ./venv/{RESET}")

        # Upgrade pip inside the new venv silently
        subprocess.run(
            [venv_python, "-m", "pip", "install", "--upgrade", "pip"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # Re-launch this script using the venv Python
    print(f"{CYAN}  >>> Switching to virtual environment...{RESET}\n")
    os.execv(venv_python, [venv_python] + sys.argv)
    # os.execv replaces the current process — nothing after this runs


# ═════════════════════════════════════════════════════════════
#  PLATFORM  DETECTION
# ═════════════════════════════════════════════════════════════

def detect_platform():
    """Detect if running on Raspberry Pi."""
    global IS_RPI
    if IS_LINUX:
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                cpuinfo = f.read()
            if "Raspberry Pi" in cpuinfo or "BCM" in cpuinfo:
                IS_RPI = True
        except (FileNotFoundError, OSError):
            pass

    os_name = platform.system()
    arch = platform.machine()
    if IS_RPI:
        print(f"{GREEN}  [OK]{RESET}  Platform: Raspberry Pi ({arch})")
    else:
        print(f"{GREEN}  [OK]{RESET}  Platform: {os_name} {arch}")


# ═════════════════════════════════════════════════════════════
#  PYTHON  VERSION  CHECK
# ═════════════════════════════════════════════════════════════

def check_python_version() -> bool:
    """Ensure Python 3.10+ is being used."""
    major, minor = sys.version_info[:2]
    if major < 3 or (major == 3 and minor < 10):
        print(f"{RED}  [!!]{RESET}  Python 3.10+ required. You have {major}.{minor}")
        return False
    print(f"{GREEN}  [OK]{RESET}  Python {major}.{minor}  [{sys.executable}]")
    return True


# ═════════════════════════════════════════════════════════════
#  SYSTEM  PACKAGES  (Linux / RPi only)
# ═════════════════════════════════════════════════════════════

def check_system_deps(headless: bool = False) -> bool:
    """Check and install system-level dependencies on Linux/RPi."""
    if not IS_LINUX:
        return True

    required_system_pkgs = {
        "libportaudio2":     "sounddevice (PortAudio bindings)",
        "portaudio19-dev":   "sounddevice (PortAudio dev headers)",
        "libsndfile1":       "soundfile (audio format support)",
        "espeak-ng":         "piper-tts (phonemizer backend)",
        "libopenblas-dev":   "numpy (BLAS library for ARM)",
        "python3-dev":       "compiling C extensions",
        "python3-venv":      "Python virtual environments",
    }

    missing = []
    for pkg, reason in required_system_pkgs.items():
        result = subprocess.run(
            ["dpkg", "-s", pkg],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            missing.append((pkg, reason))

    if not missing:
        print(f"{GREEN}  [OK]{RESET}  System packages (all installed)")
        return True

    print(f"\n{YELLOW}  [!!]{RESET}  Missing system packages:\n")
    for pkg, reason in missing:
        print(f"        {pkg}  ->  needed by {reason}")

    if headless:
        print(f"\n{YELLOW}  [--]{RESET}  Headless mode: skipping interactive apt prompt.")
        return True

    print(f"\n  These require {BOLD}sudo{RESET} to install.")
    choice = input(f"  Install now? (y/n): ").strip().lower()

    if choice != "y":
        print(f"\n{YELLOW}  [--]{RESET}  Skipped. Some features may fail.")
        return True  # non-fatal

    pkg_names = [pkg for pkg, _ in missing]
    print(f"\n{CYAN}  >>> Running: sudo apt install -y {' '.join(pkg_names)}{RESET}\n")
    print("-" * 60)
    result = subprocess.run(["sudo", "apt", "install", "-y"] + pkg_names)
    print("-" * 60)

    if result.returncode == 0:
        print(f"\n{GREEN}  [OK]{RESET}  System packages installed!\n")
    else:
        print(f"\n{RED}  [!!]{RESET}  Some packages failed. Check errors above.\n")

    return True


# ═════════════════════════════════════════════════════════════
#  GROQ  CONFIGURATION  CHECK
# ═════════════════════════════════════════════════════════════

def check_groq_config() -> bool:
    """Verify GROQ_API_KEY and LLM_MODEL are configured in .env."""
    key = ""
    model = ""
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith("GROQ_API_KEY="):
                    key = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                elif stripped.startswith("LLM_MODEL="):
                    model = stripped.split("=", 1)[1].strip().strip('"').strip("'")

    placeholders = {"", "your_groq_api_key_here", "gsk_your_key_here"}
    if key in placeholders:
        print(f"{YELLOW}  [WARN]{RESET} GROQ_API_KEY is not set in .env (AI replies will fail until added)")
    else:
        masked = f"{key[:6]}...{key[-4:]}" if len(key) > 10 else "***"
        print(f"{GREEN}  [OK]{RESET}  GROQ_API_KEY configured ({masked})")

    if model:
        print(f"{GREEN}  [OK]{RESET}  LLM_MODEL={model}")
    else:
        print(f"{YELLOW}  [--]{RESET}  LLM_MODEL not set in .env (using default from config.py)")
    return True


# ═════════════════════════════════════════════════════════════
#  PYTHON  PACKAGE  CHECKS  (venv)
# ═════════════════════════════════════════════════════════════

def check_dependency(name: str) -> bool:
    """Check if a Python package is importable."""
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def check_dependencies() -> list[str]:
    """Verify all required Python packages are installed in the venv."""
    packages = {
        "groq":            "groq",
        "faster_whisper":  "faster-whisper",
        "piper":           "piper-tts",
        "sounddevice":     "sounddevice",
        "soundfile":       "soundfile",
        "openwakeword":    "openwakeword",
        "numpy":           "numpy",
        "dotenv":          "python-dotenv",
    }

    missing = []
    for import_name, pip_name in packages.items():
        if check_dependency(import_name):
            print(f"{GREEN}  [OK]{RESET}  {pip_name}")
        else:
            print(f"{RED}  [!!]{RESET}  {pip_name} -- NOT INSTALLED")
            missing.append(pip_name)

    return missing


def install_packages(missing: list[str]) -> list[str]:
    """Install missing packages into the venv with visible output."""
    total  = len(missing)
    failed = []

    pip = _venv_pip() if _is_running_in_venv() else sys.executable

    for i, pkg in enumerate(missing, 1):
        print(f"\n{'=' * 60}")
        print(f"  [{i}/{total}]  Installing {BOLD}{pkg}{RESET} into venv...")
        print(f"{'=' * 60}\n")

        if _is_running_in_venv():
            cmd = [sys.executable, "-m", "pip", "install", pkg]
        else:
            cmd = [_venv_python(), "-m", "pip", "install", pkg]

        result = subprocess.run(cmd)

        if result.returncode == 0:
            print(f"\n{GREEN}  [OK]{RESET}  {pkg} installed  ({i}/{total})")
        else:
            print(f"\n{RED}  [!!]{RESET}  {pkg} FAILED  ({i}/{total})")
            failed.append(pkg)

    print(f"\n{'=' * 60}")
    installed_count = total - len(failed)
    print(f"  {GREEN}{installed_count}/{total}{RESET} packages installed successfully")

    if failed:
        print(f"  {RED}{len(failed)}/{total}{RESET} packages failed:")
        for pkg in failed:
            print(f"    - {pkg}")
        print(f"\n  Try manually:  venv/Scripts/pip install {' '.join(failed)}")

    print(f"{'=' * 60}\n")
    return failed


# ═════════════════════════════════════════════════════════════
#  ENV  FILE  CHECK
# ═════════════════════════════════════════════════════════════


def check_model_file() -> bool:
    """Check if the Piper TTS model file exists in data/models/."""
    models_dir = os.path.join("data", "models")
    model_files = []
    if os.path.isdir(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith(".onnx")]
    if model_files:
        print(f"{GREEN}  [OK]{RESET}  TTS model: data/models/{model_files[0]}")
        return True
    print(f"{YELLOW}  [--]{RESET}  No .onnx TTS model in data/models/ (will auto-download on first run)")
    return True  # Not fatal — tts.py downloads automatically


# ═════════════════════════════════════════════════════════════
#  AUDIO  DEVICE  VALIDATION
# ═════════════════════════════════════════════════════════════

def check_audio_devices() -> bool:
    """
    Validate that the audio device IDs in .env actually exist on this machine.

    If they don't exist, automatically comment them out so sounddevice falls
    back to the system default — which always works.
    """
    try:
        import sounddevice as sd
    except ImportError:
        print(f"{YELLOW}  [--]{RESET}  sounddevice not yet installed -- skipping audio check")
        return True

    try:
        devices = sd.query_devices()
        num_devices = len(devices)
    except Exception as exc:
        print(f"{YELLOW}  [--]{RESET}  Could not query audio devices: {exc}")
        return True

    if not os.path.exists(".env"):
        return True

    with open(".env", "r", encoding="utf-8") as f:
        lines = f.readlines()

    changed = False
    new_lines = []

    for line in lines:
        stripped = line.strip()

        # Check AUDIO_INPUT_DEVICE
        if stripped.startswith("AUDIO_INPUT_DEVICE=") and not stripped.startswith("#"):
            try:
                dev_id = int(stripped.split("=", 1)[1].strip())
                if dev_id < 0 or dev_id >= num_devices:
                    print(f"{YELLOW}  [FIX]{RESET}  AUDIO_INPUT_DEVICE={dev_id} does not exist "
                          f"(only {num_devices} devices found) -- commenting out, using auto-detect")
                    new_lines.append(f"# {line.rstrip()}  <- auto-disabled: device not found\n")
                    changed = True
                    continue
                else:
                    # Verify it's actually an input device
                    dev_info = devices[dev_id]
                    if dev_info['max_input_channels'] == 0:
                        print(f"{YELLOW}  [FIX]{RESET}  AUDIO_INPUT_DEVICE={dev_id} ({dev_info['name']!r}) "
                              f"has no input channels -- commenting out")
                        new_lines.append(f"# {line.rstrip()}  <- auto-disabled: not an input device\n")
                        changed = True
                        continue
                    print(f"{GREEN}  [OK]{RESET}  Audio input:  [{dev_id}] {dev_info['name']!r}")
            except (ValueError, IndexError):
                pass

        # Check AUDIO_OUTPUT_DEVICE
        elif stripped.startswith("AUDIO_OUTPUT_DEVICE=") and not stripped.startswith("#"):
            try:
                dev_id = int(stripped.split("=", 1)[1].strip())
                if dev_id < 0 or dev_id >= num_devices:
                    print(f"{YELLOW}  [FIX]{RESET}  AUDIO_OUTPUT_DEVICE={dev_id} does not exist "
                          f"(only {num_devices} devices found) -- commenting out, using auto-detect")
                    new_lines.append(f"# {line.rstrip()}  <- auto-disabled: device not found\n")
                    changed = True
                    continue
                else:
                    dev_info = devices[dev_id]
                    if dev_info['max_output_channels'] == 0:
                        print(f"{YELLOW}  [FIX]{RESET}  AUDIO_OUTPUT_DEVICE={dev_id} ({dev_info['name']!r}) "
                              f"has no output channels -- commenting out")
                        new_lines.append(f"# {line.rstrip()}  <- auto-disabled: not an output device\n")
                        changed = True
                        continue
                    print(f"{GREEN}  [OK]{RESET}  Audio output: [{dev_id}] {dev_info['name']!r}")
            except (ValueError, IndexError):
                pass

        new_lines.append(line)

    if changed:
        with open(".env", "w", encoding="utf-8") as f:
            f.writelines(new_lines)
        print(f"{YELLOW}  [INFO]{RESET} .env updated -- invalid device IDs disabled.")
        print(f"         Ascon will use system default audio devices.")
        print(f"         Run this to list all devices and pick correct IDs:")
        print(f"           python -c \"import sounddevice; print(sounddevice.query_devices())\"")
    else:
        # Check if devices are commented out (using auto-detection)
        has_input_set  = any(l.strip().startswith("AUDIO_INPUT_DEVICE=")  for l in lines)
        has_output_set = any(l.strip().startswith("AUDIO_OUTPUT_DEVICE=") for l in lines)
        try:
            from hardware.microphone import get_active_input_device
            from hardware.speaker import get_active_output_device
            if not has_input_set:
                mic_info = get_active_input_device(None)
                label = f"[{mic_info['index']}] {mic_info['name']!r}" if mic_info and mic_info.get("index") is not None else (
                    f"{mic_info['name']!r} (system default)" if mic_info else "none detected"
                )
                print(f"{GREEN}  [OK]{RESET}  Audio input (auto):  {label}")
            if not has_output_set:
                spk_info = get_active_output_device(None)
                label = f"[{spk_info['index']}] {spk_info['name']!r}" if spk_info and spk_info.get("index") is not None else (
                    f"{spk_info['name']!r} (system default)" if spk_info else "none detected"
                )
                print(f"{GREEN}  [OK]{RESET}  Audio output (auto): {label}")
        except Exception:
            if not has_input_set:
                print(f"{GREEN}  [OK]{RESET}  Audio input:  system default")
            if not has_output_set:
                print(f"{GREEN}  [OK]{RESET}  Audio output: system default")

    return True


# ═════════════════════════════════════════════════════════════
#  INTERNET  CONNECTIVITY  CHECK
# ═════════════════════════════════════════════════════════════

def check_internet() -> None:
    """Check if Groq API / internet is reachable. If not, set ASCON_OFFLINE=1."""
    import socket
    try:
        with socket.create_connection(("api.groq.com", 443), timeout=3):
            pass
        print(f"{GREEN}  [OK]{RESET}  Internet & Groq API reachable")
    except Exception:
        print(f"{YELLOW}  [WARN]{RESET} Cannot reach api.groq.com. Groq LLM replies require internet.")
        os.environ["ASCON_OFFLINE"] = "1"


# ═════════════════════════════════════════════════════════════
#  LAUNCHER
# ═════════════════════════════════════════════════════════════

def launch_ascon() -> None:
    """Launch main.py in the same process."""
    print(f"\n{CYAN}{BOLD}  >>> Launching Ascon...{RESET}\n")
    print("=" * 50)
    print()

    try:
        from main import main
        main()
    except KeyboardInterrupt:
        print(f"\n{YELLOW}[EXIT]{RESET} Ascon stopped by user.")
    except SystemExit:
        pass
    except Exception as exc:
        print(f"\n{RED}[ERROR]{RESET} Ascon crashed: {exc}")
        import traceback
        traceback.print_exc()


# ═════════════════════════════════════════════════════════════
#  MAIN  ENTRY  POINT
# ═════════════════════════════════════════════════════════════

def _pause_exit(headless: bool) -> None:
    """Wait for Enter only in interactive terminal sessions."""
    if not headless:
        input("\nPress Enter to exit...")


def main() -> None:
    headless = ("--service" in sys.argv) or ("--headless" in sys.argv) or (not sys.stdin.isatty())

    # Enable ANSI colors on Windows
    if IS_WINDOWS:
        os.system("")

    print(LOGO)
    print("=" * 50)
    print(f"{BOLD}  Pre-flight Checks{RESET}")
    print("=" * 50)
    print()

    # ── 1. Ensure virtual environment ────────────────────────
    print(f"{BOLD}  Virtual Environment{RESET}")
    print("-" * 50)
    if not ensure_venv():
        _pause_exit(headless)
        return
    # If ensure_venv() returned True we are inside the venv
    venv_label = os.path.relpath(VENV_DIR)
    print(f"{GREEN}  [OK]{RESET}  Running inside venv: {venv_label}/")
    print()

    # ── 2. Platform detection ─────────────────────────────────
    print(f"{BOLD}  Platform{RESET}")
    print("-" * 50)
    detect_platform()
    print()

    # ── 3. Python version ─────────────────────────────────────
    if not check_python_version():
        _pause_exit(headless)
        return
    print()

    # ── 4. System dependencies (Linux/RPi only) ───────────────
    if IS_LINUX:
        print(f"{BOLD}  System Packages{RESET}")
        print("-" * 50)
        check_system_deps(headless=headless)
        print()

    # ── 5. Python packages (venv) ─────────────────────────────
    print(f"{BOLD}  Python Packages (venv){RESET}")
    print("-" * 50)
    missing = check_dependencies()

    if missing:
        print(f"\n{YELLOW}  [WARN]{RESET} Missing {len(missing)} package(s): {', '.join(missing)}")
        print(f"\n  Packages will be installed into {BOLD}./venv/{RESET} (not global).\n")
        if headless:
            choice = "y"
            print(f"  Headless mode: installing missing packages automatically...")
        else:
            choice = input(f"  Install now? (y/n): ").strip().lower()

        if choice == "y":
            failed = install_packages(missing)
            if failed:
                print(f"{RED}  [!!]{RESET}  Some packages failed. Fix errors above.")
                _pause_exit(headless)
                return
        else:
            print(f"\n{RED}[EXIT]{RESET} Cannot start without dependencies.")
            _pause_exit(headless)
            return

    print()

    # ── 6. Configuration ──────────────────────────────────────
    print(f"{BOLD}  Configuration{RESET}")
    print("-" * 50)
    check_groq_config()
    check_model_file()
    print()

    # ── 7. Audio device validation ────────────────────────────
    print(f"{BOLD}  Audio Devices{RESET}")
    print("-" * 50)
    check_audio_devices()
    print()

    # ── 8. Internet Check ─────────────────────────────────────
    print(f"{BOLD}  Network{RESET}")
    print("-" * 50)
    check_internet()
    print()

    # ── All checks passed ─────────────────────────────────────
    print(f"{GREEN}{BOLD}  ✓ All checks passed!{RESET}")
    launch_ascon()

    # Keep window open on interactive terminal after exit
    if not headless:
        print()
        input("Press Enter to exit...")


if __name__ == "__main__":
    main()
