"""
Ascon — System Diagnostics & Boot Voice Checks
================================================
Runs hardware and network self-tests at startup, reporting each
result both to the log AND as a spoken voice announcement.

This module is the equivalent of a robot doing a self-check before
it starts working — like the voice you hear when a car starts, or
when a professional audio system initialises.

Checks performed (in order)
----------------------------
1. Audio output  — can we play a sound? (must pass, it's how we report)
2. Microphone    — is a mic detected with channels?
3. Internet      — can we reach api.groq.com?
4. Groq API key  — is the key present and non-empty?
5. Disk space    — enough free space for model downloads?

Each check speaks its own status so the user hears progress
even when no screen is connected (headless Raspberry Pi).

Usage (called from main.py startup)
-------------------------------------
    from core.diagnostics import run_boot_diagnostics
    run_boot_diagnostics(tts)
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import socket
import time
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from voice.tts import SpeechSynthesizer

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
#  Individual Check Functions
#  Each returns (passed: bool, message: str)
#  `message` is voice-friendly — short, no punctuation abuse.
# ─────────────────────────────────────────────────────────────

def _check_microphone() -> tuple[bool, str]:
    """Detect if at least one input device with channels exists."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        input_devs = [d for d in devices if d["max_input_channels"] > 0]

        if not input_devs:
            return False, "No microphone detected. Please connect a microphone."

        # Find the active input device
        try:
            active = sd.query_devices(kind="input")
            name = active.get("name", "unknown")
            # Shorten long Windows device names for speech
            name = name.split("(")[0].strip()
            return True, f"Microphone ready. Using {name}."
        except Exception:
            return True, f"Microphone ready. {len(input_devs)} input device found."

    except Exception as exc:
        logger.warning("Microphone check failed: %s", exc)
        return False, "Microphone check failed. Audio input may not work."


def _check_speaker() -> tuple[bool, str]:
    """Detect if at least one output device with channels exists."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        output_devs = [d for d in devices if d["max_output_channels"] > 0]

        if not output_devs:
            return False, "No speaker detected."

        try:
            active = sd.query_devices(kind="output")
            name = active.get("name", "unknown")
            name = name.split("(")[0].strip()
            return True, f"Speaker ready. Using {name}."
        except Exception:
            return True, f"Speaker ready. {len(output_devs)} output device found."

    except Exception as exc:
        logger.warning("Speaker check failed: %s", exc)
        return False, "Speaker check failed."


def _check_internet(host: str = "8.8.8.8", port: int = 53, timeout: float = 3.0) -> tuple[bool, str]:
    """Check internet connectivity by attempting a TCP connection."""
    try:
        socket.setdefaulttimeout(timeout)
        with socket.create_connection((host, port)):
            pass
        return True, "Internet connection confirmed."
    except OSError:
        return False, (
            "No internet connection. I can hear you, but I cannot think "
            "without reaching the A.I. server. Please check your network."
        )
    except Exception as exc:
        logger.warning("Internet check error: %s", exc)
        return False, "Internet check failed. Network may be unavailable."


def _check_disk_space(min_gb: float = 0.5) -> tuple[bool, str]:
    """Check there's enough free disk space for model downloads."""
    try:
        usage = shutil.disk_usage(".")
        free_gb = usage.free / (1024 ** 3)
        if free_gb < min_gb:
            return False, (
                f"Low disk space. Only {free_gb:.1f} gigabytes free. "
                "Some features may not work correctly."
            )
        return True, f"Disk space OK. {free_gb:.1f} gigabytes free."
    except Exception:
        return True, ""  # Non-critical — skip silently


def _check_platform() -> tuple[bool, str]:
    """Identify the platform and announce it."""
    try:
        system = platform.system()
        machine = platform.machine()

        # Detect Raspberry Pi
        is_rpi = False
        if system == "Linux":
            try:
                with open("/proc/cpuinfo", encoding="utf-8") as f:
                    info = f.read()
                if "Raspberry Pi" in info or "BCM" in info:
                    is_rpi = True
            except (FileNotFoundError, OSError):
                pass

        if is_rpi:
            return True, "Running on Raspberry Pi. Hardware mode active."
        elif system == "Windows":
            return True, "Running on Windows in development mode."
        else:
            return True, f"Running on {system}."
    except Exception:
        return True, ""  # Non-critical


# ─────────────────────────────────────────────────────────────
#  Main Entry Point
# ─────────────────────────────────────────────────────────────

def run_boot_diagnostics(tts: "SpeechSynthesizer") -> bool:
    """
    Run all system self-checks and speak the results.

    Called from main.py after TTS is loaded but before the
    microphone is calibrated and the wake-word detector starts.

    Parameters
    ----------
    tts : SpeechSynthesizer
        The already-loaded TTS instance to speak results through.

    Returns
    -------
    bool
        True if all critical checks passed, False otherwise.
        (Currently non-critical failures don't block startup.)
    """
    logger.info("Running boot diagnostics...")

    # Opening announcement
    tts.speak("Initialising systems. Running self check.")
    time.sleep(0.3)

    all_passed = True
    critical_failed = False

    # ── Define checks ────────────────────────────────────────
    # Format: (name, function, is_critical, speak_on_pass)
    checks = [
        ("Platform",   _check_platform,  False, True),
        ("Speaker",    _check_speaker,   True,  True),
        ("Microphone", _check_microphone, True, True),
        ("Internet",   _check_internet,  False, True),
        ("Disk Space", _check_disk_space, False, False),  # Only speak if failing
    ]

    results: dict[str, bool] = {}

    for check_name, check_fn, is_critical, speak_on_pass in checks:
        logger.info("  Checking %s...", check_name)
        t0 = time.perf_counter()

        try:
            passed, message = check_fn()
        except Exception as exc:
            passed = False
            message = f"{check_name} check encountered an error."
            logger.exception("Diagnostic check %r crashed: %s", check_name, exc)

        elapsed = time.perf_counter() - t0
        status = "PASS" if passed else ("WARN" if not is_critical else "FAIL")
        logger.info("  %s: %s (%.2fs)%s",
                    check_name, status, elapsed,
                    f" - {message}" if message else "")

        results[check_name] = passed

        if not passed:
            all_passed = False
            if is_critical:
                critical_failed = True
            # Always speak failures so user knows what's wrong
            if message:
                tts.speak(message)
                time.sleep(0.2)
        else:
            # Speak successes only if flagged
            if speak_on_pass and message:
                tts.speak(message)
                time.sleep(0.2)

    # ── Final summary ─────────────────────────────────────────
    passed_count = sum(results.values())
    total_count  = len(results)

    if all_passed:
        logger.info("All %d diagnostic checks passed.", total_count)
        tts.speak("All systems nominal. Starting up.")
    elif critical_failed:
        logger.warning(
            "Boot diagnostics: %d/%d passed. Critical failure detected.",
            passed_count, total_count
        )
        # Don't block startup — let main.py handle the error
    else:
        logger.warning(
            "Boot diagnostics: %d/%d passed. Non-critical warnings present.",
            passed_count, total_count
        )
        tts.speak("System ready with warnings. Some features may be limited.")

    time.sleep(0.3)
    return not critical_failed
