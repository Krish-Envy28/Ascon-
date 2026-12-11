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
1. Platform      — Raspberry Pi or Windows dev mode
2. Speaker       — is an output device detected?
3. Microphone    — is a mic detected with channels?
4. Groq Key      — is GROQ_API_KEY configured?
5. Internet      — can we reach api.groq.com:443?
6. Disk space    — enough free space for model downloads?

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

from config import cfg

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
        from hardware import microphone
        info = microphone.get_active_input_device(cfg.AUDIO_INPUT_DEVICE)
        if not info:
            return False, "No microphone detected. Please connect a microphone."

        name = str(info.get("name", "unknown")).split("(")[0].strip()
        return True, f"Microphone ready. Using {name}."

    except Exception as exc:
        logger.warning("Microphone check failed: %s", exc)
        return False, "Microphone check failed. Audio input may not work."


def _check_speaker() -> tuple[bool, str]:
    """Detect if at least one output device with channels exists."""
    try:
        from hardware import speaker
        info = speaker.get_active_output_device(cfg.AUDIO_OUTPUT_DEVICE)
        if not info:
            return False, "No speaker detected."

        name = str(info.get("name", "unknown")).split("(")[0].strip()
        return True, f"Speaker ready. Using {name}."

    except Exception as exc:
        logger.warning("Speaker check failed: %s", exc)
        return False, "Speaker check failed."


def _check_internet(host: str = "api.groq.com", port: int = 443, timeout: float = 3.0) -> tuple[bool, str]:
    """Check internet & Groq API reachability by attempting a TCP connection."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
        return True, "Internet connection confirmed. Groq server reachable."
    except OSError:
        return False, (
            "No internet connection. I can hear you, but I cannot reach "
            "the Groq server. Please check your network."
        )
    except Exception as exc:
        logger.warning("Internet check error: %s", exc)
        return False, "Internet check failed. Network may be unavailable."


def _check_groq_key() -> tuple[bool, str]:
    """Verify that GROQ_API_KEY is configured and non-placeholder."""
    from config import cfg

    key = (cfg.GROQ_API_KEY or "").strip()
    if not key or key in ("your_groq_api_key_here", "gsk_your_key_here"):
        return False, (
            "Groq API key is missing. Please add your key to the dot env file."
        )
    return True, "Groq API key configured."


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
        ("Platform",   _check_platform,   False, True),
        ("Speaker",    _check_speaker,    True,  True),
        ("Microphone", _check_microphone, True,  True),
        ("Groq Key",   _check_groq_key,   False, False),
        ("Internet",   _check_internet,   False, True),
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
