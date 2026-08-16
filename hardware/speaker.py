"""
Ascon — Hardware Speaker Abstraction
=======================================
Encapsulates all physical speaker playback (via sounddevice).
Isolates playback logic for cross-platform portability.

Portability
-----------
If the configured output device ID does not exist on this machine,
every function here automatically retries with ``device=None``
(system default) so the project works on any PC or Raspberry Pi
without manual configuration.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


def _device_exists(device_id: Optional[int], kind: str = "output") -> bool:
    """Return True if *device_id* exists and has channels for *kind*."""
    if device_id is None:
        return True  # None = system default, always valid
    try:
        devices = sd.query_devices()
        if device_id >= len(devices):
            return False
        ch_key = f"max_{kind}_channels"
        return devices[device_id].get(ch_key, 0) > 0
    except Exception:
        return False


def play_audio_blocking(
    audio: np.ndarray,
    sample_rate: int,
    device: Optional[int] = None,
) -> None:
    """
    Play the audio array and block until finished.

    If `device` is set but doesn't exist on this machine, falls back
    to the system default speaker automatically.
    """
    # Auto-fallback: if the configured device doesn't exist, use default
    if device is not None and not _device_exists(device, "output"):
        logger.warning(
            "Speaker device %d not found on this machine -- "
            "falling back to system default.", device
        )
        device = None

    # Convert mono → stereo to prevent PortAudio channel errors on Windows
    if audio.ndim == 1:
        audio = np.column_stack((audio, audio))

    def _play(dev: Optional[int]) -> None:
        """Internal helper to play with a specific device."""
        sd.play(audio, samplerate=sample_rate, device=dev)

        # Console visualiser while speaking
        duration = len(audio) / sample_rate
        steps = int(duration * 10)
        print("\r[SPEAKING] ", end="", flush=True)
        for _ in range(steps):
            print("●", end="", flush=True)
            time.sleep(0.1)

        sd.wait()
        print()  # Newline when done

    try:
        _play(device)

    except sd.PortAudioError as exc:
        if device is not None:
            # Device exists but PortAudio rejected it — retry with default
            logger.warning(
                "PortAudio error on speaker device %d (%s) -- "
                "retrying with system default.", device, exc
            )
            try:
                _play(None)
            except sd.PortAudioError as exc2:
                logger.error("Audio playback failed on system default too: %s", exc2)
                raise
        else:
            logger.error("Audio playback device error: %s", exc)
            raise

    except Exception as exc:
        logger.exception("Playback error: %s", exc)
        raise


def play_beep(device: Optional[int] = None) -> None:
    """Play a short, pleasant beep tone to indicate wake word detection."""
    sample_rate = 16000
    duration = 0.25  # 250ms
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    # 1000Hz sine wave, max volume (1.0)
    tone = 1.0 * np.sin(2 * np.pi * 1000 * t)
    
    # Simple envelope to prevent speaker clicking
    envelope = np.ones_like(t)
    envelope[:100] = np.linspace(0, 1, 100)
    envelope[-100:] = np.linspace(1, 0, 100)
    
    # Convert to int16 (standard for sounddevice playback here)
    audio = (tone * envelope * 32767).astype(np.int16)
    
    try:
        sd.play(audio, samplerate=sample_rate, device=device)
        sd.wait()
    except Exception:
        pass


def stop_audio() -> None:
    """Immediately halt any ongoing audio playback."""
    sd.stop()


def get_output_devices() -> list[dict]:
    """Return a list of available output devices with their IDs."""
    result = []
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            result.append({
                "index": i,
                "name": dev["name"],
                "channels": dev["max_output_channels"],
                "sample_rate": int(dev["default_samplerate"]),
            })
    return result


def get_default_output_device() -> Optional[dict]:
    """Return info about the system's default output device."""
    try:
        dev = sd.query_devices(kind="output")
        return {
            "name": dev["name"],
            "channels": dev["max_output_channels"],
            "sample_rate": int(dev["default_samplerate"]),
        }
    except sd.PortAudioError:
        return None
