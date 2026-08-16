"""
Ascon — Hardware Microphone Abstraction
==========================================
Encapsulates all physical microphone access (via sounddevice).
This ensures the core application never imports hardware-specific
libraries, making the eventual transition to Raspberry Pi seamless.

Portability
-----------
If the configured device ID does not exist on this machine, every
function here automatically retries with ``device=None`` (system
default) so the project works on any PC or Raspberry Pi without
manual configuration.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


def _device_exists(device_id: Optional[int], kind: str = "input") -> bool:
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


def record_audio_blocking(
    frames: int,
    sample_rate: int,
    channels: int,
    dtype: str,
    device: Optional[int] = None,
) -> np.ndarray:
    """
    Record exactly `frames` samples from the microphone and block
    until complete.

    If `device` is set but doesn't exist on this machine, falls back
    to the system default microphone automatically.
    """
    # Auto-fallback: if the configured device doesn't exist, use default
    if device is not None and not _device_exists(device, "input"):
        logger.warning(
            "Microphone device %d not found on this machine -- "
            "falling back to system default.", device
        )
        device = None

    try:
        audio = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=channels,
            dtype=dtype,
            device=device,
        )
        sd.wait()
        return audio
    except sd.PortAudioError as exc:
        if device is not None:
            # Device exists but PortAudio rejected it — retry with default
            logger.warning(
                "PortAudio error on device %d (%s) -- retrying with system default.",
                device, exc,
            )
            audio = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=channels,
                dtype=dtype,
                device=None,
            )
            sd.wait()
            return audio
        raise


def get_input_stream(
    sample_rate: int,
    channels: int,
    block_size: int,
    dtype: str,
    device: Optional[int] = None,
) -> sd.InputStream:
    """
    Return a configured SoundDevice InputStream for continuous capture.

    If `device` is set but doesn't exist on this machine, falls back
    to the system default microphone automatically.
    """
    if device is not None and not _device_exists(device, "input"):
        logger.warning(
            "Microphone device %d not found on this machine -- "
            "falling back to system default.", device
        )
        device = None

    try:
        return sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype=dtype,
            blocksize=block_size,
            device=device,
        )
    except sd.PortAudioError as exc:
        if device is not None:
            logger.warning(
                "PortAudio error on device %d (%s) -- retrying with system default.",
                device, exc,
            )
            return sd.InputStream(
                samplerate=sample_rate,
                channels=channels,
                dtype=dtype,
                blocksize=block_size,
                device=None,
            )
        raise


def get_devices() -> sd.DeviceList:
    """Return a list of all audio devices."""
    return sd.query_devices()


def get_input_devices() -> list[dict]:
    """Return a list of available input devices with their IDs."""
    result = []
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            result.append({
                "index": i,
                "name": dev["name"],
                "channels": dev["max_input_channels"],
                "sample_rate": int(dev["default_samplerate"]),
            })
    return result


def get_default_input_device() -> Optional[dict]:
    """Return info about the system's default input device."""
    try:
        dev = sd.query_devices(kind="input")
        return {
            "name": dev["name"],
            "channels": dev["max_input_channels"],
            "sample_rate": int(dev["default_samplerate"]),
        }
    except sd.PortAudioError:
        return None
