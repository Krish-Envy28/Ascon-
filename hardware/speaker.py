"""
Ascon — Hardware Speaker Abstraction
=======================================
Encapsulates all physical speaker playback (via sounddevice).
Handles cross-platform device auto-detection, mono-to-stereo upmixing,
and automatic sample-rate adaptation for Windows and Raspberry Pi.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

_LINUX_PREFERRED_OUTPUT_KEYWORDS = (
    "usb",
    "pnp",
    "speaker",
    "headphones",
    "bcm2835",
    "analog",
)


def _device_exists(device_id: Optional[int], kind: str = "output") -> bool:
    """Return True if *device_id* exists and has channels for *kind*."""
    if device_id is None:
        return True  # None = system default
    if device_id < 0:
        return False
    try:
        devices = sd.query_devices()
        if device_id >= len(devices):
            return False
        ch_key = f"max_{kind}_channels"
        return devices[device_id].get(ch_key, 0) > 0
    except Exception:
        return False


def resolve_output_device(preferred: Optional[int] = None) -> Optional[int]:
    """
    Resolve the best available output device index.

    1. If *preferred* is set and valid, return it.
    2. On Linux/Raspberry Pi, prefer USB speakers or 3.5mm headphones over
       HDMI monitor outputs when no device is explicitly pinned.
    3. Otherwise use the OS default output device if available, falling
       back to the first device with output channels.
    """
    if preferred is not None:
        if _device_exists(preferred, "output"):
            return preferred
        logger.warning(
            "Configured speaker device %d is invalid -- auto-detecting.",
            preferred,
        )

    try:
        devices = sd.query_devices()
    except Exception:
        return None

    valid_outputs = [
        (i, dev) for i, dev in enumerate(devices)
        if dev.get("max_output_channels", 0) > 0
    ]
    if not valid_outputs:
        return None

    if sys.platform.startswith("linux"):
        for kw in _LINUX_PREFERRED_OUTPUT_KEYWORDS:
            for idx, dev in valid_outputs:
                name_lower = str(dev.get("name", "")).lower()
                if kw in name_lower and "hdmi" not in name_lower:
                    logger.info("Auto-selected Linux speaker [%d] %r", idx, dev.get("name"))
                    return idx

    try:
        sd.query_devices(kind="output")
        return None  # System default exists and is valid
    except Exception:
        idx, dev = valid_outputs[0]
        logger.info("No default speaker; falling back to [%d] %r", idx, dev.get("name"))
        return idx


def _adapt_channels(audio: np.ndarray, device: Optional[int]) -> np.ndarray:
    """Adapt audio channel count (mono vs stereo) to match the output device."""
    max_ch = 2
    try:
        info = sd.query_devices(kind="output") if device is None else sd.query_devices(device)
        max_ch = int(info.get("max_output_channels", 2))
    except Exception:
        pass

    if max_ch == 1:
        if audio.ndim == 2:
            return np.rint(audio.astype(np.float64).mean(axis=1)).astype(np.int16)
        return audio

    if audio.ndim == 1:
        return np.column_stack((audio, audio))
    return audio


def _resample_int16(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linearly resample int16 audio from *src_rate* to *dst_rate*."""
    if src_rate == dst_rate or len(audio) == 0:
        return audio

    was_1d = audio.ndim == 1
    arr = audio[:, np.newaxis] if was_1d else audio
    src_len = arr.shape[0]
    dst_len = max(1, int(round(src_len * dst_rate / src_rate)))

    src_idx = np.linspace(0.0, src_len - 1, num=src_len, dtype=np.float64)
    dst_idx = np.linspace(0.0, src_len - 1, num=dst_len, dtype=np.float64)

    out = np.empty((dst_len, arr.shape[1]), dtype=np.int16)
    for ch in range(arr.shape[1]):
        interp = np.interp(dst_idx, src_idx, arr[:, ch].astype(np.float64))
        out[:, ch] = np.clip(np.rint(interp), -32768, 32767).astype(np.int16)

    return out[:, 0] if was_1d else out


def _play_with_rate_fallback(
    audio: np.ndarray,
    sample_rate: int,
    device: Optional[int],
    *,
    show_progress: bool = False,
) -> None:
    """Play *audio* on *device*, adapting channels/sample rate or falling back on error."""
    def _run(buf: np.ndarray, rate: int, dev: Optional[int]) -> None:
        sd.play(buf, samplerate=rate, device=dev)
        if show_progress:
            duration = len(buf) / rate
            steps = int(duration * 10)
            print("\r[SPEAKING] ", end="", flush=True)
            for _ in range(steps):
                print("●", end="", flush=True)
                time.sleep(0.1)
            sd.wait()
            print()
        else:
            sd.wait()

    try:
        prepared = _adapt_channels(audio, device)
        _run(prepared, sample_rate, device)
        return
    except sd.PortAudioError as exc:
        logger.warning(
            "Playback failed on device=%s at %d Hz (%s) -- trying native rate/fallback.",
            device, sample_rate, exc,
        )

    candidates = [device, None] if device is not None else [None]
    last_exc: Optional[Exception] = None

    for cand in candidates:
        try:
            info = sd.query_devices(kind="output") if cand is None else sd.query_devices(cand)
            native_rate = int(info.get("default_samplerate", sample_rate))
            adapted = _adapt_channels(audio, cand)
            adapted = _resample_int16(adapted, sample_rate, native_rate)
            _run(adapted, native_rate, cand)
            return
        except sd.PortAudioError as exc:
            last_exc = exc
            continue

    if last_exc is not None:
        raise last_exc


def play_audio_blocking(
    audio: np.ndarray,
    sample_rate: int,
    device: Optional[int] = None,
) -> None:
    """Play the audio array and block until finished."""
    dev = resolve_output_device(device)
    try:
        _play_with_rate_fallback(audio, sample_rate, dev, show_progress=True)
    except Exception as exc:
        logger.exception("Playback error: %s", exc)
        raise


def play_beep(device: Optional[int] = None) -> None:
    """Play a short, pleasant beep tone to indicate wake word detection."""
    sample_rate = 16000
    duration = 0.25  # 250ms
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = 1.0 * np.sin(2 * np.pi * 1000 * t)

    envelope = np.ones_like(t)
    envelope[:100] = np.linspace(0, 1, 100)
    envelope[-100:] = np.linspace(1, 0, 100)

    audio = (tone * envelope * 32767).astype(np.int16)
    dev = resolve_output_device(device)

    try:
        _play_with_rate_fallback(audio, sample_rate, dev, show_progress=False)
    except Exception as exc:
        logger.warning("Beep playback failed: %s", exc)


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


def get_active_output_device(preferred: Optional[int] = None) -> Optional[dict]:
    """Return info about the resolved active output device."""
    try:
        dev_id = resolve_output_device(preferred)
        dev = sd.query_devices(kind="output") if dev_id is None else sd.query_devices(dev_id)
        if dev.get("max_output_channels", 0) <= 0:
            return None
        return {
            "index": dev_id,
            "name": dev["name"],
            "channels": dev["max_output_channels"],
            "sample_rate": int(dev["default_samplerate"]),
        }
    except Exception:
        return None


def get_default_output_device() -> Optional[dict]:
    """Return info about the system's default output device."""
    return get_active_output_device(None)
