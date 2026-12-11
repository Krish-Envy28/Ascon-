"""
Ascon — Hardware Microphone Abstraction
==========================================
Encapsulates all physical microphone access (via sounddevice).
Handles cross-platform device auto-detection and automatic sample-rate
resampling when hardware does not natively support 16 kHz.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

_LINUX_PREFERRED_INPUT_KEYWORDS = (
    "respeaker",
    "seeed",
    "usb",
    "pnp",
    "mic",
    "array",
)


def _device_exists(device_id: Optional[int], kind: str = "input") -> bool:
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


def resolve_input_device(preferred: Optional[int] = None) -> Optional[int]:
    """
    Resolve the best available input device index.

    1. If *preferred* is set and valid, return it.
    2. On Linux/Raspberry Pi, prefer external USB / ReSpeaker mics when
       no device is pinned, because ALSA defaults are often unconfigured.
    3. Otherwise use the OS default input device if available, falling
       back to the first device with input channels.
    """
    if preferred is not None:
        if _device_exists(preferred, "input"):
            return preferred
        logger.warning(
            "Configured microphone device %d is invalid -- auto-detecting.",
            preferred,
        )

    try:
        devices = sd.query_devices()
    except Exception:
        return None

    valid_inputs = [
        (i, dev) for i, dev in enumerate(devices)
        if dev.get("max_input_channels", 0) > 0
    ]
    if not valid_inputs:
        return None

    if sys.platform.startswith("linux"):
        for kw in _LINUX_PREFERRED_INPUT_KEYWORDS:
            for idx, dev in valid_inputs:
                name_lower = str(dev.get("name", "")).lower()
                if kw in name_lower:
                    logger.info("Auto-selected Linux mic [%d] %r", idx, dev.get("name"))
                    return idx

    try:
        sd.query_devices(kind="input")
        return None  # System default exists and is valid
    except Exception:
        idx, dev = valid_inputs[0]
        logger.info("No default mic; falling back to [%d] %r", idx, dev.get("name"))
        return idx


def _resample_int16_mono_or_multi(
    audio: np.ndarray,
    src_rate: int,
    dst_rate: int,
    dst_frames: int,
) -> np.ndarray:
    """Linearly resample an int16 audio array from *src_rate* to *dst_rate*."""
    if src_rate == dst_rate or len(audio) == 0:
        return audio

    was_1d = audio.ndim == 1
    arr = audio[:, np.newaxis] if was_1d else audio
    src_len = arr.shape[0]
    src_idx = np.linspace(0.0, src_len - 1, num=src_len, dtype=np.float64)
    dst_idx = np.linspace(0.0, src_len - 1, num=dst_frames, dtype=np.float64)

    out = np.empty((dst_frames, arr.shape[1]), dtype=np.int16)
    for ch in range(arr.shape[1]):
        interp = np.interp(dst_idx, src_idx, arr[:, ch].astype(np.float64))
        out[:, ch] = np.clip(np.rint(interp), -32768, 32767).astype(np.int16)

    return out[:, 0] if was_1d else out


class _ResamplingInputStream:
    """Wraps a native-rate ``sd.InputStream`` and outputs chunks at *target_rate*."""

    def __init__(
        self,
        stream: sd.InputStream,
        native_rate: int,
        target_rate: int,
        target_block_size: int,
        native_block_size: int,
    ) -> None:
        self._stream = stream
        self._native_rate = native_rate
        self._target_rate = target_rate
        self._target_block_size = target_block_size
        self._native_block_size = native_block_size

    def __enter__(self) -> "_ResamplingInputStream":
        self._stream.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stream.__exit__(exc_type, exc_val, exc_tb)

    def read(self, frames: int) -> tuple[np.ndarray, bool]:
        data, overflowed = self._stream.read(self._native_block_size)
        if data.ndim == 2 and data.shape[1] > 1:
            data = np.rint(data.astype(np.float64).mean(axis=1)).astype(np.int16).reshape(-1, 1)
        resampled = _resample_int16_mono_or_multi(
            data, self._native_rate, self._target_rate, frames
        )
        return resampled, overflowed


def record_audio_blocking(
    frames: int,
    sample_rate: int,
    channels: int,
    dtype: str,
    device: Optional[int] = None,
) -> np.ndarray:
    """
    Record exactly *frames* samples at *sample_rate* from the microphone.

    Automatically resolves valid devices and resamples if the hardware
    rejects *sample_rate* (common on RPi USB mics at 16 kHz).
    """
    dev = resolve_input_device(device)

    try:
        audio = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=channels,
            dtype=dtype,
            device=dev,
        )
        sd.wait()
        return audio
    except sd.PortAudioError as exc:
        logger.warning(
            "Direct capture failed on device=%s at %d Hz (%s) -- trying native rate/fallback.",
            dev, sample_rate, exc,
        )
        for candidate in (dev, None):
            try:
                info = sd.query_devices(candidate, kind="input") if candidate is None else sd.query_devices(candidate)
                native_rate = int(info.get("default_samplerate", sample_rate))
                max_ch = int(info.get("max_input_channels", channels))
                native_ch = channels if max_ch >= channels else max(1, max_ch)
                native_frames = max(1, int(round(frames * native_rate / sample_rate)))
                for try_ch in dict.fromkeys((native_ch, min(2, max_ch) if max_ch >= 2 else native_ch)):
                    try:
                        audio = sd.rec(
                            native_frames,
                            samplerate=native_rate,
                            channels=try_ch,
                            dtype=dtype,
                            device=candidate,
                        )
                        sd.wait()
                        if try_ch > 1 and channels == 1:
                            audio = np.rint(audio.astype(np.float64).mean(axis=1)).astype(np.int16).reshape(-1, 1)
                        return _resample_int16_mono_or_multi(audio, native_rate, sample_rate, frames)
                    except sd.PortAudioError:
                        continue
            except sd.PortAudioError:
                continue
        raise


def get_input_stream(
    sample_rate: int,
    channels: int,
    block_size: int,
    dtype: str,
    device: Optional[int] = None,
) -> sd.InputStream | _ResamplingInputStream:
    """
    Return a configured InputStream for continuous capture.

    Automatically resolves valid devices and falls back to native device
    sample rate with software resampling if *sample_rate* is unsupported.
    """
    dev = resolve_input_device(device)

    try:
        return sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype=dtype,
            blocksize=block_size,
            device=dev,
        )
    except sd.PortAudioError as exc:
        logger.warning(
            "InputStream at %d Hz failed on device=%s (%s) -- trying native rate/fallback.",
            sample_rate, dev, exc,
        )
        for candidate in (dev, None):
            try:
                info = sd.query_devices(candidate, kind="input") if candidate is None else sd.query_devices(candidate)
                native_rate = int(info.get("default_samplerate", sample_rate))
                max_ch = int(info.get("max_input_channels", channels))
                native_block = max(1, int(round(block_size * native_rate / sample_rate)))
                for try_ch in dict.fromkeys((channels, min(2, max_ch) if max_ch >= 2 else channels)):
                    try:
                        stream = sd.InputStream(
                            samplerate=native_rate,
                            channels=try_ch,
                            dtype=dtype,
                            blocksize=native_block,
                            device=candidate,
                        )
                        if native_rate == sample_rate and try_ch == channels:
                            return stream
                        logger.info(
                            "Opened mic stream at %d Hz (%d ch) -> adapting to %d Hz (%d ch).",
                            native_rate, try_ch, sample_rate, channels,
                        )
                        return _ResamplingInputStream(
                            stream=stream,
                            native_rate=native_rate,
                            target_rate=sample_rate,
                            target_block_size=block_size,
                            native_block_size=native_block,
                        )
                    except sd.PortAudioError:
                        continue
            except sd.PortAudioError:
                continue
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


def get_active_input_device(preferred: Optional[int] = None) -> Optional[dict]:
    """Return info about the resolved active input device."""
    try:
        dev_id = resolve_input_device(preferred)
        dev = sd.query_devices(kind="input") if dev_id is None else sd.query_devices(dev_id)
        if dev.get("max_input_channels", 0) <= 0:
            return None
        return {
            "index": dev_id,
            "name": dev["name"],
            "channels": dev["max_input_channels"],
            "sample_rate": int(dev["default_samplerate"]),
        }
    except Exception:
        return None


def get_default_input_device() -> Optional[dict]:
    """Return info about the system's default input device."""
    return get_active_input_device(None)
