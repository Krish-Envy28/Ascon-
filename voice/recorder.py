"""
Ascon — Voice Recorder
=========================
Production-ready microphone capture module.  Records clean audio
for downstream consumers (OpenWakeWord, Faster Whisper) without
performing any transcription or LLM work itself.

Features
--------
* Configurable mic, sample rate, channels, block size.
* Automatic **noise-floor calibration** at startup.
* Amplitude-based **silence detection** (VAD-friendly).
* Configurable recording **timeout** to cap long utterances.
* Buffer-overflow detection and logging.
* Graceful handling of mic disconnection.
* Returns audio as a NumPy ``int16`` array — the native format
  for both OpenWakeWord and Faster Whisper.

Architecture
------------
    ┌──────────────────────────────────────┐
    │              Recorder                │
    │  calibrate() · record() · stream()   │
    │  get_devices()                       │
    └──────────┬───────────────────────────┘
               │  numpy int16 array
       ┌───────┴───────┐
       ▼               ▼
  WakeWordDetector  Faster Whisper

Thread Safety:
    ``record()`` is blocking and should be called from a single
    thread.  ``stream()`` yields chunks and is safe for use in a
    dedicated reader thread.  Internal state is protected by a lock.

Usage:
    from voice.recorder import Recorder

    rec = Recorder()
    rec.calibrate()                   # measure ambient noise
    audio = rec.record()              # record until silence
    # audio is np.ndarray (int16, mono, 16 kHz)
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Generator, Optional

import numpy as np
import sounddevice as sd

from hardware import microphone

from config import cfg

logger = logging.getLogger(__name__)


class Recorder:
    """
    Microphone audio capture with silence detection.

    Parameters
    ----------
    sample_rate : int, optional
        Recording sample rate in Hz (default from config).
    channels : int, optional
        Number of audio channels (default from config).
    block_size : int, optional
        Samples per read from the mic buffer (default from config).
    device : int or None, optional
        SoundDevice input device index (``None`` = system default).
    silence_threshold : int or None, optional
        Amplitude below which audio is considered silence.
        If ``None``, uses ``cfg.SILENCE_THRESHOLD`` as the initial
        value — ``calibrate()`` will override it with a measured
        noise floor.
    silence_duration : float, optional
        Seconds of continuous silence to stop recording.
    max_record_seconds : float, optional
        Hard cap on recording length.
    """

    def __init__(
        self,
        sample_rate: Optional[int] = None,
        channels: Optional[int] = None,
        block_size: Optional[int] = None,
        device: Optional[int] = None,
        silence_threshold: Optional[int] = None,
        silence_duration: Optional[float] = None,
        max_record_seconds: Optional[float] = None,
    ) -> None:
        self._sample_rate = sample_rate or cfg.AUDIO_SAMPLE_RATE
        self._channels = channels or cfg.AUDIO_CHANNELS
        self._block_size = block_size or cfg.AUDIO_BLOCK_SIZE
        self._device = device if device is not None else cfg.AUDIO_INPUT_DEVICE
        self._silence_threshold = silence_threshold or cfg.SILENCE_THRESHOLD
        self._silence_duration = silence_duration or cfg.SILENCE_DURATION
        self._max_seconds = max_record_seconds or cfg.MAX_RECORD_SECONDS
        self._dtype = "int16"

        # Noise-floor (updated by calibrate())
        self._noise_floor: int = 0
        self._calibrated: bool = False

        # Internal state
        self._lock = threading.Lock()
        self._is_recording: bool = False

        logger.info(
            "Recorder created  rate=%d  channels=%d  block=%d  "
            "device=%s  silence_thresh=%d  silence_dur=%.1fs  max=%.0fs",
            self._sample_rate, self._channels, self._block_size,
            self._device, self._silence_threshold,
            self._silence_duration, self._max_seconds,
        )

    # ═════════════════════════════════════════════════════════
    #  CALIBRATION
    # ═════════════════════════════════════════════════════════

    def calibrate(self, duration: float = 2.0, multiplier: float = 1.6) -> int:
        """
        Measure the ambient noise floor and set the silence threshold.

        Records *duration* seconds of ambient audio, computes the
        mean amplitude, and sets the threshold to
        ``mean × multiplier``.

        Parameters
        ----------
        duration : float
            Seconds of ambient audio to sample.
        multiplier : float
            Safety margin above the measured noise floor.

        Returns
        -------
        int
            The computed silence threshold.
        """
        logger.info("Calibrating noise floor (%.1fs)...", duration)

        try:
            frames = int(self._sample_rate * duration)
            audio = microphone.record_audio_blocking(
                frames,
                sample_rate=self._sample_rate,
                channels=self._channels,
                dtype=self._dtype,
                device=self._device,
            )

            mean_amplitude = int(np.abs(audio).mean())
            self._noise_floor = mean_amplitude
            self._silence_threshold = max(
                int(mean_amplitude * multiplier),
                cfg.SILENCE_THRESHOLD,  # never go below config minimum
            )
            self._calibrated = True

            logger.info(
                "Calibration done  noise_floor=%d  threshold=%d",
                self._noise_floor, self._silence_threshold,
            )
            return self._silence_threshold

        except Exception as exc:
            logger.exception("Calibration failed: %s", exc)
            self._calibrated = False
            return self._silence_threshold

    # ═════════════════════════════════════════════════════════
    #  BLOCKING  RECORD
    # ═════════════════════════════════════════════════════════

    def record(self) -> Optional[np.ndarray]:
        """
        Record from the microphone until silence is detected or
        the timeout is reached.

        Returns
        -------
        np.ndarray or None
            Mono ``int16`` audio array, or ``None`` if recording
            failed (e.g. mic disconnected).

        The recording starts immediately and stops when:
        1. Continuous silence ≥ ``silence_duration`` is detected, or
        2. Total duration ≥ ``max_record_seconds``.
        """
        with self._lock:
            if self._is_recording:
                logger.warning("Already recording -- ignoring duplicate call.")
                return None
            self._is_recording = True

        chunks: list[np.ndarray] = []
        silence_samples = 0
        samples_for_silence = int(
            self._silence_duration * self._sample_rate / self._block_size
        )
        max_blocks = int(
            self._max_seconds * self._sample_rate / self._block_size
        )
        blocks_read = 0
        overflow_count = 0

        logger.info("Recording started...")

        try:
            with microphone.get_input_stream(
                sample_rate=self._sample_rate,
                channels=self._channels,
                dtype=self._dtype,
                block_size=self._block_size,
                device=self._device,
            ) as stream:
                while blocks_read < max_blocks:
                    try:
                        data, overflowed = stream.read(self._block_size)
                    except Exception:
                        logger.error("Microphone disconnected during recording.")
                        break

                    if overflowed:
                        overflow_count += 1
                        if overflow_count <= 3:
                            logger.warning("Audio buffer overflow #%d.", overflow_count)

                    chunks.append(data.copy())
                    blocks_read += 1

                    # Console Volume Indicator
                    rms = float(np.sqrt(np.mean(data.astype(np.float32)**2)))
                    level = int(rms / 100)
                    print(f"\r[LISTENING] Recording... {'●' * min(level, 20):<20}", end="", flush=True)

                    # Silence detection
                    amplitude = int(np.abs(data).mean())
                    if amplitude < self._silence_threshold:
                        silence_samples += 1
                    else:
                        silence_samples = 0

                    if silence_samples >= samples_for_silence and blocks_read > samples_for_silence:
                        logger.debug(
                            "Silence detected after %d blocks (%.1fs).",
                            blocks_read,
                            blocks_read * self._block_size / self._sample_rate,
                        )
                        break

            if not chunks:
                logger.warning("No audio captured.")
                return None

            audio = np.concatenate(chunks, axis=0).flatten()

            # Trim trailing silence
            audio = self._trim_trailing_silence(audio)

            duration = len(audio) / self._sample_rate
            peak = int(np.abs(audio).max())

            logger.info(
                "Recording complete  duration=%.1fs  samples=%d  "
                "peak=%d  overflows=%d",
                duration, len(audio), peak, overflow_count,
            )

            # Warn if audio is clipping
            if peak >= 32000:
                logger.warning(
                    "Audio peak %d is near int16 max (32767) -- "
                    "possible clipping. Lower mic gain.", peak,
                )

            return audio

        except Exception as exc:
            logger.exception("Recording failed: %s", exc)
            return None

        finally:
            with self._lock:
                self._is_recording = False

    # ═════════════════════════════════════════════════════════
    #  STREAMING  CHUNKS  (generator)
    # ═════════════════════════════════════════════════════════

    def stream(self) -> Generator[np.ndarray, None, None]:
        """
        Yield audio chunks from the microphone as a generator.

        Each chunk is a flat ``int16`` numpy array of length
        ``block_size``.  The generator stops on silence detection
        or timeout, same rules as ``record()``.

        Useful for real-time pipelines where downstream consumers
        process audio incrementally.

        Yields
        ------
        np.ndarray
            Flat int16 audio chunk.
        """
        silence_samples = 0
        samples_for_silence = int(
            self._silence_duration * self._sample_rate / self._block_size
        )
        max_blocks = int(
            self._max_seconds * self._sample_rate / self._block_size
        )
        blocks_read = 0

        try:
            with microphone.get_input_stream(
                sample_rate=self._sample_rate,
                channels=self._channels,
                dtype=self._dtype,
                block_size=self._block_size,
                device=self._device,
            ) as stream_in:
                while blocks_read < max_blocks:
                    try:
                        data, overflowed = stream_in.read(self._block_size)
                    except Exception:
                        logger.error("Microphone disconnected during stream.")
                        return

                    if overflowed:
                        logger.warning("Buffer overflow in stream.")

                    chunk = data.flatten().copy()
                    blocks_read += 1

                    amplitude = int(np.abs(chunk).mean())
                    if amplitude < self._silence_threshold:
                        silence_samples += 1
                    else:
                        silence_samples = 0

                    yield chunk

                    if silence_samples >= samples_for_silence and blocks_read > samples_for_silence:
                        return

        except Exception as exc:
            logger.exception("Stream failed: %s", exc)

    # ═════════════════════════════════════════════════════════
    #  UTILITIES
    # ═════════════════════════════════════════════════════════

    def _trim_trailing_silence(self, audio: np.ndarray) -> np.ndarray:
        """Remove trailing silence below threshold from the end."""
        if len(audio) == 0:
            return audio

        window = self._block_size
        end = len(audio)

        while end > window:
            segment = audio[end - window : end]
            if int(np.abs(segment).mean()) < self._silence_threshold:
                end -= window
            else:
                break

        return audio[:end]

    @staticmethod
    def get_devices() -> list[dict]:
        """
        List available audio input devices.

        Returns
        -------
        list[dict]
            Each dict contains ``index``, ``name``,
            ``max_input_channels``, and ``default_samplerate``.
        """
        devices = []
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                devices.append({
                    "index": i,
                    "name": dev["name"],
                    "max_input_channels": dev["max_input_channels"],
                    "default_samplerate": dev["default_samplerate"],
                })
        return devices

    @staticmethod
    def get_default_device() -> Optional[dict]:
        """Return info about the system's default input device."""
        try:
            dev = sd.query_devices(kind="input")
            return {
                "name": dev["name"],
                "max_input_channels": dev["max_input_channels"],
                "default_samplerate": dev["default_samplerate"],
            }
        except sd.PortAudioError:
            return None

    # ── Properties ───────────────────────────────────────────

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._is_recording

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def noise_floor(self) -> int:
        return self._noise_floor

    @property
    def silence_threshold(self) -> int:
        return self._silence_threshold

    # ── Dunder ───────────────────────────────────────────────

    def __repr__(self) -> str:
        status = "recording" if self.is_recording else "idle"
        cal = "calibrated" if self._calibrated else "uncalibrated"
        return (
            f"<Recorder {status} rate={self._sample_rate} "
            f"thresh={self._silence_threshold} {cal}>"
        )
