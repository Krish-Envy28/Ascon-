"""
Ascon — Speech-to-Text (Faster Whisper)
==========================================
Converts raw audio into text using CTranslate2-optimised Whisper
models.  This module owns **all** Faster Whisper internals — the
rest of the project only sees a clean ``transcribe(audio)`` call.

Features
--------
* One-time model loading (lazy — loaded on first use or explicit
  ``load_model()``).
* Configurable model size, device, compute type, language.
* Accepts ``np.ndarray`` (int16 or float32) from the Recorder.
* Returns plain text — no segments, timestamps, or metadata
  unless explicitly requested.
* Silent/empty audio handled gracefully (returns ``""``).
* Errors never crash the caller — always returns a string.
* Designed for easy swap to another STT engine by replacing
  this module alone.

Architecture
------------
    Recorder ──► np.ndarray (int16, 16 kHz mono)
                       │
                 ┌─────▼──────┐
                 │ SpeechRec  │  ← this module
                 │ transcribe │
                 └─────┬──────┘
                       │
                  plain text (str)
                       │
                  Brain / LLM

Usage:
    from voice.whisper import SpeechRecognizer

    stt = SpeechRecognizer()
    text = stt.transcribe(audio_array)
    print(text)   # "hello how are you"
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import cfg

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════
#  TRANSCRIPTION  RESULT
# ═════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class TranscriptionResult:
    """
    Structured output from a transcription.

    Most callers only need ``.text``.  The extra fields are
    available for logging, debugging, or future streaming UI.
    """

    text: str
    """Final recognised text (stripped and lowercased)."""

    language: str = ""
    """Detected or forced language code (e.g. ``"en"``)."""

    language_probability: float = 0.0
    """Confidence that the detected language is correct (0–1)."""

    duration: float = 0.0
    """Audio duration in seconds."""

    processing_time: float = 0.0
    """Wall-clock time spent in transcription (seconds)."""

    def __bool__(self) -> bool:
        """``True`` when meaningful text was recognised."""
        return len(self.text) > 0

    def __str__(self) -> str:
        return self.text


# ═════════════════════════════════════════════════════════════
#  SPEECH  RECOGNIZER
# ═════════════════════════════════════════════════════════════

class SpeechRecognizer:
    """
    Faster Whisper wrapper for the Ascon voice assistant.

    The model is loaded **lazily** on the first ``transcribe()``
    call, or eagerly via ``load_model()``.  Once loaded, the same
    model instance is reused for every request.

    Parameters
    ----------
    model_size : str, optional
        Whisper model name (default from config).
        Choices: ``"tiny.en"``, ``"base.en"``, ``"small.en"``,
        ``"medium.en"``, ``"large-v3"``, etc.
    device : str, optional
        ``"cpu"`` or ``"cuda"`` (default from config).
    compute_type : str, optional
        CTranslate2 quantisation: ``"int8"``, ``"float16"``,
        ``"float32"`` (default from config).
    language : str, optional
        Force a language (e.g. ``"en"``).  ``None`` = auto-detect.
    """

    def __init__(
        self,
        model_size: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        language: Optional[str] = None,
    ) -> None:
        self._model_size = model_size or cfg.WHISPER_MODEL_SIZE
        self._device = device or cfg.WHISPER_DEVICE
        self._compute_type = compute_type or cfg.WHISPER_COMPUTE_TYPE
        self._language = language or cfg.WHISPER_LANGUAGE
        self._beam_size = cfg.WHISPER_BEAM_SIZE

        # Lazy-loaded model
        self._model = None
        self._is_loaded = False

        logger.info(
            "SpeechRecognizer created  model=%s  device=%s  "
            "compute=%s  lang=%s",
            self._model_size, self._device,
            self._compute_type, self._language,
        )

    # ── Model Lifecycle ──────────────────────────────────────

    def load_model(self) -> None:
        """
        Eagerly load the Faster Whisper model into memory.

        Call this at application startup to avoid a cold-start
        delay on the first transcription.  Safe to call multiple
        times — subsequent calls are no-ops.

        On first run the model is downloaded from HuggingFace
        (~150-500 MB depending on model size).  A visible message
        is printed so the user knows it's not frozen.
        """
        if self._is_loaded:
            logger.debug("Model already loaded -- skipping.")
            return

        logger.info(
            "Loading Faster Whisper model '%s' on %s (%s)...",
            self._model_size, self._device, self._compute_type,
        )

        try:
            from faster_whisper import WhisperModel
            import threading

            # Show a visible loading message — this is the step that
            # looks "frozen" on first run because the model (~500MB)
            # downloads silently through httpx.
            model_sizes = {
                "tiny.en": "~75 MB", "tiny": "~75 MB",
                "base.en": "~150 MB", "base": "~150 MB",
                "small.en": "~500 MB", "small": "~500 MB",
                "medium.en": "~1.5 GB", "medium": "~1.5 GB",
                "large-v3": "~3 GB", "large": "~3 GB",
            }
            size_label = model_sizes.get(self._model_size, "")

            print(f"\n  [LOADING] Whisper speech recognition model: {self._model_size}")
            if size_label:
                print(f"           Model size: {size_label}")
            print(f"           First run downloads the model (cached after that).")
            print(f"           This may take 1-5 minutes on slow connections.")
            print(f"           Loading", end="", flush=True)

            # Spinner thread — shows dots so the user knows it's alive
            _loading_done = threading.Event()

            def _spinner():
                while not _loading_done.is_set():
                    print(".", end="", flush=True)
                    _loading_done.wait(timeout=2.0)
                print(" done!")  # Final message after loading completes

            spinner = threading.Thread(target=_spinner, daemon=True)
            spinner.start()

            t0 = time.perf_counter()
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
            elapsed = time.perf_counter() - t0
            self._is_loaded = True

            # Stop the spinner
            _loading_done.set()
            spinner.join(timeout=3.0)

            logger.info("Model loaded in %.2fs.", elapsed)
            print(f"  [OK]    Speech recognition ready ({elapsed:.1f}s)\n")

        except ImportError:
            logger.error(
                "faster-whisper is not installed. "
                "Run: pip install faster-whisper"
            )
            raise

        except Exception as exc:
            logger.exception("Failed to load Whisper model: %s", exc)
            raise

    def unload_model(self) -> None:
        """Release the model from memory."""
        self._model = None
        self._is_loaded = False
        logger.info("Whisper model unloaded.")

    # ── Core Transcription ───────────────────────────────────

    def transcribe(self, audio: np.ndarray) -> str:
        """
        Transcribe a numpy audio array to text.

        Parameters
        ----------
        audio : np.ndarray
            Mono audio, either ``int16`` or ``float32``.
            Expected sample rate: 16 000 Hz.

        Returns
        -------
        str
            Recognised text (stripped, lowercased).
            Returns ``""`` for silent or empty audio.
        """
        result = self.transcribe_full(audio)
        return result.text

    def transcribe_full(self, audio: np.ndarray) -> TranscriptionResult:
        """
        Transcribe audio and return a detailed
        ``TranscriptionResult``.

        Parameters
        ----------
        audio : np.ndarray
            Mono audio (int16 or float32, 16 kHz).

        Returns
        -------
        TranscriptionResult
            Contains ``.text``, ``.language``,
            ``.language_probability``, ``.duration``,
            and ``.processing_time``.
        """
        # Guard: empty / None audio
        if audio is None or len(audio) == 0:
            logger.debug("Empty audio -- nothing to transcribe.")
            return TranscriptionResult(text="")

        # Guard: too quiet (likely silence)
        if self._is_silent(audio):
            logger.debug("Audio is silent -- skipping transcription.")
            return TranscriptionResult(text="")

        # Ensure model is loaded
        if not self._is_loaded:
            self.load_model()

        # Convert int16 → float32 (Faster Whisper expects float32)
        audio_f32 = self._to_float32(audio)
        audio_duration = len(audio_f32) / cfg.AUDIO_SAMPLE_RATE

        try:
            t0 = time.perf_counter()

            segments, info = self._model.transcribe(
                audio_f32,
                beam_size=self._beam_size,
                language=self._language or None,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=500,
                    speech_pad_ms=200,
                ),
            )

            # Consume the generator and join segments
            text_parts: list[str] = []
            for segment in segments:
                text_parts.append(segment.text)

            raw_text = " ".join(text_parts)
            clean_text = self._clean_text(raw_text)

            elapsed = time.perf_counter() - t0

            logger.info(
                "Transcription done  text=%r  lang=%s(%.0f%%)  "
                "audio=%.1fs  proc=%.2fs",
                clean_text[:80],
                info.language, info.language_probability * 100,
                audio_duration, elapsed,
            )

            return TranscriptionResult(
                text=clean_text,
                language=info.language,
                language_probability=info.language_probability,
                duration=audio_duration,
                processing_time=elapsed,
            )

        except Exception as exc:
            logger.exception("Transcription failed: %s", exc)
            return TranscriptionResult(text="")

    # ── Audio Helpers ────────────────────────────────────────

    @staticmethod
    def _to_float32(audio: np.ndarray) -> np.ndarray:
        """
        Normalise audio to float32 in the range [-1.0, 1.0].

        Faster Whisper expects float32 input.  If the array is
        already float32, it is returned as-is.
        """
        if audio.dtype == np.float32:
            return audio

        # int16 → float32
        return audio.astype(np.float32) / 32768.0

    @staticmethod
    def _is_silent(
        audio: np.ndarray,
        threshold: int = 80,
    ) -> bool:
        """
        Quick amplitude check to detect silence.

        Works on both int16 and float32 input.
        """
        if audio.dtype == np.float32:
            return float(np.abs(audio).mean()) < (threshold / 32768.0)
        return int(np.abs(audio).mean()) < threshold

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Clean up raw Whisper output.

        - Strip whitespace
        - Collapse multiple spaces
        - Remove common Whisper hallucination artefacts
        """
        if not text:
            return ""

        text = text.strip()

        # Whisper sometimes hallucinates these on silence
        hallucinations = [
            "thank you",
            "thanks for watching",
            "subscribe",
            "you",
            "...",
            "the end",
            "[BLANK_AUDIO]",
        ]

        text_lower = text.lower().strip(" .")
        if text_lower in hallucinations:
            logger.debug("Filtered Whisper hallucination: %r", text)
            return ""

        # Collapse spaces
        text = " ".join(text.split())

        return text

    # ── Properties ───────────────────────────────────────────

    @property
    def model_size(self) -> str:
        return self._model_size

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def language(self) -> str:
        return self._language

    @language.setter
    def language(self, value: str) -> None:
        self._language = value
        logger.info("STT language changed to '%s'.", value)

    # ── Dunder ───────────────────────────────────────────────

    def __repr__(self) -> str:
        status = "loaded" if self._is_loaded else "unloaded"
        return (
            f"<SpeechRecognizer model={self._model_size!r} "
            f"device={self._device!r} {status}>"
        )
