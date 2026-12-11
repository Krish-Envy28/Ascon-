"""
Ascon — Text-to-Speech (Piper)
=================================
Converts plain text into spoken audio using the Piper neural TTS
engine.  This module owns **all** Piper internals — the rest of
the project simply calls ``speak(text)``.

Features
--------
* One-time model loading (lazy or eager via ``load_model()``).
* Configurable voice model, speaking rate, noise parameters.
* Sentence-level chunking for responsive long-text playback.
* Interruptible playback via ``stop()`` — future modules (wake-
  word, button) can cut speech mid-sentence.
* Non-blocking ``speak_async()`` for concurrent pipelines.
* Graceful error handling — never crashes the caller.
* Designed for engine swap: replace this module to switch to
  another TTS (Coqui, edge-tts, espeak, etc.).

Architecture
------------
    Brain ──► plain text (str)
                   │
             ┌─────▼───────┐
             │ SpeechSynth │  ← this module
             │   speak()   │
             └─────┬───────┘
                   │
             Audio playback
             (SoundDevice)

Usage:
    from voice.tts import SpeechSynthesizer

    tts = SpeechSynthesizer()
    tts.speak("Hello, welcome to SRIT!")
    tts.stop()                               # interrupt
"""

from __future__ import annotations

import io
import os
import logging
import re
import threading
import time
import wave
from typing import Optional

import numpy as np

from hardware import speaker

from config import cfg

logger = logging.getLogger(__name__)


class SpeechSynthesizer:
    """
    Piper TTS wrapper for the Ascon voice assistant.

    The voice model is loaded **lazily** on the first ``speak()``
    call, or eagerly via ``load_model()``.  Once loaded, the same
    model is reused for every utterance.

    Parameters
    ----------
    voice_model : str, optional
        Piper voice name (default from config).
    speaker_id : int, optional
        Speaker index for multi-speaker models.
    length_scale : float, optional
        Speaking rate multiplier (< 1.0 = faster, > 1.0 = slower).
    """

    def __init__(
        self,
        voice_model: Optional[str] = None,
        speaker_id: Optional[int] = None,
        length_scale: Optional[float] = None,
    ) -> None:
        self._voice_model = voice_model or cfg.PIPER_VOICE_MODEL
        self._speaker_id = speaker_id if speaker_id is not None else cfg.PIPER_SPEAKER_ID
        self._length_scale = length_scale or cfg.PIPER_LENGTH_SCALE
        self._noise_scale = cfg.PIPER_NOISE_SCALE
        self._noise_w = cfg.PIPER_NOISE_W

        # Piper model (lazy-loaded)
        self._piper = None
        self._is_loaded = False
        self._sample_rate: int = 22050  # updated after model load

        # Playback control
        self._is_speaking = False
        self._stop_event = threading.Event()
        self._speak_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        logger.info(
            "SpeechSynthesizer created  voice=%s  speaker=%d  "
            "rate=%.2f",
            self._voice_model, self._speaker_id, self._length_scale,
        )

    # ── Model Lifecycle ──────────────────────────────────────

    def _download_model_if_missing(self) -> None:
        """Download the Piper model files from Hugging Face if missing."""
        import os
        import urllib.request
        
        onnx_file = os.path.join(cfg.DATA_DIR, "models", f"{self._voice_model}.onnx")
        json_file = f"{onnx_file}.json"
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(onnx_file), exist_ok=True)
        
        if os.path.exists(onnx_file) and os.path.exists(json_file):
            return  # Already downloaded

        logger.info("Piper voice model '%s' not found locally.", self._voice_model)
        print(f"\n  [DOWNLOAD] Downloading Piper voice: {self._voice_model}...")
        
        try:
            # Parse model name (e.g., en_US-danny-low)
            parts = self._voice_model.split('-')
            lang = parts[0]
            lang_family = lang.split('_')[0]
            voice = parts[1]
            quality = parts[2]
            
            base_url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang_family}/{lang}/{voice}/{quality}/{self._voice_model}"
            
            # Download .onnx
            if not os.path.exists(onnx_file):
                print(f"  -> Downloading {onnx_file} (may take a minute)...")
                urllib.request.urlretrieve(f"{base_url}.onnx", onnx_file)
                
            # Download .json
            if not os.path.exists(json_file):
                print(f"  -> Downloading {json_file}...")
                urllib.request.urlretrieve(f"{base_url}.onnx.json", json_file)
                
            print("  [OK] Voice model downloaded successfully!\n")
            
        except Exception as exc:
            logger.error("Failed to download model: %s", exc)
            print(f"  [ERROR] Download failed. Make sure {self._voice_model} is a valid Piper voice.")
            raise

    def load_model(self) -> None:
        """
        Eagerly load the Piper voice model.

        Call at startup to avoid cold-start delay on the first
        ``speak()`` call.  Safe to call multiple times.
        """
        if self._is_loaded:
            logger.debug("Piper model already loaded -- skipping.")
            return

        logger.info("Loading Piper voice model '%s'...", self._voice_model)
        print(f"\n  [LOADING] Piper TTS voice: {self._voice_model}")

        try:
            from piper import PiperVoice

            # Ensure model exists before loading
            self._download_model_if_missing()

            print(f"           Loading voice model...", end="", flush=True)
            t0 = time.perf_counter()

            # Fix espeak-ng unicode path bug on Windows
            # The native espeak library fails if the path contains unicode
            # characters (e.g. OneDrive paths), falling back to a hardcoded
            # build path. We must provide an ASCII-safe 8.3 short path.
            espeak_data_arg = None
            import platform
            if platform.system() == "Windows":
                import importlib.util
                import ctypes
                from ctypes import wintypes
                piper_spec = importlib.util.find_spec("piper")
                if piper_spec and piper_spec.origin:
                    piper_pkg_dir = os.path.dirname(piper_spec.origin)
                    espeak_data = os.path.join(piper_pkg_dir, "espeak-ng-data")
                    if os.path.isdir(espeak_data):
                        # Convert to Windows short path (8.3 format)
                        _GetShortPathNameW = ctypes.windll.kernel32.GetShortPathNameW
                        _GetShortPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
                        _GetShortPathNameW.restype = wintypes.DWORD
                        buf_size = _GetShortPathNameW(espeak_data, None, 0)
                        buf = ctypes.create_unicode_buffer(buf_size)
                        _GetShortPathNameW(espeak_data, buf, buf_size)
                        espeak_data_arg = buf.value

            onnx_path = os.path.join(cfg.DATA_DIR, "models", f"{self._voice_model}.onnx")
            
            kwargs = {"use_cuda": False} # CPU-only for Pi compatibility
            if espeak_data_arg:
                kwargs["espeak_data_dir"] = espeak_data_arg
                
            self._piper = PiperVoice.load(onnx_path, **kwargs)

            # Read the native sample rate from the loaded model
            if hasattr(self._piper, "config") and self._piper.config:
                self._sample_rate = self._piper.config.sample_rate
            else:
                self._sample_rate = 22050

            self._is_loaded = True
            elapsed = time.perf_counter() - t0

            print(f" done! ({elapsed:.1f}s)")
            print(f"  [OK]    Voice synthesis ready\n")

            logger.info(
                "Piper model loaded in %.2fs  sample_rate=%d",
                elapsed, self._sample_rate,
            )

        except ImportError:
            logger.error(
                "piper-tts is not installed.  "
                "Run: pip install piper-tts"
            )
            raise

        except Exception as exc:
            logger.exception("Failed to load Piper model: %s", exc)
            raise

    def unload_model(self) -> None:
        """Release the voice model from memory."""
        self.stop()
        self._piper = None
        self._is_loaded = False
        logger.info("Piper model unloaded.")

    # ── Core: Speak ──────────────────────────────────────────

    def speak(self, text: str) -> None:
        """
        Synthesise *text* and play it through the default speaker.

        Blocks until playback finishes or ``stop()`` is called.
        Long text is split into sentences and played sequentially,
        allowing mid-utterance interruption.

        Parameters
        ----------
        text : str
            Plain text to speak.  Empty / whitespace-only text is
            silently ignored.
        """
        if not text or not text.strip():
            return

        if not self._is_loaded:
            self.load_model()

        self._stop_event.clear()

        with self._lock:
            self._is_speaking = True

        try:
            sentences = self._split_sentences(text)

            for sentence in sentences:
                if self._stop_event.is_set():
                    logger.debug("Speech interrupted before: %r", sentence[:40])
                    break

                audio = self._synthesize(sentence)
                if audio is not None:
                    self._play_audio(audio)

        except Exception as exc:
            logger.exception("Speech playback error: %s", exc)

        finally:
            with self._lock:
                self._is_speaking = False

    def speak_async(self, text: str) -> None:
        """
        Non-blocking version of ``speak()``.

        Spawns a background thread so the caller can continue
        immediately.  Use ``stop()`` to interrupt, ``wait()`` to
        block until finished.
        """
        self.stop()  # cancel any ongoing speech

        self._speak_thread = threading.Thread(
            target=self.speak,
            args=(text,),
            name="tts-playback",
            daemon=True,
        )
        self._speak_thread.start()

    def wait(self, timeout: Optional[float] = None) -> None:
        """Block until async playback completes."""
        if self._speak_thread and self._speak_thread.is_alive():
            self._speak_thread.join(timeout=timeout)

    # ── Core: Stop ───────────────────────────────────────────

    def stop(self) -> None:
        """
        Interrupt any ongoing speech playback immediately.

        Safe to call even when nothing is playing.
        """
        self._stop_event.set()
        speaker.stop_audio()

        if self._speak_thread and self._speak_thread.is_alive():
            self._speak_thread.join(timeout=2.0)

        with self._lock:
            self._is_speaking = False

        logger.debug("Speech stopped.")

    # ── Internal: Synthesis ──────────────────────────────────

    def _synthesize(self, text: str) -> Optional[np.ndarray]:
        """
        Run Piper TTS on a single sentence.

        Returns
        -------
        np.ndarray or None
            Int16 audio array, or ``None`` on failure.
        """
        if self._piper is None:
            return None

        try:
            # Piper's synthesize returns Iterable[AudioChunk]
            audio_bytes = b""
            
            from piper.voice import SynthesisConfig
            syn_config = SynthesisConfig(
                speaker_id=self._speaker_id,
                length_scale=self._length_scale,
                noise_scale=self._noise_scale,
                noise_w_scale=self._noise_w,
            )

            for chunk in self._piper.synthesize(text, syn_config=syn_config):
                audio_bytes += chunk.audio_int16_bytes

                # Check for interruption mid-synthesis
                if self._stop_event.is_set():
                    return None

            if not audio_bytes:
                return None

            # Raw PCM int16 → numpy array
            audio = np.frombuffer(audio_bytes, dtype=np.int16)
            return audio

        except Exception as exc:
            logger.exception("Synthesis failed for: %r -- %s", text[:40], exc)
            return None

    # ── Internal: Playback ───────────────────────────────────

    def _play_audio(self, audio: np.ndarray) -> None:
        """
        Play an int16 numpy array through the default output.

        Blocks until playback completes or ``stop()`` is called.
        """
        if self._stop_event.is_set():
            return

        try:
            speaker.play_audio_blocking(
                audio,
                sample_rate=self._sample_rate,
                device=cfg.AUDIO_OUTPUT_DEVICE,
            )

        except Exception as exc:
            if "PortAudio" in str(type(exc)):
                logger.error("Audio playback device error: %s", exc)
            else:
                logger.exception("Playback error: %s", exc)

    # ── Text Processing ──────────────────────────────────────

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """
        Split text into sentence-sized chunks for responsive
        playback and mid-utterance interruption.

        Splits on sentence-ending punctuation (``.``, ``!``, ``?``)
        followed by whitespace, or on newlines.
        """
        # Split on sentence boundaries
        parts = re.split(r'(?<=[.!?])\s+|\n+', text.strip())

        # Filter empty strings and strip whitespace
        sentences = [s.strip() for s in parts if s.strip()]

        # If no splits were made, return the whole text as one chunk
        return sentences if sentences else [text.strip()]

    # ── Properties ───────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._is_speaking

    @property
    def voice_model(self) -> str:
        return self._voice_model

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    # ── Dunder ───────────────────────────────────────────────

    def __repr__(self) -> str:
        status = "speaking" if self.is_speaking else (
            "loaded" if self._is_loaded else "unloaded"
        )
        return (
            f"<SpeechSynthesizer voice={self._voice_model!r} "
            f"rate={self._length_scale:.2f} {status}>"
        )

    def __del__(self) -> None:
        self.stop()
