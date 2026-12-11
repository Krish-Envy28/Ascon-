"""
Ascon — Wake-Word Detector
==============================
Continuously listens to the microphone in the background and fires
a callback (or unblocks a waiting thread) when the configured wake
word is detected.

Engine
------
Version 1 uses **OpenWakeWord** — a lightweight, cross-platform,
ONNX-based wake-word engine that runs on both Windows and
Raspberry Pi with minimal CPU usage.

The module is designed so the engine can be swapped in the future
(Porcupine, Snowboy, custom model, etc.) by subclassing
``WakeWordDetector`` and overriding ``_predict()``.

Architecture
------------
    ┌───────────────────────────────────┐
    │          WakeWordDetector         │
    │  start() · stop()                 │
    │  wait_for_wake_word()             │
    │  on_detected(callback)            │
    ├───────────────────────────────────┤
    │  v1: OpenWakeWord engine          │  ← current
    │  v2: Porcupine  (future)          │
    │  v3: Custom ONNX model  (future)  │
    └───────────────────────────────────┘

Usage:
    from voice.wakeword import WakeWordDetector

    detector = WakeWordDetector()
    detector.start()                     # background thread
    detector.wait_for_wake_word()        # blocks until detected
    detector.stop()

    # — or with callback —
    detector.on_detected(lambda: print("Wake word heard!"))
    detector.start()

Thread Model:
    ``start()`` spawns a daemon thread that reads microphone chunks
    via SoundDevice and feeds them to OpenWakeWord.  The main thread
    can block on ``wait_for_wake_word()`` or continue doing other
    work and react via a callback.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from hardware import microphone

try:
    from openwakeword.model import Model as OWWModel
except ImportError:
    OWWModel = None  # graceful degradation — detected at start()

from config import cfg

logger = logging.getLogger(__name__)

# Type alias
DetectionCallback = Callable[[], None]


class WakeWordDetector:
    """
    Background wake-word listener powered by OpenWakeWord.

    Parameters
    ----------
    wake_word : str, optional
        Model name to listen for (default from config).
        OpenWakeWord ships built-in models such as
        ``"hey_jarvis"``, ``"alexa"``, ``"hey_mycroft"``, etc.
        For a custom wake word, point ``WAKEWORD_MODEL_PATH``
        to your ``.onnx`` file.
    threshold : float, optional
        Detection confidence threshold (0.0–1.0).
    """

    def __init__(
        self,
        wake_word: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> None:
        self._wake_word = wake_word or cfg.WAKE_WORD or "hey_ascon"
        self._threshold = threshold or cfg.WAKEWORD_THRESHOLD
        self._model_path: Optional[str] = cfg.WAKEWORD_MODEL_PATH or None

        # Threading primitives
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._detected_event = threading.Event()
        self._lock = threading.Lock()

        # Observer callbacks
        self._callbacks: list[DetectionCallback] = []

        # OpenWakeWord model (lazy-loaded in start())
        self._oww_model: Optional[object] = None

        logger.info(
            "WakeWordDetector created  wake_word=%r  threshold=%.2f",
            self._wake_word, self._threshold,
        )

    # ── Public API ───────────────────────────────────────────

    def start(self) -> None:
        """
        Begin listening for the wake word in a background thread.

        Raises
        ------
        RuntimeError
            If OpenWakeWord is not installed.
        """
        if self._running:
            logger.warning("WakeWordDetector is already running.")
            return

        if OWWModel is None:
            raise RuntimeError(
                "openwakeword is not installed.  "
                "Run: pip install openwakeword"
            )

        # Load the model once and reuse across pause/resume cycles
        if self._oww_model is None:
            self._oww_model = self._load_model()
        elif hasattr(self._oww_model, "reset"):
            self._oww_model.reset()

        self._running = True
        self._detected_event.clear()

        self._thread = threading.Thread(
            target=self._listen_loop,
            name="wakeword-listener",
            daemon=True,
        )
        self._thread.start()
        logger.info("Wake-word listener started.")

    def stop(self, *, unload_model: bool = False) -> None:
        """Stop the background listener and release the microphone stream."""
        if self._running:
            self._running = False
            self._detected_event.set()  # unblock any waiters

            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=3.0)

            logger.info("Wake-word listener stopped.")

        if unload_model:
            self._oww_model = None

    def wait_for_wake_word(self, timeout: Optional[float] = None) -> bool:
        """
        Block the calling thread until the wake word is detected.

        Parameters
        ----------
        timeout : float, optional
            Maximum seconds to wait.  ``None`` = wait forever.

        Returns
        -------
        bool
            ``True`` if the wake word was detected,
            ``False`` if the timeout expired or the detector was
            stopped.
        """
        self._detected_event.clear()
        detected = self._detected_event.wait(timeout=timeout)

        if detected and self._running:
            logger.info("Wake word '%s' detected!", self._wake_word)
            return True
        return False

    def on_detected(self, callback: DetectionCallback) -> None:
        """Register a callback invoked when the wake word fires."""
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

    def remove_callback(self, callback: DetectionCallback) -> None:
        """Unregister a previously registered callback."""
        with self._lock:
            try:
                self._callbacks.remove(callback)
            except ValueError:
                pass

    # ── Properties ───────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def wake_word(self) -> str:
        return self._wake_word

    @wake_word.setter
    def wake_word(self, value: str) -> None:
        """Change the wake word (requires restart to take effect)."""
        self._wake_word = value
        logger.info("Wake word changed to '%s' (restart required).", value)

    # ── Internal ─────────────────────────────────────────────

    def _load_model(self) -> object:
        """
        Instantiate the OpenWakeWord model.

        Supports multiple comma-separated wake words in config.
        Automatically downloads pre-trained models if they are
        missing from the local installation.
        """
        try:
            # Parse comma-separated strings into lists
            raw_paths = [p.strip() for p in self._model_path.split(',')] if self._model_path else []
            custom_paths = []
            for p in raw_paths:
                if not p:
                    continue
                if os.path.exists(p):
                    custom_paths.append(p)
                else:
                    resolved = Path(cfg.BASE_DIR) / p
                    custom_paths.append(str(resolved) if resolved.exists() else p)

            built_in_words = [w.strip() for w in self._wake_word.split(',')] if self._wake_word else []

            if custom_paths:
                logger.info("Loading custom wake-word models: %s", custom_paths)
                model_args = custom_paths
            else:
                logger.info("Loading built-in wake-word models: %s", built_in_words)
                model_args = built_in_words

            def _instantiate_oww():
                try:
                    return OWWModel(
                        wakeword_models=model_args,
                        inference_framework=cfg.WAKEWORD_INFERENCE_FRAMEWORK,
                    )
                except TypeError:
                    return OWWModel(model_args)

            try:
                model = _instantiate_oww()
            except Exception as e:
                # Model file or internal components (melspectrogram.onnx) not found
                logger.info("Failed to load OWWModel: %s. Attempting to download missing models...", e)
                print("\n  [DOWNLOAD] Downloading missing wake-word models (one-time)...")
                try:
                    from openwakeword.utils import download_models
                    download_models()
                    logger.info("Models downloaded successfully.")
                    print("  [OK] Models downloaded!\n")

                    model = _instantiate_oww()
                except Exception as dl_exc:
                    logger.exception("Auto-download failed: %s", dl_exc)
                    raise
            return model

        except Exception as exc:
            logger.exception("Failed to load wake-word model: %s", exc)
            raise

    def _listen_loop(self) -> None:
        """
        Continuously capture microphone audio and run wake-word
        prediction.  Runs in a daemon thread.
        """
        chunk_size = cfg.WAKEWORD_CHUNK_SIZE
        sample_rate = cfg.AUDIO_SAMPLE_RATE

        try:
            with microphone.get_input_stream(
                sample_rate=sample_rate,
                channels=1,
                dtype="int16",
                block_size=chunk_size,
                device=cfg.AUDIO_INPUT_DEVICE,
            ) as stream:
                logger.debug(
                    "Microphone stream open  rate=%d  chunk=%d",
                    sample_rate, chunk_size,
                )

                while self._running:
                    audio_chunk, overflowed = stream.read(chunk_size)
                    if overflowed:
                        logger.warning("Audio buffer overflow in wake-word listener.")

                    # OpenWakeWord expects int16 mono as a flat array
                    audio_flat = audio_chunk.flatten()

                    # Console Volume Indicator
                    rms = float(np.sqrt(np.mean(audio_flat.astype(np.float32)**2)))
                    level = int(rms / 100)

                    # Run prediction through the override-able _predict() method
                    is_detected, max_score = self._predict(audio_flat)

                    print(f"\r[IDLE] Listening... {'#' * min(level, 20):<20} | Score: {max_score:.2f} \033[K", end="", flush=True)

                    if is_detected:
                        print()  # Newline after detection
                        self._on_wake_word_detected()

        except Exception as exc:
            logger.exception("Wake-word listener crashed: %s", exc)
        finally:
            self._running = False

    def _predict(self, audio_chunk: np.ndarray) -> tuple[bool, float]:
        """
        Run the wake-word model on a single audio chunk.

        Returns
        -------
        tuple[bool, float]
            (is_detected, max_score)
        """
        if self._oww_model is None:
            return False, 0.0

        # Feed audio to OpenWakeWord ONLY ONCE per chunk!
        prediction = self._oww_model.predict(audio_chunk)
        
        if not prediction:
            return False, 0.0
            
        max_score = max(prediction.values())

        # prediction is a dict: {"model_name": score, ...}
        for model_name, score in prediction.items():
            if score >= self._threshold:
                logger.debug(
                    "Wake-word match: model=%s  score=%.3f  threshold=%.3f",
                    model_name, score, self._threshold,
                )
                # Reset the model scores to avoid retriggering
                self._oww_model.reset()
                return True, max_score

        return False, max_score

    def _on_wake_word_detected(self) -> None:
        """Handle a confirmed wake-word detection."""
        # Signal any thread waiting on wait_for_wake_word()
        self._detected_event.set()

        # Notify all registered callbacks
        with self._lock:
            for cb in self._callbacks:
                try:
                    cb()
                except Exception:
                    logger.exception("Wake-word callback %r raised.", cb)

    # ── Dunder ───────────────────────────────────────────────

    def __repr__(self) -> str:
        status = "running" if self._running else "stopped"
        return (
            f"<WakeWordDetector word={self._wake_word!r} "
            f"threshold={self._threshold:.2f} {status}>"
        )

    def __del__(self) -> None:
        self.stop()
