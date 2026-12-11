"""
Ascon — Main Controller
==========================
Central orchestrator for the Ascon voice assistant.

This module contains **zero** business logic.  It only:
  1. Initialises every subsystem.
  2. Runs the main event loop.
  3. Coordinates state transitions.
  4. Handles shutdown.

Pipeline per cycle
------------------
    IDLE ──(wake word)──► LISTENING ──(silence)──►
    [Command check / Groq LLM] ──► SPEAKING ──(done)──► IDLE

Usage:
    python main.py
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import time

# ── Project imports ──────────────────────────────────────────
from config import cfg

from core.state import State, state_mgr
from core.brain import Brain
from core.commands import VoiceCommandHandler, execute_system_power
from core.memory import memory
from core.diagnostics import run_boot_diagnostics

# Display is optional hardware — guard so missing RPi libs don't crash startup
try:
    from hardware.display import display as _display
except Exception:  # noqa: BLE001
    _display = None  # type: ignore[assignment]

from voice.recorder import Recorder
from voice.whisper import SpeechRecognizer
from voice.tts import SpeechSynthesizer
from voice.wakeword import WakeWordDetector


# ═════════════════════════════════════════════════════════════
#  LOGGING  SETUP
# ═════════════════════════════════════════════════════════════

def _setup_logging() -> None:
    """Configure root logger from config values."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if cfg.LOG_TO_FILE:
        cfg.LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            cfg.LOG_DIR / "ascon.log", encoding="utf-8",
        )
        handlers.append(file_handler)

    logging.basicConfig(
        level=getattr(logging, cfg.LOG_LEVEL, logging.INFO),
        format=cfg.LOG_FORMAT,
        handlers=handlers,
    )

logger: logging.Logger = logging.getLogger("ascon")


# ═════════════════════════════════════════════════════════════
#  ASCON  CONTROLLER
# ═════════════════════════════════════════════════════════════

class Ascon:
    """
    Main lifecycle controller — initialises modules, runs the
    event loop, and coordinates state transitions.

    Every subsystem is injected via the constructor so the
    controller never creates dependencies itself.
    """

    def __init__(
        self,
        brain: Brain,
        recorder: Recorder,
        stt: SpeechRecognizer,
        tts: SpeechSynthesizer,
        wakeword: WakeWordDetector,
        commands: VoiceCommandHandler | None = None,
    ) -> None:
        self._brain = brain
        self._recorder = recorder
        self._stt = stt
        self._tts = tts
        self._wakeword = wakeword
        self._commands = commands or VoiceCommandHandler(brain=brain)
        self._running = False
        self._shutdown_called = False
        self._pending_power_action: str | None = None

    # ── Initialisation ───────────────────────────────────────

    def startup(self) -> None:
        """
        Load every subsystem and transition to IDLE.

        Order matters — heavy models load first so failures are
        caught before the event loop starts.
        """
        logger.info("=" * 50)
        logger.info("  ASCON  Voice Assistant -- starting up")
        logger.info("=" * 50)
        t0 = time.perf_counter()

        try:
            # 1. Memory (no-op in v1, but call for future compat)
            logger.info("[1/5] Initialising memory...")
            print("\n  [1/5] Initialising memory...")
            memory.initialize()
            print("  [OK]  Memory ready")

            # 2. STT model (heaviest load — downloads model on first run)
            logger.info("[2/5] Loading speech recognition model...")
            print("\n  [2/5] Loading speech recognition model...")
            self._stt.load_model()

            # 3. TTS model
            logger.info("[3/5] Loading speech synthesis model...")
            print("  [3/5] Loading speech synthesis model...")
            self._tts.load_model()

            # 3b. Boot diagnostics -- spoken self-check via TTS
            #     Runs AFTER tts loads so results can be spoken.
            #     Runs BEFORE mic calibration so mic issues are reported.
            logger.info("[3b] Running boot diagnostics...")
            print("  [3b] Running voice diagnostics...")
            run_boot_diagnostics(self._tts)

            # 4. Recorder calibration
            logger.info("[4/5] Calibrating microphone...")
            print("\n  [4/5] Calibrating microphone (1-2 seconds of silence)...")
            self._recorder.calibrate()
            print("  [OK]  Microphone calibrated")

            # 5. Wake-word detector
            logger.info("[5/5] Starting wake-word detector...")
            print("\n  [5/5] Starting wake-word detector...")
            self._wakeword.start()
            print("  [OK]  Listening for 'Ascon'")

            elapsed = time.perf_counter() - t0
            logger.info("All systems loaded in %.1fs.", elapsed)
            print(f"\n  {'='*50}")
            print(f"  All systems loaded in {elapsed:.1f}s")
            print("  Say 'Ascon' to begin!")
            print(f"  {'='*50}\n")

            if cfg.DEV_MODE:
                def _dev_state_logger(old: State, new: State) -> None:
                    print(f"\n[STATE] {new.value.upper()}")
                state_mgr.on_change(_dev_state_logger)

            # Transition to IDLE
            state_mgr.transition(State.IDLE)
            logger.info("Ascon is ready.  Say 'Hey Ascon' to begin.")

            # Announce startup status
            if not (cfg.GROQ_API_KEY or "").strip():
                self._tts.speak("Groq API key is not configured.")
            elif os.environ.get("ASCON_OFFLINE") == "1":
                self._tts.speak("Warning. No internet connection detected.")
            else:
                self._tts.speak("System is online and ready.")

        except Exception as exc:
            logger.exception("Startup failed: %s", exc)
            try:
                self._tts.speak("System error.")
            except Exception:
                pass
            state_mgr.transition(State.ERROR)
            raise SystemExit(1) from exc

    def shutdown(self, *, announce: bool = True) -> None:
        """
        Gracefully stop all subsystems and release resources.
        """
        if self._shutdown_called:
            return
        self._shutdown_called = True

        logger.info("Shutting down...")
        self._running = False

        # Announce shutdown only when not already spoken by a voice command
        if announce:
            try:
                self._tts.speak("Shutting down.")
            except Exception:
                pass

        # Stop active playback
        self._tts.stop()

        # Stop wake-word listener and unload model
        self._wakeword.stop(unload_model=True)

        # Unload models
        self._stt.unload_model()
        self._tts.unload_model()

        # Memory (no-op in v1)
        memory.save_memory()
        memory.shutdown()

        # Terminal state
        state_mgr.force(State.SHUTDOWN)
        logger.info("Ascon shut down cleanly.  Goodbye!")

    # ── Event Loop ───────────────────────────────────────────

    def run(self) -> None:
        """
        Main event loop.

        Blocks forever (until ``shutdown()`` or SIGINT).  Each
        iteration follows the pipeline:

            IDLE → wake word → LISTENING → record → transcribe →
            Brain → SPEAKING → play → IDLE
        """
        self._running = True

        while self._running:
            try:
                # ── IDLE: wait for wake word ─────────────────
                if not state_mgr.is_idle:
                    state_mgr.transition(State.IDLE)

                if not self._wakeword.is_running:
                    self._wakeword.start()

                detected = self._wakeword.wait_for_wake_word()
                if not detected or not self._running:
                    continue

                # Release the mic stream before opening Recorder (critical on RPi ALSA)
                self._wakeword.stop()

                # ── LISTENING: record user speech ────────────
                state_mgr.transition(State.LISTENING)
                logger.info("Listening...")
                
                # Play a short beep so the user knows they can speak
                from hardware.speaker import play_beep
                play_beep(cfg.AUDIO_OUTPUT_DEVICE)

                audio = self._recorder.record()

                if audio is None or len(audio) == 0:
                    logger.info("No audio captured -- returning to idle.")
                    state_mgr.transition(State.IDLE)
                    continue

                # ── Transcribe (internal, no state change) ───
                text = self._stt.transcribe(audio)

                if not text:
                    logger.info("No speech recognised -- returning to idle.")
                    state_mgr.transition(State.IDLE)
                    continue

                if cfg.DEV_MODE:
                    print(f"[USER] {text}")
                else:
                    logger.info("User said: %r", text)

                # ── Check local voice commands (shutdown/reboot/etc.) ──
                cmd_result = self._commands.handle(text)
                if cmd_result.handled:
                    if cmd_result.reply:
                        if cfg.DEV_MODE:
                            print(f"[CMD] {cmd_result.reply}")
                        state_mgr.transition(State.SPEAKING)
                        self._tts.speak(cmd_result.reply)

                    if cmd_result.action == "exit_assistant":
                        self._running = False
                        break

                    if cmd_result.action in ("poweroff", "reboot"):
                        self._pending_power_action = cmd_result.action
                        self._running = False
                        break

                    state_mgr.transition(State.IDLE)
                    continue

                # ── Brain: get response (internal) ───────────
                if cfg.DEV_MODE:
                    print(f"[LLM] Prompt sent to Groq ({self._brain.model})")

                reply = self._brain.ask(text)
                
                if cfg.DEV_MODE:
                    print(f"[AI] {reply}")
                else:
                    logger.info("Ascon says: %r", reply[:80])

                # ── SPEAKING: play response ──────────────────
                if cfg.DEV_MODE:
                    print("[TTS] Speech synthesis started")

                state_mgr.transition(State.SPEAKING)
                self._tts.speak(reply)

                # ── Back to IDLE ─────────────────────────────
                state_mgr.transition(State.IDLE)
                if cfg.DEV_MODE:
                    print("[READY] Returned to idle")

            except KeyboardInterrupt:
                logger.info("Interrupted by user.")
                break

            except Exception as exc:
                logger.exception("Error in main loop: %s", exc)
                try:
                    self._tts.speak("System error.")
                except Exception:
                    pass
                try:
                    state_mgr.transition(State.ERROR)
                    time.sleep(1)
                    state_mgr.transition(State.IDLE)
                except Exception:
                    logger.exception("Recovery failed -- restarting loop.")
                    state_mgr.force(State.IDLE)


# ═════════════════════════════════════════════════════════════
#  ENTRY  POINT
# ═════════════════════════════════════════════════════════════

def main() -> None:
    """Bootstrap and run Ascon."""
    _setup_logging()

    # ── Build dependencies ───────────────────────────────────
    brain    = Brain()
    recorder = Recorder()
    stt      = SpeechRecognizer()
    tts      = SpeechSynthesizer()
    wakeword = WakeWordDetector()

    # ── Assemble controller ──────────────────────────────────
    ascon = Ascon(
        brain=brain,
        recorder=recorder,
        stt=stt,
        tts=tts,
        wakeword=wakeword,
    )

    # ── Register signal handlers for clean shutdown ──────────
    def _handle_signal(sig, frame):
        logger.info("Signal %s received.", signal.Signals(sig).name)
        ascon.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # ── Run ──────────────────────────────────────────────────
    try:
        ascon.startup()
        ascon.run()
    except SystemExit:
        pass
    finally:
        power_action = ascon._pending_power_action
        ascon.shutdown(announce=(power_action is None))
        if power_action in ("poweroff", "reboot"):
            if not execute_system_power(power_action):
                logger.error("Failed to execute OS %s command.", power_action)


if __name__ == "__main__":
    main()
