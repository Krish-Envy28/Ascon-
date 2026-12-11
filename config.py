"""
Ascon — Centralised Configuration
===================================
All tunables live here. Values are read from environment variables
(via .env) with sensible defaults so the app works out-of-the-box
on both Windows and Raspberry Pi.

Usage:
    from config import cfg
    from groq import Groq
    client = Groq(api_key=cfg.GROQ_API_KEY)
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env from project root ─────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env(key: str, default=None, cast=None):
    """Read an env var, optionally casting to a type."""
    value = os.getenv(key, default)
    if value is None:
        return None
    if cast is bool:
        return str(value).lower() in ("1", "true", "yes")
    return cast(value) if cast else value


def _validate_audio_device(
    device_id: int | None,
    kind: str,          # "input" or "output"
) -> int | None:
    """
    Validate that *device_id* exists on this machine and supports
    the requested *kind* ("input" or "output").

    Returns the device_id unchanged if valid, or ``None`` (system
    default) if the device doesn't exist or doesn't have the right
    channels.  This makes the config completely portable — copy the
    project to any PC or Raspberry Pi and it always works.

    The validation is skipped (returns device_id as-is) when
    sounddevice is not installed yet — that case is handled at
    startup time by start_ascon.py.
    """
    if device_id is None:
        return None

    try:
        import sounddevice as sd
        devices = sd.query_devices()
        num_devices = len(devices)

        if device_id < 0 or device_id >= num_devices:
            logging.warning(
                "[Config] AUDIO_%s_DEVICE=%d does not exist on this machine "
                "(%d devices found) -- falling back to auto/default.",
                kind.upper(), device_id, num_devices,
            )
            return None

        dev = devices[device_id]
        channel_key = f"max_{kind}_channels"

        if dev.get(channel_key, 0) == 0:
            logging.warning(
                "[Config] AUDIO_%s_DEVICE=%d (%r) has no %s channels "
                "-- falling back to system default.",
                kind.upper(), device_id, dev.get("name", "?"), kind,
            )
            return None

        logging.info(
            "[Config] AUDIO_%s_DEVICE=%d  ->  %r",
            kind.upper(), device_id, dev.get("name", "?"),
        )
        return device_id

    except Exception:
        # sounddevice not installed yet OR PortAudio not available;
        # return as-is and let the hardware layer handle it.
        return device_id


# ═════════════════════════════════════════════════════════════
#  GROQ  /  LLM
# ═════════════════════════════════════════════════════════════
GROQ_API_KEY: str = _env("GROQ_API_KEY", "")
GROQ_TIMEOUT: float = _env("GROQ_TIMEOUT", 30.0, float)
LLM_MODEL: str = _env("LLM_MODEL", "openai/gpt-oss-20b")
LLM_TEMPERATURE: float = _env("LLM_TEMPERATURE", 0.7, float)
LLM_MAX_TOKENS: int = _env("LLM_MAX_TOKENS", 1024, int)
LLM_TOP_P: float = _env("LLM_TOP_P", 1.0, float)
LLM_STREAM: bool = _env("LLM_STREAM", True, bool)
LLM_REASONING_EFFORT: str = _env("LLM_REASONING_EFFORT", "low")


# ═════════════════════════════════════════════════════════════
#  SPEECH-TO-TEXT  (Faster Whisper)
# ═════════════════════════════════════════════════════════════
WHISPER_MODEL_SIZE: str = _env("WHISPER_MODEL_SIZE", "base.en")
WHISPER_DEVICE: str = _env("WHISPER_DEVICE", "cpu")        # "cpu" | "cuda"
WHISPER_COMPUTE_TYPE: str = _env("WHISPER_COMPUTE_TYPE", "int8")  # int8 for Pi
WHISPER_LANGUAGE: str = _env("WHISPER_LANGUAGE", "en")
WHISPER_BEAM_SIZE: int = _env("WHISPER_BEAM_SIZE", 5, int)

# ═════════════════════════════════════════════════════════════
#  TEXT-TO-SPEECH  (Piper)
# ═════════════════════════════════════════════════════════════
PIPER_VOICE_MODEL: str = _env(
    "PIPER_VOICE_MODEL", "en_US-lessac-medium"
)
PIPER_SPEAKER_ID: int = _env("PIPER_SPEAKER_ID", 0, int)
PIPER_LENGTH_SCALE: float = _env("PIPER_LENGTH_SCALE", 1.0, float)  # speaking rate
PIPER_NOISE_SCALE: float = _env("PIPER_NOISE_SCALE", 0.667, float)
PIPER_NOISE_W: float = _env("PIPER_NOISE_W", 0.8, float)

# ═════════════════════════════════════════════════════════════
#  AUDIO  /  RECORDING  (SoundDevice)
# ═════════════════════════════════════════════════════════════
AUDIO_SAMPLE_RATE: int = _env("AUDIO_SAMPLE_RATE", 16000, int)
AUDIO_CHANNELS: int = _env("AUDIO_CHANNELS", 1, int)
AUDIO_DTYPE: str = _env("AUDIO_DTYPE", "int16")  # numpy dtype
AUDIO_BLOCK_SIZE: int = _env("AUDIO_BLOCK_SIZE", 1024, int)
AUDIO_INPUT_DEVICE:  int | None = _validate_audio_device(_env("AUDIO_INPUT_DEVICE",  None, int), "input")
AUDIO_OUTPUT_DEVICE: int | None = _validate_audio_device(_env("AUDIO_OUTPUT_DEVICE", None, int), "output")

# Silence / voice-activity thresholds
SILENCE_THRESHOLD: int = _env("SILENCE_THRESHOLD", 500, int)      # amplitude
SILENCE_DURATION: float = _env("SILENCE_DURATION", 1.5, float)    # seconds of silence to stop
MAX_RECORD_SECONDS: float = _env("MAX_RECORD_SECONDS", 30.0, float)

# ═════════════════════════════════════════════════════════════
#  CONVERSATION  LIMITS
# ═════════════════════════════════════════════════════════════
MAX_HISTORY_TURNS: int = _env("MAX_HISTORY_TURNS", 10, int)
MAX_HISTORY_TOKENS: int = _env("MAX_HISTORY_TOKENS", 4096, int)

# ═════════════════════════════════════════════════════════════
#  WAKE  WORD  (OpenWakeWord)
# ═════════════════════════════════════════════════════════════
WAKE_WORD: str = _env("WAKE_WORD", "hey_jarvis")  # built-in OWW model; swap for custom .onnx via WAKEWORD_MODEL_PATH
WAKEWORD_THRESHOLD: float = _env("WAKEWORD_THRESHOLD", 0.5, float)
WAKEWORD_CHUNK_SIZE: int = _env("WAKEWORD_CHUNK_SIZE", 1280, int)  # ~80 ms at 16 kHz
WAKEWORD_MODEL_PATH: str = _env("WAKEWORD_MODEL_PATH", "")  # custom .onnx model
WAKEWORD_INFERENCE_FRAMEWORK: str = _env("WAKEWORD_INFERENCE_FRAMEWORK", "onnx")

# ═════════════════════════════════════════════════════════════
#  PATHS  /  DATA
# ═════════════════════════════════════════════════════════════
DATA_DIR: Path = Path(_env("DATA_DIR", str(BASE_DIR / "data")))
LOG_DIR: Path = Path(_env("LOG_DIR", str(DATA_DIR / "logs")))
CACHE_DIR: Path = Path(_env("CACHE_DIR", str(DATA_DIR / "cache")))

# ═════════════════════════════════════════════════════════════
#  MEMORY
# ═════════════════════════════════════════════════════════════
MEMORY_ENABLED: bool = _env("MEMORY_ENABLED", True, bool)
MEMORY_FILE: Path = Path(_env("MEMORY_FILE", str(DATA_DIR / "memory.json")))

# ═════════════════════════════════════════════════════════════
#  LOGGING
# ═════════════════════════════════════════════════════════════
DEV_MODE: bool = _env("DEV_MODE", True, bool)
LOG_LEVEL: str = _env("LOG_LEVEL", "INFO").upper()
LOG_TO_FILE: bool = _env("LOG_TO_FILE", False, bool)
LOG_FORMAT: str = _env(
    "LOG_FORMAT",
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

# ═════════════════════════════════════════════════════════════
#  VOICE  COMMANDS  &  POWER  CONTROL
# ═════════════════════════════════════════════════════════════
VOICE_POWER_COMMANDS_ENABLED: bool = _env("VOICE_POWER_COMMANDS_ENABLED", True, bool)
VOICE_POWER_ALLOW_WINDOWS: bool = _env("VOICE_POWER_ALLOW_WINDOWS", False, bool)
VOICE_POWER_REQUIRE_CONFIRMATION: bool = _env("VOICE_POWER_REQUIRE_CONFIRMATION", False, bool)


# ═════════════════════════════════════════════════════════════
#  RASPBERRY PI  HARDWARE  (future)
# ═════════════════════════════════════════════════════════════
RPI_ENABLED: bool = _env("RPI_ENABLED", False, bool)
RPI_LED_PIN: int = _env("RPI_LED_PIN", 17, int)       # BCM pin for status LED
RPI_BUTTON_PIN: int = _env("RPI_BUTTON_PIN", 27, int) # BCM pin for push-to-talk


# ═════════════════════════════════════════════════════════════
#  CONFIGURATION NAMESPACE
# ═════════════════════════════════════════════════════════════
class _Config:
    """
    Namespace wrapper — exposes every module-level constant as an
    attribute so you can pass ``cfg`` around instead of importing
    individual names.

        from config import cfg
        print(cfg.LLM_MODEL)
    """

    def __getattr__(self, name: str):
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(f"Config has no setting '{name}'") from None

    def __repr__(self) -> str:
        keys = [k for k in globals() if k.isupper() and not k.startswith("_")]
        return f"<AsconConfig [{len(keys)} settings]>"

    def as_dict(self) -> dict:
        """Return all settings as a plain dict (useful for debugging)."""
        return {k: v for k, v in globals().items()
                if k.isupper() and not k.startswith("_")}


cfg = _Config()
