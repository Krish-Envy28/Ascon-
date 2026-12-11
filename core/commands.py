"""
Ascon — Voice Command Router
===============================
Intercepts explicit system/assistant voice commands (after wake word +
transcription) before forwarding general queries to the Groq LLM.

Supported commands (after saying "Hey Ascon" + beep)
----------------------------------------------------
* Raspberry Pi OS shutdown : "shutdown system", "shutdown raspberry pi", "power off"
* Raspberry Pi OS reboot   : "reboot system", "reboot raspberry pi", "restart pi"
* Assistant-only stop      : "stop assistant", "exit assistant", "stop ascon"
* Conversation reset       : "clear memory", "new conversation"
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Optional

from config import cfg

logger = logging.getLogger(__name__)

_PREFIXES = (
    "hey ascon ",
    "ascon ",
    "please ",
    "can you ",
    "could you ",
    "would you ",
)

_SHUTDOWN_PHRASES = frozenset({
    "shutdown",
    "shut down",
    "shutdown now",
    "shut down now",
    "shutdown system",
    "shut down system",
    "shutdown the system",
    "shut down the system",
    "shutdown raspberry pi",
    "shut down raspberry pi",
    "shutdown the raspberry pi",
    "shut down the raspberry pi",
    "shutdown pi",
    "shut down pi",
    "shutdown the pi",
    "shut down the pi",
    "power off",
    "poweroff",
    "power off system",
    "power off the system",
    "power off raspberry pi",
    "power off the raspberry pi",
    "power off pi",
    "power off the pi",
    "turn off system",
    "turn off raspberry pi",
    "turn off the raspberry pi",
})

_REBOOT_PHRASES = frozenset({
    "reboot",
    "reboot now",
    "reboot system",
    "reboot the system",
    "reboot raspberry pi",
    "reboot the raspberry pi",
    "reboot pi",
    "reboot the pi",
    "restart system",
    "restart the system",
    "restart raspberry pi",
    "restart the raspberry pi",
    "restart pi",
    "restart the pi",
    "restart now",
})

_EXIT_ASSISTANT_PHRASES = frozenset({
    "stop assistant",
    "exit assistant",
    "quit assistant",
    "shutdown assistant",
    "shut down assistant",
    "stop ascon",
    "exit ascon",
    "quit ascon",
})

_CLEAR_MEMORY_PHRASES = frozenset({
    "clear memory",
    "clear conversation",
    "forget conversation",
    "new conversation",
    "reset conversation",
})

_CONFIRM_PHRASES = frozenset({
    "confirm",
    "yes",
    "yes confirm",
    "confirm shutdown",
    "confirm shut down",
    "confirm reboot",
    "confirm restart",
    "proceed",
})

_CONFIRM_WINDOW_SECONDS = 15.0


@dataclass(frozen=True)
class CommandResult:
    """Result returned by :meth:`VoiceCommandHandler.handle`."""

    handled: bool
    reply: str = ""
    action: Optional[str] = None  # None | "exit_assistant" | "poweroff" | "reboot"


def normalize_command_text(text: str) -> str:
    """Lowercase, strip punctuation, and remove polite filler prefixes."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    cleaned = " ".join(cleaned.split())
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
                changed = True
    return cleaned


class VoiceCommandHandler:
    """Matches voice commands and dispatches safe OS/assistant actions."""

    def __init__(self, brain=None) -> None:
        self._brain = brain
        self._pending_action: Optional[str] = None
        self._pending_expires_at: float = 0.0

    def handle(self, text: str) -> CommandResult:
        """
        Inspect transcribed *text* for a local voice command.

        Returns ``CommandResult(handled=False)`` if *text* is a normal
        question/chat intended for the LLM.
        """
        if not text or not text.strip():
            return CommandResult(handled=False)

        norm = normalize_command_text(text)
        if not norm:
            return CommandResult(handled=False)

        # Expire stale pending power confirmation
        if self._pending_action and time.monotonic() > self._pending_expires_at:
            self._pending_action = None

        # Check pending two-step confirmation if active
        if self._pending_action and norm in _CONFIRM_PHRASES:
            action = self._pending_action
            self._pending_action = None
            return self._build_power_result(action)

        if norm in _CLEAR_MEMORY_PHRASES:
            self._pending_action = None
            if self._brain is not None:
                self._brain.clear_history()
            return CommandResult(
                handled=True,
                reply="Conversation history cleared.",
            )

        if norm in _EXIT_ASSISTANT_PHRASES:
            self._pending_action = None
            return CommandResult(
                handled=True,
                reply="Stopping Ascon assistant. Goodbye.",
                action="exit_assistant",
            )

        if norm in _SHUTDOWN_PHRASES or (norm.endswith(" now") and norm[:-4].strip() in _SHUTDOWN_PHRASES):
            return self._request_power_action("poweroff")

        if norm in _REBOOT_PHRASES or (norm.endswith(" now") and norm[:-4].strip() in _REBOOT_PHRASES):
            return self._request_power_action("reboot")

        return CommandResult(handled=False)

    def _request_power_action(self, action: str) -> CommandResult:
        if not cfg.VOICE_POWER_COMMANDS_ENABLED:
            return CommandResult(
                handled=True,
                reply="Voice power commands are disabled in configuration.",
            )

        if sys.platform == "win32" and not cfg.VOICE_POWER_ALLOW_WINDOWS:
            label = "shutdown" if action == "poweroff" else "reboot"
            logger.info("Blocked Windows %s voice command (VOICE_POWER_ALLOW_WINDOWS=false).", label)
            return CommandResult(
                handled=True,
                reply=f"System {label} is only enabled on Raspberry Pi.",
            )

        if cfg.VOICE_POWER_REQUIRE_CONFIRMATION:
            self._pending_action = action
            self._pending_expires_at = time.monotonic() + _CONFIRM_WINDOW_SECONDS
            label = "shutdown" if action == "poweroff" else "reboot"
            return CommandResult(
                handled=True,
                reply=f"Say confirm {label} within fifteen seconds to proceed.",
            )

        return self._build_power_result(action)

    @staticmethod
    def _build_power_result(action: str) -> CommandResult:
        if action == "poweroff":
            return CommandResult(
                handled=True,
                reply="Shutting down the system now. Goodbye.",
                action="poweroff",
            )
        return CommandResult(
            handled=True,
            reply="Rebooting the system now.",
            action="reboot",
        )


def execute_system_power(action: str) -> bool:
    """
    Execute an OS-level poweroff or reboot non-interactively.

    Uses ``sudo -n`` on Linux/Raspberry Pi so it never hangs waiting for
    a password inside ``systemd``.  Returns True if the OS command was
    dispatched cleanly.
    """
    if action not in ("poweroff", "reboot"):
        return False

    if sys.platform == "win32":
        if not cfg.VOICE_POWER_ALLOW_WINDOWS:
            logger.warning("Refusing OS %s on Windows (VOICE_POWER_ALLOW_WINDOWS=false).", action)
            return False
        flag = "/s" if action == "poweroff" else "/r"
        result = subprocess.run(["shutdown", flag, "/t", "0"], capture_output=True, text=True)
        return result.returncode == 0

    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    prefix = [] if is_root else ["sudo", "-n"]

    candidates: list[list[str]] = []
    if action == "poweroff":
        for bin_path in (shutil.which("shutdown"), "/sbin/shutdown", "/usr/sbin/shutdown"):
            if bin_path and os.path.exists(bin_path):
                candidates.append(prefix + [bin_path, "-h", "now"])
                break
        for bin_path in (shutil.which("systemctl"), "/bin/systemctl", "/usr/bin/systemctl"):
            if bin_path and os.path.exists(bin_path):
                candidates.append(prefix + [bin_path, "poweroff"])
                break
    else:
        for bin_path in (shutil.which("reboot"), "/sbin/reboot", "/usr/sbin/reboot"):
            if bin_path and os.path.exists(bin_path):
                candidates.append(prefix + [bin_path])
                break
        for bin_path in (shutil.which("systemctl"), "/bin/systemctl", "/usr/bin/systemctl"):
            if bin_path and os.path.exists(bin_path):
                candidates.append(prefix + [bin_path, "reboot"])
                break

    for cmd in candidates:
        logger.info("Executing power command: %s", " ".join(cmd))
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                return True
            logger.error(
                "Power command %r failed (rc=%d): %s",
                " ".join(cmd), result.returncode, (result.stderr or "").strip(),
            )
        except Exception as exc:
            logger.error("Power command %r raised: %s", " ".join(cmd), exc)

    return False
