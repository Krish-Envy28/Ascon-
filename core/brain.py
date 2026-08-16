"""
Ascon — Brain (LLM Interface)
================================
Modular Groq client that manages conversation history and returns
clean text responses optimised for voice output.

The class uses the official Groq SDK, which follows the OpenAI
client interface.  To switch to another OpenAI-compatible provider
(OpenAI, Together, Ollama, etc.) you only need to change the
``client`` instantiation — every other line stays the same.

Usage:
    from core.brain import Brain
    brain = Brain()
    reply = brain.ask("What's the weather like?")
    print(reply)
"""

from __future__ import annotations

import re
import logging
from typing import Optional
import json
import urllib.request
import urllib.error

from config import cfg
from core.personality import DEFAULT_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class Brain:
    """
    High-level LLM wrapper for the Ascon voice assistant.

    Features
    --------
    * Single shared ``Groq`` client (one TCP pool for all requests).
    * Sliding-window conversation history (max turns configurable).
    * Configurable system prompt, model, temperature, etc.
    * Voice-friendly text cleanup (strips markdown, emojis, URLs).
    * Graceful error handling — never crashes, always returns text.
    * Direct HTTP connection to Ollama (zero third-party dependencies).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        self._api_key = api_key or "ollama"
        self._base_url = cfg.OLLAMA_BASE_URL
        self._model = model or cfg.LLM_MODEL
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

        # ── Conversation history ─────────────────────────────
        self._history: list[dict[str, str]] = []
        self._max_turns: int = cfg.MAX_HISTORY_TURNS

        logger.info(
            "Brain initialised  model=%s  max_turns=%d",
            self._model, self._max_turns,
        )

    # ─── Properties ──────────────────────────────────────────

    @property
    def model(self) -> str:
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        logger.info("Model changed: %s -> %s", self._model, value)
        self._model = value

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str) -> None:
        self._system_prompt = value

    @property
    def history(self) -> list[dict[str, str]]:
        """Read-only copy of conversation history."""
        return list(self._history)

    # ─── Core API ────────────────────────────────────────────

    def ask(self, user_input: str) -> str:
        """
        Send *user_input* to the LLM and return a clean text reply.

        The full message chain sent to the API is:
            [system] + [history…] + [user_input]

        The assistant's reply is appended to history automatically.
        """
        if not user_input or not user_input.strip():
            return ""

        user_input = user_input.strip()

        # Build the messages payload
        messages = self._build_messages(user_input)

        url = self._base_url
        if url.endswith("/v1"):
            url = url[:-3]
        url = url.rstrip("/") + "/api/chat"

        data = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": cfg.LLM_TEMPERATURE,
                "top_p": cfg.LLM_TOP_P,
                "num_predict": cfg.LLM_MAX_TOKENS,
            }
        }
        
        req = urllib.request.Request(
            url, 
            data=json.dumps(data).encode("utf-8"), 
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
                
            raw_reply = result.get("message", {}).get("content", "")
            clean_reply = self._clean_for_voice(raw_reply)

            # Persist the turn
            self._push_turn("user", user_input)
            self._push_turn("assistant", clean_reply)

            logger.debug("LLM reply (%d chars): %.80s...", len(clean_reply), clean_reply)
            return clean_reply

        except urllib.error.URLError as exc:
            logger.error("Cannot reach Ollama API: %s", exc)
            return "Sorry, I can't connect to my brain right now."

        except Exception as exc:
            logger.exception("Unexpected LLM error: %s", exc)
            return "I ran into an unexpected problem. Please try again."

    def ask_stream(self, user_input: str):
        """
        Yield reply tokens as they arrive (generator).

        Useful for future real-time TTS streaming where you want to
        start speaking before the full reply is complete.
        """
        if not user_input or not user_input.strip():
            return

        user_input = user_input.strip()
        messages = self._build_messages(user_input)
        
        url = self._base_url
        if url.endswith("/v1"):
            url = url[:-3]
        url = url.rstrip("/") + "/api/chat"

        data = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": cfg.LLM_TEMPERATURE,
                "top_p": cfg.LLM_TOP_P,
                "num_predict": cfg.LLM_MAX_TOKENS,
            }
        }
        
        req = urllib.request.Request(
            url, 
            data=json.dumps(data).encode("utf-8"), 
            headers={"Content-Type": "application/json"}
        )

        full_reply_parts: list[str] = []

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                for line in response:
                    if line:
                        chunk = json.loads(line.decode("utf-8"))
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            full_reply_parts.append(token)
                            yield token

            # After streaming, persist the full turn
            full_reply = self._clean_for_voice("".join(full_reply_parts))
            self._push_turn("user", user_input)
            self._push_turn("assistant", full_reply)

        except urllib.error.URLError as exc:
            logger.error("Stream network error: %s", exc)
            yield "Sorry, I encountered an error."

        except Exception as exc:
            logger.exception("Unexpected stream error: %s", exc)
            yield "I ran into an unexpected problem."

    # ─── History Management ──────────────────────────────────

    def clear_history(self) -> None:
        """Wipe conversation memory (start a fresh session)."""
        self._history.clear()
        logger.info("Conversation history cleared.")

    def _push_turn(self, role: str, content: str) -> None:
        """Append a message and trim history to the configured limit."""
        self._history.append({"role": role, "content": content})

        # Each "turn" = one user + one assistant message (2 entries)
        max_entries = self._max_turns * 2
        if len(self._history) > max_entries:
            overflow = len(self._history) - max_entries
            self._history = self._history[overflow:]
            logger.debug("History trimmed to %d entries.", max_entries)

    def _build_messages(self, user_input: str) -> list[dict[str, str]]:
        """Assemble the full message chain for the API call."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
        ]
        messages.extend(self._history)
        messages.append({"role": "user", "content": user_input})
        return messages

    # ─── Voice-Friendly Text Cleanup ─────────────────────────

    @staticmethod
    def _clean_for_voice(text: str) -> str:
        """
        Strip formatting artefacts that sound bad when read aloud.

        Removes:
          • Markdown bold/italic/code/headers
          • Bullet-point symbols
          • URLs
          • Excessive whitespace
        """
        # Remove markdown code blocks (``` ... ```)
        text = re.sub(r"```[\s\S]*?```", "", text)

        # Remove inline code (`...`)
        text = re.sub(r"`([^`]+)`", r"\1", text)

        # Remove markdown headers (# ... )
        text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)

        # Remove bold / italic markers
        text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
        text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)

        # Remove markdown links [text](url) → text
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

        # Remove bare URLs
        text = re.sub(r"https?://\S+", "", text)

        # Remove bullet points / numbered-list markers
        text = re.sub(r"^[\s]*[-*•]\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"^[\s]*\d+\.\s+", "", text, flags=re.MULTILINE)

        # Collapse whitespace
        text = re.sub(r"\n{2,}", "\n", text)
        text = re.sub(r"  +", " ", text)

        return text.strip()

    # ─── Dunder ──────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"<Brain model={self._model!r} "
            f"history={len(self._history) // 2} turns>"
        )
