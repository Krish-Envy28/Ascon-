"""
Ascon — Brain (Groq LLM Interface)
=====================================
Modular Groq client that manages conversation history and returns
clean text responses optimised for voice output.

Usage:
    from core.brain import Brain
    brain = Brain()
    reply = brain.ask("Tell me about SRIT.")
    print(reply)
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from groq import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from config import cfg
from core.memory import memory
from core.personality import DEFAULT_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = frozenset({"", "your_groq_api_key_here", "gsk_your_key_here"})


class Brain:
    """
    High-level Groq LLM wrapper for the Ascon voice assistant.

    Features
    --------
    * Single shared ``Groq`` client (one HTTP connection pool).
    * Sliding-window conversation history (max turns configurable).
    * Configurable system prompt, model, temperature, etc.
    * Voice-friendly text cleanup (strips markdown, emojis, URLs).
    * Graceful error handling — never crashes, always returns text.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else cfg.GROQ_API_KEY).strip()
        self._model = model or cfg.LLM_MODEL
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._client: Optional[Groq] = None

        # ── Conversation history ─────────────────────────────
        self._history: list[dict[str, str]] = []
        self._max_turns: int = cfg.MAX_HISTORY_TURNS

        logger.info(
            "Brain initialised (Groq)  model=%s  max_turns=%d",
            self._model, self._max_turns,
        )

    # ─── Client Helper ───────────────────────────────────────

    def _get_client(self) -> Optional[Groq]:
        """Lazily create and return the shared Groq client if configured."""
        if not self._api_key or self._api_key in _PLACEHOLDER_KEYS:
            return None
        if self._client is None:
            self._client = Groq(
                api_key=self._api_key,
                timeout=cfg.GROQ_TIMEOUT,
            )
        return self._client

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
        Send *user_input* to Groq and return a clean text reply.

        The full message chain sent to the API is:
            [system] + [memory context] + [history…] + [user_input]
        """
        if not user_input or not user_input.strip():
            return ""

        client = self._get_client()
        if client is None:
            logger.error("GROQ_API_KEY is missing or unconfigured.")
            return "My Groq API key is not configured. Please add it to the environment file."

        user_input = user_input.strip()
        messages = self._build_messages(user_input)

        create_kwargs = {
            "model": self._model,
            "messages": messages,
            "temperature": cfg.LLM_TEMPERATURE,
            "top_p": cfg.LLM_TOP_P,
            "max_tokens": cfg.LLM_MAX_TOKENS,
            "stream": False,
        }
        effort = (cfg.LLM_REASONING_EFFORT or "").strip()
        if effort and ("gpt-oss" in self._model or "qwen" in self._model):
            create_kwargs["reasoning_effort"] = effort

        try:
            try:
                response = client.chat.completions.create(**create_kwargs)
            except APIError as exc:
                if "reasoning_effort" in create_kwargs and "reasoning_effort" in str(exc):
                    create_kwargs.pop("reasoning_effort", None)
                    response = client.chat.completions.create(**create_kwargs)
                else:
                    raise

            raw_reply = (response.choices[0].message.content or "") if response.choices else ""
            clean_reply = self._clean_for_voice(raw_reply)
            if not clean_reply:
                logger.warning("Groq returned empty content (finish_reason=%s).",
                               response.choices[0].finish_reason if response.choices else "unknown")
                return "I could not form a complete response. Please ask again."

            self._push_turn("user", user_input)
            self._push_turn("assistant", clean_reply)

            logger.debug("Groq reply (%d chars): %.80s...", len(clean_reply), clean_reply)
            return clean_reply

        except AuthenticationError as exc:
            logger.error("Groq authentication failed: %s", exc)
            return "My Groq API key was rejected. Please check the API key."

        except RateLimitError as exc:
            logger.warning("Groq rate limit reached: %s", exc)
            return "I am receiving too many requests right now. Please try again in a moment."

        except (APIConnectionError, APITimeoutError) as exc:
            logger.error("Cannot reach Groq API: %s", exc)
            return "Sorry, I cannot reach the Groq server right now. Please check the internet connection."

        except APIError as exc:
            logger.error("Groq API error: %s", exc)
            return "The A.I. service returned an error. Please check the model name and try again."

        except Exception as exc:
            logger.exception("Unexpected Groq error: %s", exc)
            return "I ran into an unexpected problem. Please try again."

    def ask_stream(self, user_input: str):
        """
        Yield reply tokens as they arrive from Groq (generator).
        """
        if not user_input or not user_input.strip():
            return

        client = self._get_client()
        if client is None:
            logger.error("GROQ_API_KEY is missing or unconfigured.")
            yield "My Groq API key is not configured."
            return

        user_input = user_input.strip()
        messages = self._build_messages(user_input)
        full_reply_parts: list[str] = []

        create_kwargs = {
            "model": self._model,
            "messages": messages,
            "temperature": cfg.LLM_TEMPERATURE,
            "top_p": cfg.LLM_TOP_P,
            "max_tokens": cfg.LLM_MAX_TOKENS,
            "stream": True,
        }
        effort = (cfg.LLM_REASONING_EFFORT or "").strip()
        if effort and ("gpt-oss" in self._model or "qwen" in self._model):
            create_kwargs["reasoning_effort"] = effort

        try:
            try:
                stream = client.chat.completions.create(**create_kwargs)
            except APIError as exc:
                if "reasoning_effort" in create_kwargs and "reasoning_effort" in str(exc):
                    create_kwargs.pop("reasoning_effort", None)
                    stream = client.chat.completions.create(**create_kwargs)
                else:
                    raise

            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    full_reply_parts.append(delta)
                    yield delta

            full_reply = self._clean_for_voice("".join(full_reply_parts))
            self._push_turn("user", user_input)
            self._push_turn("assistant", full_reply)

        except AuthenticationError as exc:
            logger.error("Groq authentication failed: %s", exc)
            yield "My Groq API key was rejected."

        except RateLimitError as exc:
            logger.warning("Groq rate limit reached: %s", exc)
            yield "Rate limit reached. Please try again shortly."

        except (APIConnectionError, APITimeoutError) as exc:
            logger.error("Groq stream network error: %s", exc)
            yield "Sorry, I cannot reach the Groq server right now."

        except Exception as exc:
            logger.exception("Unexpected Groq stream error: %s", exc)
            yield "I ran into an unexpected problem."

    # ─── History Management ──────────────────────────────────

    def clear_history(self) -> None:
        """Wipe conversation memory (start a fresh session)."""
        self._history.clear()
        logger.info("Conversation history cleared.")

    def _push_turn(self, role: str, content: str) -> None:
        """Append a message and trim history to the configured limit."""
        self._history.append({"role": role, "content": content})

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

        mem_context = memory.get_context_summary()
        if mem_context:
            messages.append({
                "role": "system",
                "content": f"Context from memory: {mem_context}",
            })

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
        # Fix pronunciation for SRIT (TTS tends to say it as a word)
        text = re.sub(r"\bSRIT\b", "S R I T", text, flags=re.IGNORECASE)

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
            f"<Brain provider='groq' model={self._model!r} "
            f"history={len(self._history) // 2} turns>"
        )
