"""
Ascon — Memory Module  (v2 · JSON Backend)
=============================================
Persistent memory system for the Ascon voice assistant.

Version 2 implements a JSON-file-backed memory that persists
system and campus data across reboots while keeping user-level
and conversation data session-only (cleared on every startup).

Architecture
------------
    ┌──────────────────────────────────────┐
    │           MemoryManager (base)       │
    │  initialize · shutdown               │
    │  remember · recall · forget          │
    │  save_memory · load_memory           │
    │  clear_memory                        │
    ├──────────────────────────────────────┤
    │  v2: JsonMemory  (this file)         │  ← current
    │  v3: SqliteMemory (future)           │
    │  v4: VectorMemory (future)           │
    └──────────────────────────────────────┘

Categories
----------
    "system"        – persists across reboots (boot count, etc.)
    "campus"        – persists across reboots (runtime campus data)
    "user"          – session-only (names, preferences — cleared on boot)
    "conversation"  – session-only (current session context)
    "general"       – session-only (catch-all)

Usage:
    from core.memory import memory

    memory.initialize()
    memory.remember("user_name", "Shajin", category="user")
    name = memory.recall("user_name", category="user")
    memory.shutdown()

Thread Safety:
    All public methods acquire a threading.Lock.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Categories that survive a reboot
_PERSISTENT_CATEGORIES = frozenset({"system", "campus"})

# Categories that are wiped on every startup
_SESSION_CATEGORIES = frozenset({"user", "conversation", "general"})


class MemoryManager:
    """
    Base memory interface for Ascon.

    Subclass this to implement a concrete backend.  The rest of the
    application always calls the same API regardless of which
    backend is active.

    Lifecycle
    ---------
    1. ``initialize()``   – called once at startup
    2. ``load_memory()``  – restore previous session (if any)
    3. ``remember / recall / forget``  – runtime operations
    4. ``save_memory()``  – persist before shutdown
    5. ``shutdown()``     – release resources
    """

    def initialize(self) -> None:
        logger.info("Memory: initialised (base — no backend).")

    def shutdown(self) -> None:
        logger.info("Memory: shut down (base).")

    def load_memory(self) -> bool:
        return False

    def save_memory(self) -> bool:
        return False

    def remember(self, key: str, value: Any, *, category: str = "general") -> None:
        pass

    def recall(self, key: str, *, category: str = "general",
               default: Optional[Any] = None) -> Optional[Any]:
        return default

    def forget(self, key: str, *, category: str = "general") -> bool:
        return False

    def clear_memory(self, *, category: Optional[str] = None) -> None:
        pass

    def has(self, key: str, *, category: str = "general") -> bool:
        return False

    def categories(self) -> list[str]:
        return []

    def summary(self) -> dict[str, int]:
        return {}

    def get_context_summary(self) -> str:
        """Return a short text summary of relevant memories for LLM context."""
        return ""

    def __repr__(self) -> str:
        return "<MemoryManager backend=none>"

    def __bool__(self) -> bool:
        return False


class JsonMemory(MemoryManager):
    """
    JSON-file-backed memory for Ascon.

    Stores data as ``{category: {key: value, ...}, ...}`` in a
    single JSON file.  Persistent categories (system, campus)
    survive reboots; session categories (user, conversation,
    general) are cleared on every ``initialize()`` call.

    Thread-safe: every public method acquires ``self._lock``.
    """

    def __init__(self, filepath: Optional[Path] = None) -> None:
        self._filepath: Optional[Path] = filepath  # resolved in initialize()
        self._data: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._initialised = False

    # ── Lifecycle ────────────────────────────────────────────

    def initialize(self) -> None:
        """
        Load persistent data from disk and clear session categories.
        """
        if self._filepath is None:
            # Lazy import to avoid circular dependency at module load
            from config import cfg
            self._filepath = cfg.MEMORY_FILE

        with self._lock:
            # Load existing data from disk (if any)
            self._load_from_disk()

            # Clear session-only categories (user names, conversation, etc.)
            for cat in _SESSION_CATEGORIES:
                if cat in self._data:
                    count = len(self._data[cat])
                    if count > 0:
                        logger.info(
                            "Memory: cleared %d session entries from '%s'.",
                            count, cat,
                        )
                    self._data[cat] = {}

            # Ensure all category buckets exist
            for cat in _PERSISTENT_CATEGORIES | _SESSION_CATEGORIES:
                self._data.setdefault(cat, {})

            # Track boot count
            boots = self._data["system"].get("boot_count", 0) + 1
            self._data["system"]["boot_count"] = boots

            self._save_to_disk()
            self._initialised = True

        logger.info(
            "Memory: initialised (JsonMemory, boot #%d, file=%s).",
            self._data["system"].get("boot_count", 0),
            self._filepath,
        )

    def shutdown(self) -> None:
        """Save and release."""
        with self._lock:
            self._save_to_disk()
            self._initialised = False
        logger.info("Memory: shut down (JsonMemory).")

    # ── Persistence ──────────────────────────────────────────

    def load_memory(self) -> bool:
        with self._lock:
            return self._load_from_disk()

    def save_memory(self) -> bool:
        with self._lock:
            return self._save_to_disk()

    def _load_from_disk(self) -> bool:
        """Load JSON file into self._data.  Returns True on success."""
        if self._filepath is None or not self._filepath.exists():
            logger.debug("Memory: no file to load from.")
            return False
        try:
            raw = self._filepath.read_text(encoding="utf-8")
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                self._data = loaded
                logger.info(
                    "Memory: loaded %d categories from disk.",
                    len(self._data),
                )
                return True
            else:
                logger.warning("Memory: file contents not a dict, ignoring.")
                return False
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Memory: failed to load file: %s", exc)
            return False

    def _save_to_disk(self) -> bool:
        """Write self._data to JSON file.  Returns True on success."""
        if self._filepath is None:
            return False
        try:
            # Only persist the persistent categories
            persistent_data: dict[str, dict[str, Any]] = {}
            for cat in _PERSISTENT_CATEGORIES:
                if cat in self._data and self._data[cat]:
                    persistent_data[cat] = self._data[cat]

            self._filepath.parent.mkdir(parents=True, exist_ok=True)
            self._filepath.write_text(
                json.dumps(persistent_data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return True
        except OSError as exc:
            logger.error("Memory: failed to save: %s", exc)
            return False

    # ── Runtime Operations ───────────────────────────────────

    def remember(self, key: str, value: Any, *, category: str = "general") -> None:
        """Store a value under key in the given category."""
        with self._lock:
            self._data.setdefault(category, {})[key] = value
            logger.debug("Memory: stored '%s' in '%s'.", key, category)
            # Auto-save if it's a persistent category
            if category in _PERSISTENT_CATEGORIES:
                self._save_to_disk()

    def recall(
        self,
        key: str,
        *,
        category: str = "general",
        default: Optional[Any] = None,
    ) -> Optional[Any]:
        """Retrieve a value by key and category."""
        with self._lock:
            return self._data.get(category, {}).get(key, default)

    def forget(self, key: str, *, category: str = "general") -> bool:
        """Remove a specific key from a category."""
        with self._lock:
            bucket = self._data.get(category, {})
            if key in bucket:
                del bucket[key]
                logger.debug("Memory: forgot '%s' from '%s'.", key, category)
                if category in _PERSISTENT_CATEGORIES:
                    self._save_to_disk()
                return True
            return False

    def clear_memory(self, *, category: Optional[str] = None) -> None:
        """Clear all memories, or just one category."""
        with self._lock:
            if category:
                self._data[category] = {}
                logger.info("Memory: cleared category '%s'.", category)
            else:
                self._data = {cat: {} for cat in
                              _PERSISTENT_CATEGORIES | _SESSION_CATEGORIES}
                logger.info("Memory: all categories cleared.")
            self._save_to_disk()

    # ── Query Helpers ────────────────────────────────────────

    def has(self, key: str, *, category: str = "general") -> bool:
        with self._lock:
            return key in self._data.get(category, {})

    def categories(self) -> list[str]:
        with self._lock:
            return [c for c, d in self._data.items() if d]

    def summary(self) -> dict[str, int]:
        with self._lock:
            return {c: len(d) for c, d in self._data.items() if d}

    # ── Context for LLM ─────────────────────────────────────

    def get_context_summary(self) -> str:
        """
        Build a short plain-text summary of relevant memories
        that can be injected into the LLM prompt.

        Only includes non-empty, user-relevant data.  System
        internals (boot_count, etc.) are excluded.
        """
        with self._lock:
            parts: list[str] = []

            # User context
            user_data = self._data.get("user", {})
            if user_data:
                for k, v in user_data.items():
                    parts.append(f"The user's {k.replace('_', ' ')} is {v}.")

            # Conversation context
            conv_data = self._data.get("conversation", {})
            if conv_data.get("last_topic"):
                parts.append(
                    f"The last topic discussed was: {conv_data['last_topic']}."
                )

            # Campus runtime data
            campus_data = self._data.get("campus", {})
            if campus_data:
                for k, v in campus_data.items():
                    parts.append(f"{k.replace('_', ' ').title()}: {v}.")

            return " ".join(parts) if parts else ""

    # ── Dunder ───────────────────────────────────────────────

    def __repr__(self) -> str:
        total = sum(len(d) for d in self._data.values())
        return f"<JsonMemory entries={total} file={self._filepath}>"

    def __bool__(self) -> bool:
        """True when the backend is initialised and has data."""
        return self._initialised


# ═════════════════════════════════════════════════════════════
#  MODULE-LEVEL  SINGLETON
# ═════════════════════════════════════════════════════════════
# Import once, use everywhere:
#     from core.memory import memory

memory = JsonMemory()
