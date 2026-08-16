"""
Ascon — State Manager
========================
Thread-safe finite-state machine that controls the assistant's
lifecycle.  All other modules (audio, LLM, TTS, hardware) query
and react to state changes through this single authority.

Architecture
------------
          INITIALIZING
        (load Whisper, Piper, LLM, Memory)
                │
                ▼
      ┌──────► IDLE ◄──────────┐
      │         │               │
      │    wake word            │
      │         ▼               │
      │     LISTENING           │
      │         │               │
      │   speech finished       │
      │         │               │
      │   [LLM processing]      │
      │   (internal, no state)  │
      │         │               │
      │         ▼               │
      │     SPEAKING ───────────┘
      │          finished
      │
      │      ERROR ─────► IDLE
      └──── (recovery)

      Any state ──► SHUTDOWN

Observers
---------
Any module can register a callback via ``on_change(callback)``.
Callbacks receive ``(old_state, new_state)`` and are invoked
**synchronously** inside the lock — keep them fast.  For heavy
work (LED animation, LCD refresh) dispatch to a thread/queue
inside your callback.

Thread Safety
-------------
All public methods acquire a ``threading.Lock`` so the state
machine is safe to use from concurrent audio-capture, UI, and
hardware threads.

Usage:
    from core.state import State, state_mgr

    state_mgr.on_change(lambda old, new: print(f"{old} → {new}"))
    state_mgr.transition(State.IDLE)
    state_mgr.transition(State.LISTENING)
    print(state_mgr.current)          # State.LISTENING
    print(state_mgr.is_listening)     # True
"""

from __future__ import annotations

import enum
import logging
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════
#  STATE  ENUM
# ═════════════════════════════════════════════════════════════

class State(enum.Enum):
    """All possible states in the Ascon lifecycle."""

    INITIALIZING = "initializing"
    IDLE         = "idle"
    LISTENING    = "listening"
    SPEAKING     = "speaking"
    ERROR        = "error"
    SHUTDOWN     = "shutdown"

    def __str__(self) -> str:          # noqa: D105
        return self.value


# ═════════════════════════════════════════════════════════════
#  TRANSITION  TABLE
# ═════════════════════════════════════════════════════════════
# Maps each state to the set of states it may transition to.
# Edit this dict to add new states or transitions.

_TRANSITIONS: dict[State, frozenset[State]] = {
    State.INITIALIZING: frozenset({State.IDLE, State.ERROR, State.SHUTDOWN}),
    State.IDLE:         frozenset({State.LISTENING, State.SHUTDOWN, State.ERROR}),
    State.LISTENING:    frozenset({State.SPEAKING, State.IDLE, State.ERROR, State.SHUTDOWN}),
    State.SPEAKING:     frozenset({State.IDLE, State.ERROR, State.SHUTDOWN}),
    State.ERROR:        frozenset({State.IDLE, State.SHUTDOWN}),
    State.SHUTDOWN:     frozenset(),  # terminal — no outgoing edges
}

# Type alias for observer callbacks
StateCallback = Callable[[State, State], None]


# ═════════════════════════════════════════════════════════════
#  STATE  MANAGER
# ═════════════════════════════════════════════════════════════

class StateManager:
    """
    Thread-safe finite-state machine for the Ascon assistant.

    Parameters
    ----------
    initial : State
        The state the manager starts in (default: ``INITIALIZING``).

    Public API
    ----------
    current              – read the current state
    transition(target)   – move to a new state (validates first)
    on_change(cb)        – register an observer callback
    remove_listener(cb)  – unregister a callback
    reset()              – force back to INITIALIZING
    is_*                 – convenience boolean properties
    """

    def __init__(self, initial: State = State.INITIALIZING) -> None:
        self._state: State = initial
        self._lock = threading.Lock()
        self._listeners: list[StateCallback] = []
        logger.info("StateManager created  initial_state=%s", self._state)

    # ── Read ─────────────────────────────────────────────────

    @property
    def current(self) -> State:
        """Return the current state (thread-safe read)."""
        with self._lock:
            return self._state

    # ── Transition ───────────────────────────────────────────

    def transition(self, target: State) -> None:
        """
        Move to *target* state.

        Raises
        ------
        InvalidTransition
            If the transition is not allowed by the transition table.
        """
        with self._lock:
            old = self._state

            if target == old:
                logger.debug("State unchanged: %s", old)
                return

            allowed = _TRANSITIONS.get(old, frozenset())
            if target not in allowed:
                msg = (
                    f"Invalid transition: {old.value} -> {target.value}  "
                    f"(allowed: {', '.join(s.value for s in allowed) or 'none'})"
                )
                logger.error(msg)
                raise InvalidTransition(msg)

            self._state = target
            logger.info("State: %s -> %s", old.value, target.value)

            # Notify observers inside the lock so they see a
            # consistent snapshot.  Callbacks must be fast.
            for cb in self._listeners:
                try:
                    cb(old, target)
                except Exception:
                    logger.exception(
                        "Observer %r raised during %s -> %s",
                        cb, old.value, target.value,
                    )

    def force(self, target: State) -> None:
        """
        Set state unconditionally, bypassing the transition table.

        Use only for emergency recovery or testing.
        """
        with self._lock:
            old = self._state
            self._state = target
            logger.warning("State FORCED: %s -> %s", old.value, target.value)
            for cb in self._listeners:
                try:
                    cb(old, target)
                except Exception:
                    logger.exception("Observer error during forced transition")

    # ── Observer Pattern ─────────────────────────────────────

    def on_change(self, callback: StateCallback) -> None:
        """Register a callback ``(old_state, new_state) -> None``."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)
                logger.debug("Observer registered: %r", callback)

    def remove_listener(self, callback: StateCallback) -> None:
        """Unregister a previously registered callback."""
        with self._lock:
            try:
                self._listeners.remove(callback)
                logger.debug("Observer removed: %r", callback)
            except ValueError:
                pass

    # ── Reset ────────────────────────────────────────────────

    def reset(self) -> None:
        """Force the state back to ``INITIALIZING`` (for restarts)."""
        self.force(State.INITIALIZING)

    # ── Convenience Checks ───────────────────────────────────

    @property
    def is_initializing(self) -> bool:
        return self.current is State.INITIALIZING

    @property
    def is_idle(self) -> bool:
        return self.current is State.IDLE

    @property
    def is_listening(self) -> bool:
        return self.current is State.LISTENING

    @property
    def is_speaking(self) -> bool:
        return self.current is State.SPEAKING

    @property
    def is_error(self) -> bool:
        return self.current is State.ERROR

    @property
    def is_shutdown(self) -> bool:
        return self.current is State.SHUTDOWN

    @property
    def is_busy(self) -> bool:
        """True when the assistant is in a non-interruptible phase."""
        return self.current in (State.LISTENING, State.SPEAKING)

    @property
    def is_ready(self) -> bool:
        """True when the assistant can accept a new interaction."""
        return self.current is State.IDLE

    # ── Dunder ───────────────────────────────────────────────

    def __repr__(self) -> str:
        return f"<StateManager state={self.current.value}>"


# ═════════════════════════════════════════════════════════════
#  CUSTOM  EXCEPTION
# ═════════════════════════════════════════════════════════════

class InvalidTransition(Exception):
    """Raised when a state transition violates the transition table."""


# ═════════════════════════════════════════════════════════════
#  MODULE-LEVEL  SINGLETON
# ═════════════════════════════════════════════════════════════
# Import once, use everywhere:
#     from core.state import state_mgr, State

state_mgr = StateManager()
