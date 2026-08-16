"""
Ascon — Hardware Display Abstraction
=======================================
Placeholder for future LCD/LED hardware integration on Raspberry Pi.
On Windows, this module acts as a no-op / logger.
"""

from __future__ import annotations

import logging

from core.state import State, state_mgr

logger = logging.getLogger(__name__)


class DisplayManager:
    """
    Manages the physical display (e.g. 16x2 I2C LCD on Raspberry Pi).
    Currently implemented as a stub for Windows development.
    """

    def __init__(self) -> None:
        self._setup_hardware()
        # Register to automatically update display on state changes
        state_mgr.on_change(self._on_state_change)
        logger.info("DisplayManager initialised (Stub Mode).")

    def _setup_hardware(self) -> None:
        """Initialize physical LCD wiring here in future."""
        pass

    def _on_state_change(self, old_state: State, new_state: State) -> None:
        """React to state transitions and update the display."""
        # This keeps the display in sync automatically
        self.show_text(f"State: {new_state.value.upper()}")

    def show_text(self, text: str) -> None:
        """
        Display text on the LCD.
        """
        # In a real Pi deployment, this would write to the I2C bus.
        # For now, it's just a debug log so we can see it working.
        logger.debug("[LCD] %s", text)

    def clear(self) -> None:
        """Clear the display."""
        logger.debug("[LCD] (cleared)")


# Singleton instance
display = DisplayManager()
