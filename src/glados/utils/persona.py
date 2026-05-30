"""Dynamic persona injection.

Builds a situational-awareness preamble (user name, user context, current
local date/time) that is prepended to the assistant's system prompt for both
the local LLM path and the Azure Voice Live session instructions.
"""

from __future__ import annotations

from datetime import datetime

from .env import user_persona


def build_situational_preamble() -> str | None:
    """Return a system-prompt prefix with user and time awareness.

    Returns None if there is nothing meaningful to inject (no user info), so
    callers can skip adding an empty system message.
    """
    persona = user_persona()
    now = datetime.now().astimezone()
    now_str = now.strftime("%A, %B %d, %Y at %I:%M %p %Z").strip()

    lines: list[str] = []
    if persona.name:
        lines.append(f"You are currently assisting {persona.name}.")
    if persona.context:
        lines.append(f"User context: {persona.context}")
    lines.append(f"The current date and time is {now_str}.")
    lines.append("Use this situational awareness to tailor your responses appropriately.")

    return " ".join(lines)
