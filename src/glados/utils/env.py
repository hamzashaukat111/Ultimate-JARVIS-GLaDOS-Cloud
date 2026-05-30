"""Environment variable loading for cloud (Azure) integration.

Loads variables from a project-level ``.env`` file and exposes typed getters
for the Azure OpenAI / Voice Live credentials and the user persona settings.
The application historically used YAML-only configuration, so this module is
the single place where ``.env`` is read.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading

from dotenv import load_dotenv
from loguru import logger

from .resources import get_package_root

_LOAD_LOCK = threading.Lock()
_LOADED = False


def load_environment() -> None:
    """Load the project ``.env`` file into ``os.environ`` exactly once.

    Safe to call multiple times and from multiple entry points (CLI start,
    TUI, ``__main__``). Existing environment variables are not overridden.
    """
    global _LOADED
    with _LOAD_LOCK:
        if _LOADED:
            return
        env_path = get_package_root() / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
            logger.info("Loaded environment variables from {}", env_path)
        else:
            # Still allow process-level env vars to be used.
            load_dotenv(override=False)
            logger.debug("No .env file found at {}; relying on process environment.", env_path)
        _LOADED = True


@dataclass(frozen=True)
class AzureOpenAISettings:
    """Credentials for the Azure OpenAI chat/vision deployment."""

    endpoint: str
    api_key: str
    deployment: str
    api_version: str


@dataclass(frozen=True)
class AzureVoiceLiveSettings:
    """Credentials for the Azure Voice Live (realtime) deployment."""

    endpoint: str
    api_key: str
    deployment: str
    api_version: str


@dataclass(frozen=True)
class UserPersona:
    """Personalization context read from the environment."""

    name: str | None
    context: str | None


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Required environment variable '{name}' is not set. "
            "Add it to your .env file (see .env at the project root)."
        )
    return value.strip()


def azure_openai(api_version: str = "2024-10-21") -> AzureOpenAISettings:
    """Return Azure OpenAI settings for the chat/vision deployment."""
    load_environment()
    return AzureOpenAISettings(
        endpoint=_require("AZURE_OPENAI_ENDPOINT").rstrip("/"),
        api_key=_require("AZURE_OPENAI_API_KEY"),
        deployment=_require("AZURE_OPENAI_DEPLOYMENT"),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", api_version).strip(),
    )


def azure_voice_live(api_version: str = "2025-10-01") -> AzureVoiceLiveSettings:
    """Return Azure Voice Live settings for the realtime deployment."""
    load_environment()
    return AzureVoiceLiveSettings(
        endpoint=_require("AZURE_VOICE_LIVE_ENDPOINT").rstrip("/"),
        api_key=_require("AZURE_VOICE_LIVE_API_KEY"),
        deployment=_require("AZURE_VOICE_LIVE_DEPLOYMENT"),
        api_version=os.environ.get("AZURE_VOICE_LIVE_API_VERSION", api_version).strip(),
    )


def user_persona() -> UserPersona:
    """Return the user's name and context for dynamic persona injection."""
    load_environment()
    name = os.environ.get("USER_NAME")
    context = os.environ.get("USER_CONTEXT")
    return UserPersona(
        name=name.strip() if name else None,
        context=context.strip() if context else None,
    )
