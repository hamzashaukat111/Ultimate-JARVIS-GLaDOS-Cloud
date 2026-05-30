"""Configuration model for the Azure Voice Live (realtime) audio pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field


class VoiceLiveConfig(BaseModel):
    """Settings for the Azure Voice Live speech-to-speech WebSocket client.

    Credentials (endpoint, key, deployment) come from the environment via
    ``glados.utils.env.azure_voice_live``; this model holds the non-secret
    behavioral settings that are safe to keep in ``glados_config.yaml``.
    """

    voice: str = Field(
        default="alloy",
        description="Realtime output voice (e.g. 'alloy' or 'echo').",
    )
    realtime_path: str = Field(
        default="/openai/v1/realtime",
        description="WebSocket path for the Azure OpenAI Realtime GA endpoint (uses ?model=, no api-version).",
    )
    api_version: str | None = Field(
        default=None,
        description=(
            "Reference only. The Azure OpenAI Realtime GA endpoint does not accept an api-version "
            "query parameter, so this is intentionally not appended to the realtime URL."
        ),
    )
    input_sample_rate: int = Field(
        default=24000,
        gt=0,
        description="Microphone capture sample rate (PCM16) sent to Azure. GA realtime requires >= 24000.",
    )
    output_sample_rate: int = Field(
        default=24000,
        gt=0,
        description="Playback sample rate (PCM16) for response.audio.delta bytes.",
    )
    vad_type: str = Field(
        default="server_vad",
        description="Turn-detection type for the GA realtime endpoint: 'server_vad', 'semantic_vad', or 'none'.",
    )
    vad_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Turn-detection sensitivity threshold.",
    )
    prefix_padding_ms: int = Field(
        default=300,
        ge=0,
        description="Audio padding before detected speech (ms).",
    )
    silence_duration_ms: int = Field(
        default=500,
        ge=0,
        description="Trailing silence required to mark end of a user turn (ms).",
    )
    inactivity_timeout_s: float = Field(
        default=30.0,
        gt=0.0,
        description="Seconds of no turns before returning to wake-word idle (when gating is on).",
    )
