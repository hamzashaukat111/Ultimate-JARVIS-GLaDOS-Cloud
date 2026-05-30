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
        default="/openai/realtime",
        description="WebSocket path appended to the Voice Live endpoint host.",
    )
    api_version: str | None = Field(
        default=None,
        description="Override the Voice Live api-version. Defaults to the env loader value if None.",
    )
    input_sample_rate: int = Field(
        default=16000,
        gt=0,
        description="Microphone capture sample rate (PCM16) sent to Azure.",
    )
    output_sample_rate: int = Field(
        default=24000,
        gt=0,
        description="Playback sample rate (PCM16) for response.audio.delta bytes.",
    )
    vad_type: str = Field(
        default="azure_semantic_vad",
        description="Turn-detection type for semantic VAD.",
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
