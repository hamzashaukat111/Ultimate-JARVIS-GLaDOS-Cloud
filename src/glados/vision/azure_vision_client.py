"""Azure OpenAI cloud vision client.

Encodes a camera frame to base64 JPEG and asks the Azure OpenAI chat
deployment to describe significant changes or human activity. Used as a
drop-in replacement for the local FastVLM ONNX model when
``use_azure_vision`` is enabled.
"""

from __future__ import annotations

import base64

import cv2
from loguru import logger
import numpy as np
from numpy.typing import NDArray
import requests

from ..utils.env import AzureOpenAISettings, azure_openai

DEFAULT_VISION_PROMPT = "Describe any significant changes or human activity. If nothing, reply NONE."


class AzureVisionClient:
    """Sends camera frames to Azure OpenAI for scene description."""

    def __init__(self, settings: AzureOpenAISettings | None = None, jpeg_quality: int = 80) -> None:
        self._settings = settings or azure_openai()
        self._jpeg_quality = jpeg_quality
        self._url = (
            f"{self._settings.endpoint}/openai/deployments/{self._settings.deployment}"
            f"/chat/completions?api-version={self._settings.api_version}"
        )
        self._headers = {
            "Content-Type": "application/json",
            "api-key": self._settings.api_key,
        }

    def _encode_frame(self, frame_bgr: NDArray[np.uint8]) -> str:
        """Encode a BGR frame to a base64 JPEG data URI."""
        ok, buffer = cv2.imencode(
            ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        )
        if not ok:
            raise ValueError("Failed to JPEG-encode frame for Azure vision request")
        b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    @staticmethod
    def _build_messages(prompt: str, image_data_uri: str) -> list[dict[str, object]]:
        """Build the user message in OpenAI multimodal chat format."""
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_uri},
                    },
                ],
            }
        ]

    @staticmethod
    def _build_payload(messages: list[dict[str, object]], max_completion_tokens: int) -> dict[str, object]:
        """Build a chat-completions body compatible with gpt-chat-latest on Azure.

        Newer Azure chat deployments reject ``max_tokens`` (use
        ``max_completion_tokens``) and reject non-default ``temperature``.
        The image block itself follows the standard OpenAI vision shape.
        """
        return {
            "messages": messages,
            "max_completion_tokens": max(1, max_completion_tokens),
        }

    def describe(
        self,
        frame_bgr: NDArray[np.uint8],
        prompt: str = DEFAULT_VISION_PROMPT,
        max_tokens: int = 256,
        timeout: float = 30.0,
    ) -> str | None:
        """Return Azure's description of the frame, or None on failure.

        Args:
            max_tokens: Mapped to ``max_completion_tokens`` in the API body
                (kept as ``max_tokens`` here for callers using VisionConfig).
        """
        try:
            data_uri = self._encode_frame(frame_bgr)
        except ValueError as ex:
            logger.error("Azure vision: {}", ex)
            return None

        messages = self._build_messages(prompt, data_uri)
        payload = self._build_payload(messages, max_completion_tokens=max_tokens)

        try:
            response = requests.post(self._url, headers=self._headers, json=payload, timeout=timeout)
            if response.status_code >= 400:
                logger.error(
                    "Azure vision HTTP {}: {}",
                    response.status_code,
                    response.text.strip()[:800],
                )
                return None
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            if isinstance(content, list):
                # Some deployments return content as a list of parts.
                content = " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            return content.strip() if content else None
        except requests.RequestException as ex:
            logger.error("Azure vision request failed: {}", ex)
            return None
        except (KeyError, ValueError, IndexError) as ex:
            logger.error("Azure vision response parsing failed: {}", ex)
            return None
