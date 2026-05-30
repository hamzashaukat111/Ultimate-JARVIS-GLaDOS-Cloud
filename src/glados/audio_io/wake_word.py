"""Local wake-word detection using openWakeWord.

Provides a 100% free, fully local "hey jarvis" trigger that runs before the
Azure Voice Live stream is opened. The pre-trained ONNX model is downloaded
automatically on first use.
"""

from __future__ import annotations

from loguru import logger
import numpy as np
from numpy.typing import NDArray

WAKE_WORD_MODEL = "hey_jarvis"
# openWakeWord expects 16-bit, 16 kHz mono PCM frames in multiples of 80 ms
# (1280 samples). The Voice Live mic produces exactly 80 ms frames.
FRAME_SAMPLES = 1280


class OpenWakeWordDetector:
    """Streaming detector for the pre-trained "hey jarvis" wake word."""

    def __init__(self, threshold: float = 0.5, model_name: str = WAKE_WORD_MODEL) -> None:
        self.threshold = threshold
        self.model_name = model_name

        # Imported lazily so the dependency is only required when wake-word
        # gating is actually enabled.
        import openwakeword
        from openwakeword.model import Model

        try:
            openwakeword.utils.download_models(model_names=[model_name])
        except Exception as ex:  # noqa: BLE001
            # Fall back to downloading the full set if the targeted download is
            # unsupported by the installed version.
            logger.warning("openWakeWord: targeted model download failed ({}); downloading defaults.", ex)
            openwakeword.utils.download_models()

        self._model = Model(wakeword_models=[model_name], inference_framework="onnx")
        self._buffer = np.empty(0, dtype=np.int16)
        logger.success("openWakeWord: loaded '{}' model (threshold={}).", model_name, threshold)

    def process(self, frame: NDArray[np.int16]) -> bool:
        """Feed a chunk of int16 PCM audio; return True if the wake word fired.

        Accepts frames of any length and internally batches them into the
        1280-sample windows openWakeWord expects.
        """
        if frame.dtype != np.int16:
            frame = frame.astype(np.int16)

        self._buffer = np.concatenate([self._buffer, frame])

        detected = False
        while self._buffer.shape[0] >= FRAME_SAMPLES:
            window = self._buffer[:FRAME_SAMPLES]
            self._buffer = self._buffer[FRAME_SAMPLES:]
            scores = self._model.predict(window)
            score = self._best_score(scores)
            if score >= self.threshold:
                detected = True
        return detected

    def _best_score(self, scores: dict[str, float]) -> float:
        """Return the score for the configured wake word from a prediction dict."""
        if not scores:
            return 0.0
        # openWakeWord keys can be "hey_jarvis" or "hey jarvis"; match flexibly.
        for key, value in scores.items():
            normalized = key.lower().replace(" ", "_")
            if self.model_name.lower().replace(" ", "_") in normalized:
                return float(value)
        return float(max(scores.values()))

    def reset(self) -> None:
        """Reset internal audio buffer and model state between activations."""
        self._buffer = np.empty(0, dtype=np.int16)
        try:
            self._model.reset()
        except Exception:  # noqa: BLE001
            pass
