"""Azure Voice Live (realtime) speech-to-speech client.

When ``use_voice_live`` is enabled, this threaded client replaces the local
Whisper(Parakeet)/Kokoro audio pipeline. It streams microphone audio to the
Azure realtime WebSocket and plays back only the model's audio deltas, while
logging transcripts to the shared ``ConversationStore`` so the autonomy loop
and LLM context stay aware of the spoken conversation.

Gen-2 ``gpt-realtime-2`` emits structured response phases (commentary ->
preamble -> final answer). The event router below is deliberately strict: it
ONLY forwards ``response.audio.delta`` bytes to the speaker and treats every
other event type (transcripts, reasoning text, content-part/output-item
markers, unknown types) as non-audio.
"""

from __future__ import annotations

import asyncio
import base64
import json
import queue
import threading
import time
from typing import Any

from loguru import logger
import numpy as np
import sounddevice as sd
import websockets

from ..observability import ObservabilityBus, trim_message
from ..utils.env import AzureVoiceLiveSettings
from .conversation_store import ConversationStore
from .voice_live_config import VoiceLiveConfig


class VoiceLiveClient:
    """Full-duplex Azure Voice Live client running in its own thread."""

    def __init__(
        self,
        settings: AzureVoiceLiveSettings,
        config: VoiceLiveConfig,
        instructions: str,
        shutdown_event: threading.Event,
        currently_speaking_event: threading.Event,
        processing_active_event: threading.Event,
        conversation_store: ConversationStore,
        tts_queue: queue.Queue[str] | None = None,
        wake_word_detector: Any | None = None,
        observability_bus: ObservabilityBus | None = None,
    ) -> None:
        self._settings = settings
        self._config = config
        self._instructions = instructions
        self.shutdown_event = shutdown_event
        self.currently_speaking_event = currently_speaking_event
        self.processing_active_event = processing_active_event
        self._conversation_store = conversation_store
        self._tts_queue = tts_queue
        self._wake_word_detector = wake_word_detector
        self._observability_bus = observability_bus

        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws: Any = None

        # Output playback buffer (raw int16 PCM bytes) protected by a lock.
        self._playback_buffer = bytearray()
        self._playback_lock = threading.Lock()
        self._output_stream: sd.RawOutputStream | None = None

        # Mic -> websocket bridge (asyncio queue filled from the sd callback).
        self._mic_queue: asyncio.Queue[bytes] | None = None

        # Wake-word gating state: when a detector is present we start "idle"
        # and only forward mic audio to Azure after the trigger fires.
        self._gating_enabled = wake_word_detector is not None
        self._active = not self._gating_enabled
        self._last_turn_ts = time.time()

        # Tracking for interruption / truncation.
        self._current_item_id: str | None = None
        self._played_samples = 0  # samples played for the current assistant item

    # ------------------------------------------------------------------ #
    # Thread entry point
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        """Thread target: run the asyncio event loop until shutdown."""
        logger.info("VoiceLiveClient thread started.")
        try:
            asyncio.run(self._main())
        except Exception as ex:  # noqa: BLE001 - top-level guard for the thread
            logger.exception("VoiceLiveClient terminated with error: {}", ex)
        finally:
            self._close_output_stream()
            logger.info("VoiceLiveClient thread finished.")

    # ------------------------------------------------------------------ #
    # Connection
    # ------------------------------------------------------------------ #
    def _build_url(self) -> str:
        """Construct the Azure OpenAI Realtime (GA) WebSocket URL.

        The verified working format for ``gpt-realtime-2`` deployed on the
        Azure OpenAI resource is the GA realtime endpoint::

            wss://<resource>.openai.azure.com/openai/v1/realtime?model=<deployment>

        Two things are critical and were confirmed against the live endpoint:

        * The query parameter is ``model`` (the deployment name), NOT
          ``deployment`` (the older preview convention).
        * The GA realtime endpoint does **not** accept an ``api-version``
          query parameter -- including one returns HTTP 404. The value loaded
          from ``AZURE_VOICE_LIVE_API_VERSION`` is therefore intentionally not
          appended to the URL.
        """
        # Safe https -> wss conversion: replace only the leading scheme so a
        # literal "https" elsewhere in the string is never touched.
        host = self._settings.endpoint.rstrip("/")
        if host.startswith("https://"):
            scheme_host = "wss://" + host[len("https://"):]
        elif host.startswith("http://"):
            scheme_host = "ws://" + host[len("http://"):]
        else:
            scheme_host = host

        # Collapse the path to exactly one leading slash and no trailing slash
        # so joining with the host can never produce a double slash.
        path = "/" + self._config.realtime_path.strip().strip("/")

        return f"{scheme_host}{path}?model={self._settings.deployment}"

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._mic_queue = asyncio.Queue(maxsize=200)
        url = self._build_url()
        headers = {"api-key": self._settings.api_key}

        logger.info("VoiceLive: connecting to {}", url.split("?")[0])
        try:
            async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
                self._ws = ws
                logger.success("VoiceLive: WebSocket connected.")
                await self._send_session_update()
                self._open_output_stream()

                with self._open_input_stream():
                    await asyncio.gather(
                        self._mic_sender(),
                        self._event_receiver(),
                        self._autonomy_speaker(),
                        self._shutdown_watcher(),
                    )
        except asyncio.CancelledError:
            pass
        except Exception as ex:  # noqa: BLE001
            logger.exception("VoiceLive: connection error: {}", ex)

    def _normalized_vad_type(self) -> str:
        """Return a GA-valid turn_detection type.

        The Azure OpenAI Realtime GA endpoint only accepts ``server_vad``,
        ``semantic_vad`` or ``none``. The Voice Live-only ``azure_semantic_vad``
        is mapped to ``server_vad`` (whose threshold/padding/silence parameters
        line up with the config fields).
        """
        vad = (self._config.vad_type or "server_vad").strip()
        if vad in {"azure_semantic_vad", ""}:
            return "server_vad"
        return vad

    async def _send_session_update(self) -> None:
        # GA realtime schema: session.type is required, output is controlled by
        # ``output_modalities``, and all audio settings are nested under
        # ``audio.input`` / ``audio.output`` (the old flat
        # input_audio_format/output_audio_format/voice/turn_detection keys and
        # the top-level ``modalities`` key are no longer valid).
        session: dict[str, Any] = {
            "type": "realtime",
            "instructions": self._instructions,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self._config.input_sample_rate},
                    "transcription": {"model": "whisper-1"},
                    "turn_detection": {
                        "type": self._normalized_vad_type(),
                        "threshold": self._config.vad_threshold,
                        "prefix_padding_ms": self._config.prefix_padding_ms,
                        "silence_duration_ms": self._config.silence_duration_ms,
                        "create_response": True,
                    },
                },
                "output": {
                    "voice": self._config.voice,
                    "format": {"type": "audio/pcm", "rate": self._config.output_sample_rate},
                },
            },
        }
        await self._send_event({"type": "session.update", "session": session})
        logger.info(
            "VoiceLive: session.update sent (voice={}, vad={}).",
            self._config.voice,
            self._normalized_vad_type(),
        )

    async def _send_event(self, event: dict[str, Any]) -> None:
        if self._ws is None:
            return
        try:
            await self._ws.send(json.dumps(event))
        except Exception as ex:  # noqa: BLE001
            logger.warning("VoiceLive: failed to send event {}: {}", event.get("type"), ex)

    # ------------------------------------------------------------------ #
    # Microphone input
    # ------------------------------------------------------------------ #
    def _open_input_stream(self) -> sd.RawInputStream:
        blocksize = int(self._config.input_sample_rate * 0.08)  # 80 ms frames

        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:  # noqa: ANN401
            if status:
                logger.debug("VoiceLive mic status: {}", status)
            data = bytes(indata)
            loop = self._loop
            mic_queue = self._mic_queue
            if loop is None or mic_queue is None:
                return
            try:
                loop.call_soon_threadsafe(self._enqueue_mic, data)
            except RuntimeError:
                pass

        stream = sd.RawInputStream(
            samplerate=self._config.input_sample_rate,
            channels=1,
            dtype="int16",
            blocksize=blocksize,
            callback=callback,
        )
        stream.start()
        logger.success("VoiceLive: microphone stream started ({} Hz).", self._config.input_sample_rate)
        return stream

    def _enqueue_mic(self, data: bytes) -> None:
        if self._mic_queue is None:
            return
        try:
            self._mic_queue.put_nowait(data)
        except asyncio.QueueFull:
            # Drop oldest to keep latency bounded.
            try:
                self._mic_queue.get_nowait()
                self._mic_queue.put_nowait(data)
            except asyncio.QueueEmpty:
                pass

    async def _mic_sender(self) -> None:
        assert self._mic_queue is not None
        while not self.shutdown_event.is_set():
            try:
                data = await asyncio.wait_for(self._mic_queue.get(), timeout=0.25)
            except TimeoutError:
                self._maybe_return_to_idle()
                continue

            if self._gating_enabled and not self._active:
                if self._detect_wake_word(data):
                    logger.success("VoiceLive: wake word detected, activating Azure stream.")
                    self._active = True
                    self._last_turn_ts = time.time()
                else:
                    continue

            b64 = base64.b64encode(data).decode("ascii")
            await self._send_event({"type": "input_audio_buffer.append", "audio": b64})

    def _detect_wake_word(self, data: bytes) -> bool:
        if self._wake_word_detector is None:
            return True
        try:
            frame = np.frombuffer(data, dtype=np.int16)
            # openWakeWord requires 16 kHz audio, but the mic now captures at
            # >= 24 kHz for Azure. Downsample only the gating path.
            if self._config.input_sample_rate != 16000:
                frame = self._resample_int16(frame, self._config.input_sample_rate, 16000)
            return bool(self._wake_word_detector.process(frame))
        except Exception as ex:  # noqa: BLE001
            logger.warning("VoiceLive: wake-word detection error: {}", ex)
            return False

    @staticmethod
    def _resample_int16(frame: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
        """Linear-interpolation resample of int16 PCM (adequate for wake-word gating)."""
        if src_rate == dst_rate or frame.size == 0:
            return frame
        n_out = int(round(frame.size * dst_rate / src_rate))
        if n_out <= 0:
            return frame[:0]
        x_old = np.linspace(0.0, 1.0, num=frame.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        resampled = np.interp(x_new, x_old, frame.astype(np.float32))
        return resampled.astype(np.int16)

    def _maybe_return_to_idle(self) -> None:
        if not self._gating_enabled or not self._active:
            return
        if self.currently_speaking_event.is_set():
            self._last_turn_ts = time.time()
            return
        if time.time() - self._last_turn_ts >= self._config.inactivity_timeout_s:
            logger.info("VoiceLive: inactivity timeout, returning to wake-word idle.")
            self._active = False
            if self._wake_word_detector is not None and hasattr(self._wake_word_detector, "reset"):
                self._wake_word_detector.reset()

    # ------------------------------------------------------------------ #
    # Audio output
    # ------------------------------------------------------------------ #
    def _open_output_stream(self) -> None:
        def callback(outdata: Any, frames: int, time_info: Any, status: Any) -> None:  # noqa: ANN401
            if status:
                logger.debug("VoiceLive output status: {}", status)
            needed = frames * 2  # int16 mono -> 2 bytes/sample
            with self._playback_lock:
                available = min(needed, len(self._playback_buffer))
                chunk = bytes(self._playback_buffer[:available])
                del self._playback_buffer[:available]
            if available < needed:
                chunk = chunk + b"\x00" * (needed - available)
            outdata[:] = chunk
            played = available // 2
            if played:
                self._played_samples += played

        self._output_stream = sd.RawOutputStream(
            samplerate=self._config.output_sample_rate,
            channels=1,
            dtype="int16",
            callback=callback,
        )
        self._output_stream.start()
        logger.success("VoiceLive: playback stream started ({} Hz).", self._config.output_sample_rate)

    def _close_output_stream(self) -> None:
        if self._output_stream is not None:
            try:
                self._output_stream.stop()
                self._output_stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._output_stream = None

    def _enqueue_playback(self, pcm_bytes: bytes) -> None:
        with self._playback_lock:
            self._playback_buffer.extend(pcm_bytes)

    def _clear_playback(self) -> None:
        with self._playback_lock:
            self._playback_buffer.clear()

    # ------------------------------------------------------------------ #
    # Event handling
    # ------------------------------------------------------------------ #
    async def _event_receiver(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if self.shutdown_event.is_set():
                    break
                try:
                    event = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                await self._route_event(event)
        except websockets.ConnectionClosed:
            logger.info("VoiceLive: connection closed by server.")

    async def _route_event(self, event: dict[str, Any]) -> None:
        etype = event.get("type", "")

        # ---- The ONLY event we play as audio ----
        # GA renamed "response.audio.delta" -> "response.output_audio.delta";
        # accept both so the client works on GA and legacy preview endpoints.
        if etype in ("response.output_audio.delta", "response.audio.delta"):
            delta = event.get("delta")
            if delta:
                self._enqueue_playback(base64.b64decode(delta))
            return

        if etype == "response.output_item.added":
            item = event.get("item") or {}
            if item.get("id"):
                self._current_item_id = item["id"]
                self._played_samples = 0
            return

        if etype in (
            "response.created",
            "response.output_audio.done",
            "response.audio.done",
        ):
            return

        if etype == "input_audio_buffer.speech_started":
            self._handle_user_speech_started()
            return

        if etype == "input_audio_buffer.speech_stopped":
            self._last_turn_ts = time.time()
            return

        if etype == "conversation.item.input_audio_transcription.completed":
            transcript = (event.get("transcript") or "").strip()
            if transcript:
                self._log_user_transcript(transcript)
            self._last_turn_ts = time.time()
            return

        if etype in ("response.output_audio_transcript.done", "response.audio_transcript.done"):
            transcript = (event.get("transcript") or "").strip()
            if transcript:
                self._log_assistant_transcript(transcript)
            self.currently_speaking_event.clear()
            self.processing_active_event.clear()
            self._last_turn_ts = time.time()
            return

        if etype == "response.done":
            self.currently_speaking_event.clear()
            self.processing_active_event.clear()
            self._last_turn_ts = time.time()
            return

        if etype == "error":
            logger.error("VoiceLive: server error event: {}", event.get("error"))
            return

        # commentary/preamble/reasoning text deltas and any unknown types are
        # intentionally ignored for playback.
        logger.debug("VoiceLive: ignoring non-audio event '{}'.", etype)

    def _handle_user_speech_started(self) -> None:
        self.processing_active_event.set()
        self._last_turn_ts = time.time()

        if not self.currently_speaking_event.is_set():
            return

        # Barge-in: user interrupted the assistant mid-utterance.
        logger.success("VoiceLive: user interrupted; truncating playback.")
        self._clear_playback()
        audio_end_ms = int((self._played_samples / self._config.output_sample_rate) * 1000)
        if self._current_item_id:
            asyncio.create_task(
                self._send_event(
                    {
                        "type": "conversation.item.truncate",
                        "item_id": self._current_item_id,
                        "content_index": 0,
                        "audio_end_ms": max(0, audio_end_ms),
                    }
                )
            )
        asyncio.create_task(self._send_event({"type": "response.cancel"}))
        self.currently_speaking_event.clear()

        # Notify the context store, mirroring SpeechPlayer's interrupt record.
        self._conversation_store.append(
            {
                "role": "user",
                "content": "[SYSTEM: User interrupted the assistant mid-response.]",
            }
        )
        if self._observability_bus:
            self._observability_bus.emit(
                source="tts",
                kind="interrupt",
                message="user_interrupt",
                level="warning",
            )

    def _log_user_transcript(self, transcript: str) -> None:
        logger.success("VoiceLive ASR text: '{}'", transcript)
        self._conversation_store.append({"role": "user", "content": transcript})
        if self._observability_bus:
            self._observability_bus.emit(
                source="asr",
                kind="user_input",
                message=trim_message(transcript),
            )

    def _log_assistant_transcript(self, transcript: str) -> None:
        logger.success("VoiceLive assistant text: '{}'", transcript)
        self._conversation_store.append({"role": "assistant", "content": transcript})
        if self._observability_bus:
            self._observability_bus.emit(
                source="tts",
                kind="finish",
                message=trim_message(transcript),
            )

    # ------------------------------------------------------------------ #
    # Autonomy speech (text produced by the autonomy/speak tool)
    # ------------------------------------------------------------------ #
    async def _autonomy_speaker(self) -> None:
        if self._tts_queue is None:
            return
        loop = asyncio.get_running_loop()
        while not self.shutdown_event.is_set():
            try:
                text = await loop.run_in_executor(None, self._poll_tts_queue)
            except Exception:  # noqa: BLE001
                continue
            if not text:
                continue
            if text == "<EOS>" or not text.strip():
                continue
            logger.info("VoiceLive: speaking autonomy text via Azure: {}", trim_message(text))
            await self._send_event(
                {
                    "type": "response.create",
                    "response": {
                        "output_modalities": ["audio"],
                        "instructions": f"Say the following to the user, verbatim and nothing else: {text}",
                    },
                }
            )

    def _poll_tts_queue(self) -> str | None:
        assert self._tts_queue is not None
        try:
            return self._tts_queue.get(timeout=0.25)
        except queue.Empty:
            return None

    # ------------------------------------------------------------------ #
    # Shutdown
    # ------------------------------------------------------------------ #
    async def _shutdown_watcher(self) -> None:
        while not self.shutdown_event.is_set():
            await asyncio.sleep(0.1)
        logger.info("VoiceLive: shutdown event detected.")
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass
