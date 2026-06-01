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
import re
import threading
import time
from typing import Any

from loguru import logger
import numpy as np
import sounddevice as sd
import websockets

from ..observability import ObservabilityBus, trim_message
from ..tools import all_tools, tool_classes, tool_definitions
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
        mcp_manager: Any | None = None,
        tool_config: dict[str, Any] | None = None,
        tool_timeout: float = 30.0,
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
        self._mcp_manager = mcp_manager
        self._tool_config = tool_config or {}
        self._tool_timeout = tool_timeout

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

        # Tool name translation: Azure Realtime rejects periods in tool names
        # (regex: ^[a-zA-Z0-9_-]+$).  MCP tools use dot-notation
        # (e.g. "mcp.system_info.cpu_load").  This dict maps sanitized names
        # back to the originals for execution dispatch.
        self._tool_name_map: dict[str, str] = {}

        # Debounce tracking for parallel tool calls.  Azure crashes with
        # "conversation_already_has_active_response" if response.create is
        # sent while a previous response is still being generated.  We only
        # send response.create once ALL pending tool outputs have been returned.
        self._pending_tool_calls: set[str] = set()

        try:
            import pygame
            pygame.mixer.init()
        except Exception as ex:
            logger.warning("VoiceLive: pygame mixer init failed: {}", ex)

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

    @staticmethod
    def _valid_tool_name(name: str) -> bool:
        """Check if a name satisfies Azure Realtime's strict regex.

        Azure requires: ``^[a-zA-Z0-9_-]+$`` — periods are NOT allowed.
        """
        return bool(re.fullmatch(r"[a-zA-Z0-9_-]+", name))

    @staticmethod
    def _sanitize_tool_name_for_azure(name: str) -> str:
        """Replace characters forbidden by Azure Realtime with underscores.

        Azure tool names must match ``^[a-zA-Z0-9_-]+$``.  MCP tools use
        dot-notation (e.g. ``mcp.system_info.cpu_load``), so periods are
        replaced with underscores.  Any other non-conforming characters are
        also replaced, consecutive underscores are collapsed, and
        leading/trailing underscores are stripped.
        """
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
        safe = re.sub(r"_+", "_", safe)
        safe = safe.strip("_")
        return safe

    @classmethod
    def _to_realtime_tool(cls, tool: dict[str, Any]) -> dict[str, Any] | None:
        """Convert chat-completions tool shape to realtime session tool shape."""
        if tool.get("type") != "function":
            return None
        function = tool.get("function")
        if not isinstance(function, dict):
            return None
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            logger.warning("VoiceLive: skipping tool with missing name.")
            return None
        realtime_tool: dict[str, Any] = {
            "type": "function",
            "name": name,
            "description": str(function.get("description") or ""),
            "parameters": function.get("parameters") or {"type": "object", "properties": {}},
        }
        return realtime_tool

    def _build_realtime_tools(self) -> list[dict[str, Any]]:
        """Return native + MCP tools in the OpenAI Realtime function schema.

        Tool names containing periods (MCP dot-notation) are sanitized to
        underscores, and the mapping is stored in ``self._tool_name_map`` so
        that incoming function-call events can be reverse-translated back to
        the original name for execution dispatch.
        """
        chat_tools = list(tool_definitions)
        if self._mcp_manager is not None:
            # MCP tools are discovered asynchronously; give startup a small
            # window so the initial session.update includes them when possible.
            deadline = time.time() + 3.0
            mcp_tools: list[dict[str, Any]] = []
            while time.time() < deadline:
                try:
                    mcp_tools = self._mcp_manager.get_tool_definitions()
                except Exception as ex:  # noqa: BLE001
                    logger.warning("VoiceLive: failed to load MCP tool definitions: {}", ex)
                    break
                if mcp_tools:
                    break
                time.sleep(0.1)
            chat_tools.extend(mcp_tools)

        self._tool_name_map.clear()
        realtime_tools: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tool in chat_tools:
            realtime_tool = self._to_realtime_tool(tool)
            if not realtime_tool:
                continue
            original_name: str = realtime_tool["name"]

            # Sanitize names that violate Azure's regex.
            if self._valid_tool_name(original_name):
                safe_name = original_name
            else:
                safe_name = self._sanitize_tool_name_for_azure(original_name)
                if not safe_name or not self._valid_tool_name(safe_name):
                    logger.warning(
                        "VoiceLive: skipping tool '{}' — name cannot be sanitized for Azure.",
                        original_name,
                    )
                    continue
                self._tool_name_map[safe_name] = original_name

            if safe_name in seen:
                continue
            seen.add(safe_name)
            realtime_tool["name"] = safe_name
            realtime_tools.append(realtime_tool)

        if self._tool_name_map:
            logger.info(
                "VoiceLive: tool name map has {} translation(s): {}",
                len(self._tool_name_map),
                self._tool_name_map,
            )
        return realtime_tools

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
            "tool_choice": "auto",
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
        tools = self._build_realtime_tools()
        if tools:
            session["tools"] = tools
            logger.success("VoiceLive: registered {} tool(s) with realtime session.", len(tools))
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
                    try:
                        import pygame
                        pygame.mixer.music.load("data/The Clash - Should I Stay Or Should I Go.mp3")
                        pygame.mixer.music.play()
                    except Exception as ex:
                        logger.warning("VoiceLive: failed to play wake song: {}", ex)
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
        # pyrefly: ignore [bad-return]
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
            try:
                import pygame
                if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                    pygame.mixer.music.fadeout(1000)
            except Exception:
                pass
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

        if etype == "response.function_call_arguments.done":
            await self._handle_function_call_arguments_done(event)
            return

        if etype == "error":
            logger.error("VoiceLive: server error event: {}", event.get("error"))
            return

        # commentary/preamble/reasoning text deltas and any unknown types are
        # intentionally ignored for playback.
        logger.debug("VoiceLive: ignoring non-audio event '{}'.", etype)

    async def _handle_function_call_arguments_done(self, event: dict[str, Any]) -> None:
        """Execute a realtime function call and return its output to Azure.

        Handles name translation (Azure-safe underscored names back to
        original dot-notation) and debounces ``response.create`` so that
        parallel tool calls don't crash Azure's state machine with
        ``conversation_already_has_active_response``.
        """
        call_id = event.get("call_id")
        azure_name = event.get("name")
        raw_arguments = event.get("arguments") or "{}"
        if not call_id or not isinstance(azure_name, str):
            logger.warning("VoiceLive: malformed function call event: {}", event)
            return
        try:
            arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            if not isinstance(arguments, dict):
                arguments = {}
        except json.JSONDecodeError:
            logger.warning("VoiceLive: failed to parse function arguments for {}: {}", azure_name, raw_arguments)
            arguments = {}

        # Track this call BEFORE execution so concurrent siblings are counted.
        self._pending_tool_calls.add(str(call_id))

        # Reverse-translate the sanitized name back to the original.
        original_name = self._tool_name_map.get(azure_name, azure_name)
        logger.success(
            "VoiceLive: executing tool {} (azure_name={}, call_id={}).",
            original_name,
            azure_name,
            call_id,
        )

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, self._execute_tool_call, original_name, str(call_id), arguments)

        # Return the output to Azure.
        await self._send_event(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": str(call_id),
                    "output": str(result),
                },
            }
        )

        # Remove from pending set AFTER the output is sent.
        self._pending_tool_calls.discard(str(call_id))

        # Only trigger speech once ALL parallel tool outputs are returned.
        if not self._pending_tool_calls:
            logger.info("VoiceLive: all parallel tools resolved, triggering response.")
            await self._send_event({"type": "response.create"})
        else:
            logger.info(
                "VoiceLive: {} tool(s) still pending, deferring response.create.",
                len(self._pending_tool_calls),
            )

    def _execute_tool_call(self, name: str, call_id: str, arguments: dict[str, Any]) -> str:
        """Run a native or MCP tool synchronously and return string output."""
        if name.startswith("mcp."):
            if self._mcp_manager is None:
                return "error: MCP tools are unavailable"
            try:
                return str(self._mcp_manager.call_tool(name, arguments, timeout=self._tool_timeout))
            except Exception as ex:  # noqa: BLE001
                logger.error("VoiceLive: MCP tool '{}' failed: {}", name, ex)
                return f"error: MCP tool '{name}' failed - {ex}"

        if name not in all_tools:
            return f"error: no tool named {name} is available"

        result_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        try:
            tool_instance = tool_classes[name](
                llm_queue=result_queue,
                tool_config=self._tool_config,
            )
            tool_instance.run(call_id, arguments)
            try:
                result_message = result_queue.get(timeout=0.25)
            except queue.Empty:
                return "success"
            return str(result_message.get("content", ""))
        except Exception as ex:  # noqa: BLE001
            logger.error("VoiceLive: native tool '{}' failed: {}", name, ex)
            return f"error: tool '{name}' failed - {ex}"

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
