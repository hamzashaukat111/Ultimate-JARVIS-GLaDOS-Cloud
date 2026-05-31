# JARVIS-GLaDOS-Win: Core Architecture & Guardrails

## 1. System Overview
This is a custom, "Split-Brain" multimodal AI assistant running natively on Windows 11. It heavily modifies a legacy Linux-based, local-first architecture (`dnhkng/GLaDOS` which used Ollama, Whisper, and Kokoro TTS) to interface with enterprise-grade Azure OpenAI endpoints for a **Cloud Azure First** approach.
- **Package Manager:** `uv` (Strictly locked to Python 3.12 to support PEP 695 syntax).
- **Environment:** Windows Native. The `pyproject.toml` is locked to `win32` to bypass cross-platform resolution traps involving deprecated Linux ML packages (e.g., `tflite-runtime`).
- **Configuration:** Relies heavily on `configs/glados_config.yaml` and a `.env` file (loaded via `python-dotenv`) for Azure credentials and situational context.

## 2. The Split-Brain Architecture
- **Voice Reflexes (Mouth/Ears):** Powered by Azure OpenAI Realtime GA (`gpt-realtime-2`). 
  - Bypasses local Whisper/Kokoro completely.
  - Uses WebSocket connections (`/openai/v1/realtime` GA endpoint) for sub-600ms latency, handling pure speech-to-speech.
  - Uses `sounddevice` exclusively for audio I/O (no PyAudio).
  - Captures microphone audio at 24kHz (required by Azure) and mathematically downsamples to 16kHz for the local `openWakeWord` gate (e.g., listening for "hey jarvis" locally before streaming to Azure).
  - Transcripts and interruptions (barge-in) are synchronized with the `ConversationStore`.
- **Deep Cognition (Text/Autonomy/Vision):** Powered by Azure OpenAI Chat (`gpt-chat-latest`). 
  - Text reasoning, the TUI, and Autonomy subagents route via `LanguageModelProcessor` to Azure instead of a local Ollama server (`use_azure_llm: true`).
  - Replaces local FastVLM with Azure Vision (`use_azure_vision: true`). Base64 JPEG frames are sent to Azure to describe significant changes, keeping the `VisionState` updated for the `AutonomyLoop`.
  - Dynamic Persona Injection prepends `USER_NAME`, `USER_CONTEXT`, and system time into the system prompt for situational awareness.

## 3. Tool Execution & MCP Integration
- **TUI/Text Parallel Tools:** To satisfy Azure's strict schema rules, `LanguageModelProcessor` buffers tool calls. It stores the assistant's `tool_calls` list and waits until all matching `tool_call_id` responses arrive before sending the next chat completion request.
- **Voice WebSocket Tools:** `voice_live_client.py` bridges tools (native and MCP) to the Realtime API. It translates the tool schemas, listens for `response.function_call_arguments.done`, executes them locally, returns `function_call_output` items, and immediately triggers `response.create` so the voice model speaks the result.

## 4. Mission-Critical Constraints (DO NOT REFACTOR)
Do not alter the communication layers in `voice_live_client.py`, `llm_processor.py`, or `azure_vision_client.py` without explicit permission. They contain hard-won mitigations for strict Azure schema rules:

* **The Azure Period Trap (Tool Naming):** The Realtime API strictly forbids periods or spaces in tool names (`^[a-zA-Z0-9_-]+$`). For example, the native tool `"slow clap"` was renamed to `"slow_clap"`. The codebase uses a dynamic translation dictionary (`self._tool_name_map`) to silently convert MCP dot-notation (e.g., `mcp.system_info`) to underscores before sending to Azure, and translates them back upon execution.
* **The Double Response Crash:** Azure Realtime state machines crash if instructed to speak (`response.create`) multiple times simultaneously. Parallel tool execution is strictly debounced using a `self._pending_tool_calls` set tracker.
* **Strict Realtime GA Schema:** `session.update` requires `type: realtime`, `output_modalities: ["audio"]`, `server_vad`, nested `audio.input`/`audio.output` formats, and a `24000` sample rate. Do NOT include `api-version` in the WebSocket URL, as the GA endpoint rejects it with a 404.
* **Strict Vision Schemas:** The `gpt-chat-latest` reasoning model rejects `max_tokens` (requires `max_completion_tokens` instead) and strictly rejects any `temperature` parameters (requires omission or default 1).
* **Vision Configuration:** For the camera to turn on, a dedicated `vision:` block (with `camera_index`, `capture_interval_seconds`, etc.) must exist in `glados_config.yaml`. `use_azure_vision: true` alone is not enough.
* **Hardware/OS Limitations:** System scripts MUST use cross-platform libraries (like `psutil`); do not use Linux-only POSIX commands like `os.getloadavg()`.