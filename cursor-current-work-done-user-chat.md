# Cloud Jarvis implementation plan
_Exported on 5/30/2026 at 05:16:10 GMT+5 from Cursor (3.4.20)_

---

**User**

# Project Objective: The "Cloud Jarvis" Brain Transplant
I am modifying this local-first AI assistant (`dnhkng/GLaDOS`) into a cloud-backed "Jarvis" using Microsoft Azure AI Foundry. The goal is to use Azure Voice Live (via the next-gen `gpt-realtime-2` speech-to-speech model) for audio and `gpt-chat-latest` for vision/reasoning. This offloads heavy inference so it runs smoothly on a Windows laptop without breaking the core `AutonomyLoop` or the MCP framework.

Please analyze the codebase and create a comprehensive implementation plan for these four milestones:

### Milestone 1: The Azure Voice Live Audio Pipeline
We need a toggle in  @configs/glados_config.yaml called `use_voice_live: true`. 
When true, completely bypass the local Whisper and Kokoro threads.
- Look at  @src/glados/core/engine.py , @src/glados/core/speech_listener.py , and @src/glados/core/tts_synthesizer.py If the toggle is true, do not start these local threads.
- Instead, create `src/glados/core/voice_live_client.py`. Connect to Azure using `AZURE_VOICE_LIVE_ENDPOINT`, `AZURE_VOICE_LIVE_API_KEY`, and `AZURE_VOICE_LIVE_DEPLOYMENT` from `.env`. Instruct the WebSocket to connect using the standard Azure OpenAI realtime path (e.g., `/openai/realtime`).
- Stream the PyAudio microphone input to the Azure WebSocket, and play the response audio back through PyAudio. 
- Configure the Realtime session output voice to `alloy` or `echo` (or a standard native Azure realtime voice) and enable semantic VAD for intelligent turn detection. 
- **CRITICAL GEN-2 HANDLING:** `gpt-realtime-2` utilizes structured response phases (commentary -> preamble -> final_answer). Ensure your WebSocket client accurately parses these JSON events so it only streams the actual audio delta bytes to PyAudio, ignoring the internal reasoning text blocks.
- Crucially, maintain interruption support: if the user speaks while Azure is talking, truncate the playback and safely notify the context store (`src/glados/core/conversation_store.py`).

### Milestone 2: Cloud Vision Offloading
Add a toggle `use_azure_vision: true` in `configs/glados_config.yaml`.
- Look at `src/glados/vision/vision_processor.py`. It currently uses a local FastVLM ONNX model.
- If the toggle is true, bypass the ONNX model. Take the camera frame, encode it to base64, and send a vision request to `AZURE_OPENAI_ENDPOINT` using `AZURE_OPENAI_DEPLOYMENT` asking: "Describe any significant changes or human activity. If nothing, reply NONE."
- Write the result to the vision slot (`src/glados/autonomy/slots.py`) so `src/glados/autonomy/loop.py` stays aware of the environment.

### Milestone 3: Dynamic Persona Injection
- Before sending the system prompt to the LLM or Azure WebSocket, intercept the prompt building process.
- Read `USER_NAME` and `USER_CONTEXT` from `.env`, get the current system time/date, and prepend this to the personality config so the AI is situationally aware.

### Milestone 4: Windows Audio & 100% Free Wake Word (openWakeWord)
- In the audio I/O scripts (e.g., `src/glados/audio_io/sounddevice_io.py`), add a fallback: if `PyAudio` fails to initialize, seamlessly use the `sounddevice` library instead.
- Integrate `openwakeword` as the primary wake word engine (triggered via `wake_word_engine: "openwakeword"` in the config).
- Ensure the `openwakeword` client automatically downloads and loads the pre-trained `"hey jarvis"` (or `"hey_jarvis"`) ONNX model to listen for the trigger phrase locally before activating the Azure Voice Live stream.

**Instructions for Cursor:**
Review the exact file structure. Propose a step-by-step plan detailing which specific files you will modify. Wait for my approval before writing any code.

---

**Cursor**

I'll analyze the codebase to understand the architecture before creating a comprehensive plan. Let me start by exploring the key areas in parallel.

This is a substantial multi-milestone task. Let me explore the codebase in depth using parallel agents to understand the architecture before planning.

I now have a comprehensive understanding. Let me verify a few critical implementation sites directly before finalizing the plan.

Let me read the remaining critical sections: the thread startup block and the `run()` method in the engine.

I now have a thorough understanding of the architecture. Before finalizing the plan, I found a few important mismatches between the request and the actual codebase that I need to confirm, and I'll ground the Azure realtime details with current docs.

Key findings worth flagging:
- The codebase uses `sounddevice` exclusively — there is **no PyAudio** anywhere (Milestones 1 & 4 assume PyAudio is primary).
- Vision results don't go to `slots.py`; they flow through `VisionState` (`src/glados/vision/vision_state.py`), which is what `AutonomyLoop` and the LLM context actually read. `slots.py` (`TaskSlotStore`) holds background-job status, not vision.
- `.env` is currently never loaded (no `python-dotenv`); all config is YAML.
- Threads are started inside `Glados.__init__`, not `run()`.

Let me ground the Azure realtime API details and confirm a few decisions in parallel.

**Clarifying decisions before planning the Cloud Jarvis transplant**

> **Milestones 1 & 4 assume PyAudio, but this codebase uses sounddevice exclusively (PyAudio is not a dependency). Which audio approach do you want for the Voice Live mic/speaker streaming and the Milestone 4 fallback?**
> - PyAudio primary, sounddevice fallback (literal request): add pyaudio dep; if PyAudio init fails, switch to sounddevice.
> - sounddevice primary, PyAudio fallback: keep existing sounddevice as default, add PyAudio only as the backup path.
> - sounddevice only (simplest): reuse the existing sounddevice everywhere, skip PyAudio entirely. ✔

> **How should the Voice Live speech-to-speech path interact with the local LLM and MCP tools? (gpt-realtime-2 generates its own audio responses directly.)**
> - Pure speech-to-speech: Azure does ASR+reasoning+TTS for voice turns, bypass local LLM/Whisper/Kokoro; log transcripts to conversation_store so autonomy/context stay aware. MCP tools NOT wired into realtime (this pass). ✔
> - Speech-to-speech + register the engine's MCP/function tools with the realtime session so the voice model can call tools (larger scope).

> **Milestone 2 says write to slots.py, but vision actually flows through VisionState (vision_state.py), which the AutonomyLoop and LLM context already read. Where should the Azure vision description go?**
> - Write to VisionState (recommended): keeps AutonomyLoop and LLM context aware automatically, mirrors existing FastVLM path. ✔
> - Write to VisionState AND also push a TaskSlot into slots.py (TaskSlotStore).

I have everything I need. Based on your answers, here are the locked decisions guiding the plan:

- **Audio: sounddevice only** — no PyAudio dependency. Milestone 4's "PyAudio→sounddevice fallback" is reinterpreted as hardening the existing sounddevice init (it's already the cross-platform backend).
- **Voice Live: pure speech-to-speech** — Azure does ASR+reasoning+TTS for voice turns; local Whisper/Kokoro threads are bypassed; transcripts are logged to `conversation_store`; MCP tools are not wired into the realtime session this pass.
- **Vision → `VisionState`** — the real "vision slot" that `AutonomyLoop` and the LLM context already read.

I also confirmed the Azure Voice Live event schema (`session.update`, `input_audio_buffer.append`, `response.audio.delta`, `input_audio_buffer.speech_started`, `azure_semantic_vad`, etc.) and the openWakeWord `hey_jarvis` ONNX model details. Let me write up the plan.

---

**User**

Implement the plan as specified, it is attached for your reference. Do NOT edit the plan file itself.

To-do's from the plan have already been created. Do not create them again. Mark them as in_progress as you work, starting with the first one. Don't stop until you have completed all the to-dos.

---

**Cursor**

I'll implement the plan. Let me start by marking the first todo in progress and gathering the exact code I need to modify.

Let me read the remaining key files: cli.py fully, utils directory, vision_processor.py, vision_config.py, and the speech_player interrupt section.

Now let me read the speech_player interrupt section and utils files to finish gathering context.

I now have everything I need. Let me start implementing the foundations.

Now create the `.env` loader:

Now create the `VoiceLiveConfig` model:

Now add the config fields to `GladosConfig`:

Add the import for `VoiceLiveConfig`:

Now add `load_environment()` calls in cli.py `start()`, `tui()`, and `main()`:

Now add the new config keys to the YAML file:

Foundations done. Let me verify lints and move to Milestone 1.

Foundations complete. Now I'll create the persona helper (needed by the Voice Live client) and build the Voice Live client.

Now register the persona source with the ContextBuilder in the engine (local LLM path):

Let me verify the ContextBuilder priority semantics and import the persona helper.

Priority semantics confirmed (higher = earlier). Now add the persona import:

Persona done for the LLM path; the Voice Live client will reuse `build_situational_preamble`. Now the main event: the Voice Live client.

Now I'll write the Voice Live client. This is the core of Milestone 1.

Voice Live client done. Now wire it into the engine (Milestone 1 wiring).

Let me read the `from_config` method and remaining `__init__` body to wire precisely.

Now update `from_config` to skip local factories when Voice Live is enabled:

Now update the `__init__` signature and types:

Now store the new attributes. Let me add them near the other attribute assignments:

Now guard the ASR warm-up:

Now guard `SpeechListener` (skip when Voice Live owns audio):

Now guard the TTS synthesizer and speech player. Let me read the current region:

Now update `thread_configs` to make TTS/AudioPlayer conditional and add the VoiceLive thread. Let me read the current block:

Now add the `_build_voice_live_client` method and the import. Let me add the import first:

Now add the `_build_voice_live_client` helper method. Let me find a good insertion point before `run()`:

Let me check the `run()` flow after the audio start block and the `_build_voice_live_client` placement around the `_build_messages` autonomy concerns. Let me view the run else-branch:

The KeyboardInterrupt handler is safe (no AudioPlayer thread in Voice Live mode). Now let me check `play_announcement` since cli calls it and it likely uses local TTS:

`play_announcement` enqueues to `tts_queue`, which the Voice Live client drains and speaks via Azure — that works. Let me check `_graceful_shutdown`'s `audio_io` usage at line 1047:

`set_tts_muted` calls `audio_io.stop_speaking()` which would crash when `audio_io` is None. Let me guard it:

Now let me check the `_graceful_shutdown` and any other `audio_io`/`_tts` usages I might have missed:

All references are guarded. Let me check lints on the engine:

Voice Live wiring complete. Now Milestone 2: cloud vision.

Now branch the `VisionProcessor` to use Azure when enabled. Update `__init__` and `_get_description`:

Now update `_get_description` to branch to Azure, and add a TYPE_CHECKING import for cleanliness:

The background loop passes `VISION_DEFAULT_PROMPT`, but Milestone 2 wants the "significant changes" prompt for Azure background capture. Let me make the background loop pick the right prompt:

Now wire `use_azure_vision` into the `VisionProcessor` instantiation in the engine:

Vision done. Now the final milestone: wake word + audio hardening.

The gate integration is already wired (client uses `.process()`/`.reset()`, engine builds the detector). Now harden the sounddevice input stream init. Let me read it:

All milestones implemented. Let me mark the final todo complete and do a verification pass — importing the changed modules to catch any runtime/import errors.

Now let me verify the new modules import cleanly and the config parses. Let me check what's installed and run import checks.

New deps aren't installed yet. Let me check the environment and install them.

`dotenv` is present; `websockets` and `openwakeword` need installing. `websockets` is imported at module load by the engine, so it's required. Let me install the new deps.

The existing deps live in the externally-managed system env. Let me verify and install there to match.

The project's runtime env isn't the system python (deps like loguru aren't there); it's likely a `uv run` managed env. Installing the full heavy dependency set (onnxruntime, opencv, numba, mcp) just to verify imports would be very slow. Let me at least byte-compile all changed/new files to catch syntax errors.

All files compile. Let me verify the project can actually import end-to-end via `uv run`, which will resolve the declared dependencies (including the three I added). This is the real test that the wiring imports cleanly.

The full resolution is blocked by a pre-existing private package index (401 Unauthorized) — an environment issue unrelated to my changes, so a live import test isn't possible here. Let me remove the partial `.venv` artifact uv created and do a careful manual verification of the critical logic instead.

Let me harden one dependency detail: `additional_headers` in the `websockets` client requires v14+. Let me bump the floor to avoid a runtime mismatch.

Let me verify `_graceful_shutdown` doesn't unconditionally touch `audio_io`:

Let me fix the `self.audio_io` annotation to allow None:

Let me run a final lint check across all changed files.

All milestones are implemented and all changed files pass linting and byte-compilation. Here's a summary of the Cloud Jarvis brain transplant.

## What was implemented

### Foundations
- Added `python-dotenv`, `websockets>=14.0`, `openwakeword` to [pyproject.toml](pyproject.toml).
- New [src/glados/utils/env.py](src/glados/utils/env.py): loads `.env` once and exposes typed getters `azure_openai()`, `azure_voice_live()`, `user_persona()`.
- `load_environment()` is now called in `start()`, `tui()`, and `main()` in [src/glados/cli.py](src/glados/cli.py).
- New config fields `use_voice_live`, `use_azure_vision`, `wake_word_engine`, `voice_live` added to `GladosConfig` and [configs/glados_config.yaml](configs/glados_config.yaml) (all default to off, so existing setups are unchanged). New [src/glados/core/voice_live_config.py](src/glados/core/voice_live_config.py) holds the `VoiceLiveConfig` model.

### Milestone 1 — Azure Voice Live audio pipeline
- New [src/glados/core/voice_live_client.py](src/glados/core/voice_live_client.py): a threaded full-duplex client. Connects to `wss://.../openai/realtime`, sends `session.update` (voice `alloy`, `azure_semantic_vad`), streams mic PCM16 via `input_audio_buffer.append`, and plays back **only** `response.audio.delta` bytes through a sounddevice output stream. The event router strictly ignores all reasoning/preamble/commentary text phases. Transcripts are written to `ConversationStore`; barge-in (`input_audio_buffer.speech_started`) truncates playback (`conversation.item.truncate` + `response.cancel`) and records the interrupt. It also drains `tts_queue` so autonomy/announcement text is still spoken via Azure.
- Engine wiring in [engine.py](src/glados/core/engine.py): when `use_voice_live` is true, `from_config` skips loading local ASR/TTS/audio, and `__init__` skips ASR warm-up, `SpeechListener`, `TTSSynthesizer`, and `SpeechPlayer`, instead registering a `VoiceLive` thread. `run()` skips local mic startup. `LLMProcessor`, autonomy, and MCP keep running.

### Milestone 2 — Cloud vision offloading
- New [src/glados/vision/azure_vision_client.py](src/glados/vision/azure_vision_client.py): base64-JPEG → Azure OpenAI chat-completions vision request.
- [vision_processor.py](src/glados/vision/vision_processor.py) branches on `use_azure_vision`: skips loading FastVLM, calls Azure with the "describe significant changes… reply NONE" prompt, suppresses `NONE`, and keeps the existing `VisionState.update()` + `_publish_update()` path so `AutonomyLoop` and LLM context stay aware.

### Milestone 3 — Dynamic persona injection
- New [src/glados/utils/persona.py](src/glados/utils/persona.py) builds a preamble from `USER_NAME`, `USER_CONTEXT`, and the current local time. Registered as a top-priority `ContextBuilder` source for the local LLM, and reused to compose the Voice Live `session.update` instructions.

### Milestone 4 — Windows audio robustness + openWakeWord
- New [src/glados/audio_io/wake_word.py](src/glados/audio_io/wake_word.py): `OpenWakeWordDetector` auto-downloads/loads the `hey_jarvis` ONNX model and detects on 1280-sample 16 kHz int16 frames. It gates the Voice Live stream (idle → active on "hey jarvis", back to idle after `inactivity_timeout_s`) when `wake_word_engine: "openwakeword"`.
- [sounddevice_io.py](src/glados/audio_io/sounddevice_io.py) input init now logs available devices and retries on the explicit default device, surfacing a clear error instead of crashing on Windows/WSL.

## Note on verification
I byte-compiled all changed files (passes) and confirmed lint-clean. A full live import/config test wasn't possible here because the project's dependency resolution is pinned to a private package index that returns `401 Unauthorized` in this environment — unrelated to these changes. Once you run `uv run glados start` (or `uv sync`) in your normal authenticated environment, the new deps will resolve. To exercise the cloud path, set `use_voice_live: true` (and optionally `wake_word_engine: "openwakeword"`, `use_azure_vision: true`) in the config; the `.env` Azure credentials are now actually consumed.

