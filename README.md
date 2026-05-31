# JARVIS-GLaDOS: The Ultimate Cloud-Backed AI Assistant

![JARVIS-GLaDOS Logo/Banner Placeholder]

## Prologue

Welcome to **JARVIS-GLaDOS**, the ultimate, cutting-edge multimodal AI assistant. Originally forked from a local-first GLaDOS project, this repository has been completely re-architected into a **Cloud Azure First** powerhouse. 

By leveraging Microsoft Azure AI Foundry's most advanced endpoints, this project achieves the holy grail of AI assistants: **sub-600ms conversational latency**, profound proactive reasoning, and seamless real-world tool execution, all running natively on Windows 11. 

Whether you want a hyper-intelligent, passive-aggressive overseer or a helpful smart-home brain, JARVIS-GLaDOS is the framework for the future.

## ✨ Key Features & "Split-Brain" Architecture

The system utilizes a unique "Split-Brain" architecture to balance lightning-fast reflexes with deep, contemplative reasoning:

*   **⚡ Voice Reflexes (Mouth/Ears):** Powered by **Azure OpenAI Realtime GA (`gpt-realtime-2`)**. Using a direct WebSocket connection, JARVIS handles pure speech-to-speech interactions, completely bypassing slow local speech-to-text (ASR) and text-to-speech (TTS) pipelines. 
*   **🧠 Deep Cognition (Vision/Autonomy):** Powered by **Azure OpenAI Chat (`gpt-chat-latest`)**. A background autonomy loop constantly monitors the environment, tracks long-term memory, and proactively triggers conversations. 
*   **👁️ Cloud Vision:** Utilizes Azure's latest vision capabilities. JARVIS watches through your webcam, identifies significant scene changes, and acts on them autonomously.
*   **🎤 100% Free Wake Word:** Integrated **openWakeWord** engine. JARVIS listens locally for "Hey Jarvis" (or custom wake words) at 16kHz, then instantly opens the 24kHz Azure Realtime stream. No wake-word subscriptions required.
*   **🛠️ Model Context Protocol (MCP) Integration:** Full support for MCP tools. JARVIS can control your smart home, check system hardware, read the news, and execute Python scripts, dynamically returning results directly into the Azure Realtime session.
*   **🎭 Dynamic Persona & Memory:** Contextual awareness injected dynamically (User Name, Context, Time) with long-term memory for facts, preferences, and session summaries.

## 🚀 Architecture Overview

```mermaid
flowchart TB
    subgraph Local["Windows 11 Native"]
        mic[🎤 Microphone] --> wakeword[openWakeWord]
        cam[📷 Camera]
        tools[🛠️ MCP Tools]
        memory[💾 Long-term Memory]
        speaker[🔊 Speaker]
    end

    subgraph Azure["Azure AI Foundry"]
        realtime[⚡ gpt-realtime-2<br/>WebSocket]
        chat[🧠 gpt-chat-latest<br/>REST API]
    end

    wakeword -- "Trigger: 'Hey Jarvis'" --> realtime
    mic -- "24kHz PCM Stream" --> realtime
    realtime -- "Audio Delta Stream" --> speaker
    
    cam -- "Base64 JPEG" --> chat
    chat -- "Vision/Scene Analysis" --> memory
    
    realtime <--> tools
    chat <--> tools
```

## 🛠️ Installation & Setup

This project is built for Windows 11 using Python 3.12 and the `uv` package manager. 

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/hamzashaukat111/Ultimate-JARVIS-GLaDOS-Cloud.git
   cd Ultimate-JARVIS-GLaDOS-Cloud
   ```

2. **Configure Azure Credentials:**
   Create a `.env` file in the root directory with your Azure AI Foundry details:
   ```env
   # Azure OpenAI Chat (Vision & Autonomy)
   AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com"
   AZURE_OPENAI_DEPLOYMENT="gpt-chat-latest"
   AZURE_OPENAI_API_KEY="your-key"
   
   # Azure OpenAI Realtime (Voice)
   AZURE_VOICE_LIVE_ENDPOINT="https://your-resource.openai.azure.com"
   AZURE_VOICE_LIVE_DEPLOYMENT="gpt-realtime-2"
   AZURE_VOICE_LIVE_API_KEY="your-key"
   
   # Persona Context
   USER_NAME="Your Name"
   USER_CONTEXT="Software Engineer in Seattle"
   ```

3. **Configure System Settings:**
   Copy `configs/glados_config.yaml.example` to `configs/glados_config.yaml` and ensure the cloud toggles are enabled:
   ```yaml
   use_voice_live: true       # Enable Azure Realtime WebSocket
   use_azure_llm: true        # Route autonomy/TUI to Azure Chat
   use_azure_vision: true     # Enable Cloud Vision
   wake_word_engine: "openwakeword"
   ```

4. **Run the Assistant:**
   ```bash
   uv run glados          # Voice mode (waits for Wake Word)
   uv run glados tui      # Text UI mode
   ```

## 🧩 Modularity and Customization

JARVIS-GLaDOS is designed to be highly extensible:
- **Change the Wake Word:** Just point the `openWakeWord` configuration to a different ONNX model.
- **Add MCP Servers:** Easily add home automation or custom APIs by defining them in the `glados_config.yaml`. The system handles the strict Azure function-calling schemas automatically.
- **Persona Tweaks:** Edit the personality prompts to make the assistant as professional, helpful, or delightfully passive-aggressive as you desire.

---
*Note: Originally forked from [dnhkng/GLaDOS](https://github.com/dnhkng/GLaDOS). This repository represents a complete evolution, replacing the local ML stack with a high-performance, enterprise-grade cloud architecture.*
