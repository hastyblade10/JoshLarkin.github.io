# Real-Time Silent Interview Assistant (Windows, Python)

This project provides a Python desktop assistant that listens to both your microphone and system audio, transcribes in near real-time, and generates concise interview talking points using an LLM.

## Features

- Simultaneous audio capture from:
  - Microphone input
  - System output (WASAPI loopback)
- Real-time transcription with either:
  - OpenAI Whisper API
  - Local Whisper (`whisper_local`)
- Multi-LLM backend through LiteLLM:
  - OpenAI (e.g., GPT-4o)
  - Anthropic (e.g., Claude 3.5 Sonnet)
  - Ollama local models
- Stealth overlay UI (always-on-top, translucent) using PyQt5
- Screen-share protection on Windows using `SetWindowDisplayAffinity`
- Global hotkeys:
  - `Ctrl+Shift+H` to show/hide overlay
  - `Ctrl+Shift+C` to clear transcript/suggestions
- Packaged as a single `.exe` with PyInstaller

## Files

- `app.py` – main application pipeline
- `config.json` – provider/audio/runtime configuration
- `requirements.txt` – Python dependencies
- `interview_assistant.spec` – PyInstaller build spec

## Setup

1. Create and activate a Python environment (Python 3.10+ recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Edit `config.json`:
   - Set API keys.
   - Choose `llm.provider` as `openai`, `anthropic`, or `ollama`.
   - Set model name (`gpt-4o`, `claude-3-5-sonnet-20241022`, `llama3.1:8b`, etc.).
   - Set audio device indexes. You can discover indexes with:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

## Run

```bash
python app.py
```

## Build single EXE

```bash
pyinstaller --clean --noconfirm interview_assistant.spec
```

Executable output:

- `dist/InterviewAssistant.exe`

## Performance guidance (< 2s target)

- Keep `audio.chunk_seconds` around `1.0-1.5`.
- Use fast models for latency-sensitive responses.
- Prefer wired audio devices and stable internet for cloud inference.
- For local-only operation, use local Whisper + Ollama on a capable machine.

## Notes

- `SetWindowDisplayAffinity` is Windows-specific and may not work in VMs or older builds.
- Zoom/Teams capture behavior can vary by graphics stack and app mode.
- This project is provided for lawful/ethical use; ensure compliance with local policies and interview rules.
