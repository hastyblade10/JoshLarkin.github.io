import ctypes
import json
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import sounddevice as sd
from litellm import completion
from pynput import keyboard
from PyQt5 import QtCore, QtGui, QtWidgets


WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
CONFIG_PATH = Path("config.json")


@dataclass
class AppConfig:
    input_device: Optional[int]
    loopback_device: Optional[int]
    samplerate: int
    channels: int
    chunk_seconds: float
    stt_backend: str
    whisper_model: str
    openai_api_key: str
    anthropic_api_key: str
    ollama_base_url: str
    llm_provider: str
    llm_model: str
    system_prompt: str
    temperature: float
    max_tokens: int


class ConfigLoader:
    @staticmethod
    def load(path: Path) -> AppConfig:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        keys = data.get("api_keys", {})
        audio = data.get("audio", {})
        stt = data.get("stt", {})
        llm = data.get("llm", {})

        return AppConfig(
            input_device=audio.get("input_device"),
            loopback_device=audio.get("loopback_device"),
            samplerate=audio.get("samplerate", 16000),
            channels=audio.get("channels", 1),
            chunk_seconds=audio.get("chunk_seconds", 1.5),
            stt_backend=stt.get("backend", "openai_whisper_api"),
            whisper_model=stt.get("whisper_model", "whisper-1"),
            openai_api_key=keys.get("openai", ""),
            anthropic_api_key=keys.get("anthropic", ""),
            ollama_base_url=keys.get("ollama_base_url", "http://localhost:11434"),
            llm_provider=llm.get("provider", "openai"),
            llm_model=llm.get("model", "gpt-4o-mini"),
            system_prompt=llm.get(
                "system_prompt",
                "You are an interview co-pilot. Provide concise, practical talking points.",
            ),
            temperature=llm.get("temperature", 0.2),
            max_tokens=llm.get("max_tokens", 180),
        )


class AudioMixer:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.mic_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.loopback_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.output_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.running = threading.Event()
        self.running.set()

    def _mic_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[mic] {status}")
        self.mic_queue.put(indata.copy())

    def _loopback_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[loopback] {status}")
        self.loopback_queue.put(indata.copy())

    def start(self) -> None:
        blocksize = int(self.config.samplerate * self.config.chunk_seconds)

        mic_stream = sd.InputStream(
            samplerate=self.config.samplerate,
            blocksize=blocksize,
            channels=self.config.channels,
            dtype="float32",
            callback=self._mic_callback,
            device=self.config.input_device,
        )

        loopback_extra = None
        if self.config.loopback_device is not None:
            loopback_extra = sd.WasapiSettings(loopback=True)

        loopback_stream = sd.InputStream(
            samplerate=self.config.samplerate,
            blocksize=blocksize,
            channels=self.config.channels,
            dtype="float32",
            callback=self._loopback_callback,
            device=self.config.loopback_device,
            extra_settings=loopback_extra,
        )

        with mic_stream, loopback_stream:
            while self.running.is_set():
                try:
                    mic_chunk = self.mic_queue.get(timeout=0.25)
                    loop_chunk = self.loopback_queue.get(timeout=0.25)
                    mixed = np.clip((mic_chunk + loop_chunk) * 0.5, -1.0, 1.0)
                    self.output_queue.put(mixed)
                except queue.Empty:
                    continue

    def stop(self) -> None:
        self.running.clear()


class Transcriber:
    def __init__(self, config: AppConfig):
        self.config = config
        self.local_model = None
        if config.stt_backend == "whisper_local":
            import whisper

            self.local_model = whisper.load_model("base")

    def _to_int16_pcm(self, arr: np.ndarray) -> bytes:
        pcm = (arr.flatten() * 32767.0).astype(np.int16)
        return pcm.tobytes()

    def transcribe(self, chunk: np.ndarray) -> str:
        if self.config.stt_backend == "whisper_local":
            result = self.local_model.transcribe(chunk.flatten(), fp16=False)
            return result.get("text", "").strip()

        from openai import OpenAI
        import tempfile
        import wave

        client = OpenAI(api_key=self.config.openai_api_key)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            with wave.open(tmp.name, "wb") as wf:
                wf.setnchannels(self.config.channels)
                wf.setsampwidth(2)
                wf.setframerate(self.config.samplerate)
                wf.writeframes(self._to_int16_pcm(chunk))

            with open(tmp.name, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model=self.config.whisper_model,
                    file=audio_file,
                    response_format="text",
                )
                return str(transcript).strip()


class LLMResponder:
    def __init__(self, config: AppConfig):
        self.config = config

    def _model_name(self) -> str:
        provider = self.config.llm_provider.lower()
        if provider == "openai":
            return f"openai/{self.config.llm_model}"
        if provider == "anthropic":
            return f"anthropic/{self.config.llm_model}"
        if provider == "ollama":
            return f"ollama/{self.config.llm_model}"
        raise ValueError(f"Unknown llm provider: {provider}")

    def _kwargs_for_provider(self) -> Dict[str, str]:
        provider = self.config.llm_provider.lower()
        if provider == "openai":
            return {"api_key": self.config.openai_api_key}
        if provider == "anthropic":
            return {"api_key": self.config.anthropic_api_key}
        if provider == "ollama":
            return {
                "api_base": self.config.ollama_base_url,
                "api_key": "ollama",
            }
        return {}

    def generate(self, transcript_context: List[str], latest_text: str) -> str:
        prompt = (
            "Conversation context:\n"
            + "\n".join(transcript_context[-8:])
            + "\n\nLatest user question/content:\n"
            + latest_text
            + "\n\nReturn 3 concise interview-ready talking points."
        )

        response = completion(
            model=self._model_name(),
            messages=[
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **self._kwargs_for_provider(),
        )
        return response.choices[0].message.content.strip()


class OverlayWindow(QtWidgets.QMainWindow):
    toggle_visibility_signal = QtCore.pyqtSignal()
    clear_signal = QtCore.pyqtSignal()
    append_transcript_signal = QtCore.pyqtSignal(str)
    update_suggestion_signal = QtCore.pyqtSignal(str)

    def __init__(self, config: AppConfig):
        super().__init__()
        self.config = config
        self.setWindowTitle("Interview Assistant")
        self.setWindowFlags(
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.resize(620, 460)

        container = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(container)

        self.transcript_label = QtWidgets.QLabel("Live transcript")
        self.transcript_box = QtWidgets.QPlainTextEdit()
        self.transcript_box.setReadOnly(True)

        self.answer_label = QtWidgets.QLabel("Assistant suggestions")
        self.answer_box = QtWidgets.QPlainTextEdit()
        self.answer_box.setReadOnly(True)

        for widget in [
            self.transcript_box,
            self.answer_box,
        ]:
            widget.setStyleSheet(
                "background: rgba(0, 0, 0, 170); color: #d9ffd9; "
                "border: 1px solid rgba(140, 255, 140, 130);"
            )
            font = QtGui.QFont("Consolas", 10)
            widget.setFont(font)

        layout.addWidget(self.transcript_label)
        layout.addWidget(self.transcript_box)
        layout.addWidget(self.answer_label)
        layout.addWidget(self.answer_box)
        self.setCentralWidget(container)

        self.transcript_history: List[str] = []
        self.setStyleSheet("QLabel { color: #8cff8c; font-weight: bold; }")

        self.toggle_visibility_signal.connect(self.toggle_visibility)
        self.clear_signal.connect(self.clear_buffers)
        self.append_transcript_signal.connect(self.append_transcript)
        self.update_suggestion_signal.connect(self.update_suggestion)

    def showEvent(self, event):
        super().showEvent(event)
        self.apply_screen_capture_protection()

    def apply_screen_capture_protection(self) -> None:
        hwnd = int(self.winId())
        user32 = ctypes.windll.user32
        result = user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        if result == 0:
            user32.SetWindowDisplayAffinity(hwnd, WDA_NONE)
            print("SetWindowDisplayAffinity unavailable (likely non-Windows environment).")

    @QtCore.pyqtSlot()
    def toggle_visibility(self) -> None:
        self.setVisible(not self.isVisible())

    @QtCore.pyqtSlot()
    def clear_buffers(self) -> None:
        self.transcript_history.clear()
        self.transcript_box.clear()
        self.answer_box.clear()

    def append_transcript(self, text: str) -> None:
        if not text:
            return
        self.transcript_history.append(text)
        self.transcript_box.appendPlainText(text)

    def update_suggestion(self, text: str) -> None:
        if text:
            self.answer_box.setPlainText(text)


class AssistantController:
    def __init__(self, ui: OverlayWindow, config: AppConfig):
        self.ui = ui
        self.config = config
        self.audio = AudioMixer(config)
        self.transcriber = Transcriber(config)
        self.responder = LLMResponder(config)
        self.context_history: List[str] = []
        self.worker = threading.Thread(target=self._pipeline_loop, daemon=True)
        self.capture_thread = threading.Thread(target=self.audio.start, daemon=True)

    def start(self) -> None:
        self.capture_thread.start()
        self.worker.start()

    def stop(self) -> None:
        self.audio.stop()

    def _pipeline_loop(self) -> None:
        while True:
            chunk = self.audio.output_queue.get()
            t0 = time.time()
            transcript = self.transcriber.transcribe(chunk)
            if transcript:
                self.context_history.append(transcript)
                self.ui.append_transcript_signal.emit(transcript)
                suggestion = self.responder.generate(self.context_history, transcript)
                self.ui.update_suggestion_signal.emit(suggestion)
                latency = time.time() - t0
                print(f"End-to-end latency: {latency:.2f}s")


class HotkeyListener:
    def __init__(self, ui: OverlayWindow):
        self.ui = ui
        self._listener = keyboard.GlobalHotKeys(
            {
                "<ctrl>+<shift>+h": self._toggle,
                "<ctrl>+<shift>+c": self._clear,
            }
        )

    def _toggle(self):
        self.ui.toggle_visibility_signal.emit()

    def _clear(self):
        self.ui.clear_signal.emit()

    def start(self):
        self._listener.start()


def main() -> None:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError("config.json not found. Copy and edit the provided template.")

    config = ConfigLoader.load(CONFIG_PATH)

    qt_app = QtWidgets.QApplication([])
    window = OverlayWindow(config)
    window.show()

    controller = AssistantController(window, config)
    hotkeys = HotkeyListener(window)

    controller.start()
    hotkeys.start()

    exit_code = qt_app.exec_()
    controller.stop()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
