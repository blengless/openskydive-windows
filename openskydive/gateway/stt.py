"""Gateway-side Speech-to-Text (STT) service.

Allows thin desktop/web clients in Gateway mode to configure **only the gateway
URL** and still get fast, accurate multilingual voice commands (even when the
gateway's vision backend is SGLang Qwen3-VL / UI-TARS without an audio tower).

Backends (selected automatically):
1. Remote OpenAI-compatible ``/audio/transcriptions`` when ``base_url`` is given.
2. Local offline ``faster-whisper`` (default ``base``, ``cpu``, ``int8`` so it
   uses **0 MiB GPU VRAM**, leaving the full GPU for SGLang/vLLM).
"""

from __future__ import annotations

import array
import asyncio
import importlib.util
import io
import logging
import threading
import time
import wave
from typing import Any

from ..providers.openai_compat import transcribe_openai_compat
from .streaming_asr import (
    SenseVoiceVadASR,
    SenseVoiceVadSession,
    SherpaStreamingASR,
    StreamingASRSession,
    sherpa_onnx_installed,
    wav_bytes_to_float32_16k as _wav_bytes_to_float32_16k,
)

logger = logging.getLogger("openskydive.gateway.stt")


def faster_whisper_installed() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


class GatewaySTT:
    """Thread-safe gateway STT engine (sherpa-onnx streaming, local faster-whisper, or remote Whisper API)."""

    def __init__(
        self,
        *,
        backend: str = "auto",  # "auto" | "sensevoice" | "sherpa" | "paraformer" | "whisper" | "local" | "remote" | "off"
        model: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        base_url: str = "",
        api_key: str = "",
        sherpa_dir: str = "",
    ) -> None:
        self.base_url = (base_url or "").strip()
        self.api_key = (api_key or "").strip()
        self.model_name = (model or "small").strip() or "small"
        self.device = (device or "cpu").strip() or "cpu"
        self.compute_type = (compute_type or ("int8" if self.device == "cpu" else "float16")).strip()
        self._lock = threading.Lock()
        self._whisper_model: Any = None
        self._sherpa_engine: SherpaStreamingASR | None = None
        self._sensevoice_engine: SenseVoiceVadASR | None = None
        self._sherpa_dir = (sherpa_dir or "").strip() or None

        req = (backend or "auto").strip().lower()
        if req == "off":
            self.mode = "off"
        elif req == "remote" or (req == "auto" and self.base_url):
            self.mode = "remote"
        elif req in {"sensevoice", "sherpa"} and sherpa_onnx_installed():
            self.mode = "sensevoice"
        elif req == "paraformer" and sherpa_onnx_installed():
            self.mode = "paraformer"
        elif req == "whisper" and faster_whisper_installed():
            self.mode = "local"
        elif req == "auto" and sherpa_onnx_installed():
            self.mode = "sensevoice"
        elif req in {"local", "auto"} and faster_whisper_installed():
            self.mode = "local"
        else:
            self.mode = "off"

    @property
    def available(self) -> bool:
        return self.mode in {"sensevoice", "paraformer", "local", "remote"}

    @property
    def supports_streaming(self) -> bool:
        return self.mode in {"sensevoice", "paraformer"}

    @property
    def backend_name(self) -> str:
        if self.mode == "remote":
            return f"remote:{self.model_name}"
        if self.mode == "sensevoice":
            return "sherpa-onnx:sensevoice-small-int8+silero-vad(cpu)"
        if self.mode == "paraformer":
            return "sherpa-onnx:streaming-paraformer-zh-en+silero-vad(cpu/int8)"
        if self.mode == "local":
            return f"faster-whisper:{self.model_name}({self.device}/{self.compute_type})"
        return "off"

    def _ensure_sensevoice_engine(self) -> SenseVoiceVadASR:
        if self._sensevoice_engine is not None:
            return self._sensevoice_engine
        with self._lock:
            if self._sensevoice_engine is None:
                self._sensevoice_engine = SenseVoiceVadASR(models_dir=self._sherpa_dir)
            return self._sensevoice_engine

    def _ensure_sherpa_engine(self) -> SherpaStreamingASR:
        if self._sherpa_engine is not None:
            return self._sherpa_engine
        with self._lock:
            if self._sherpa_engine is None:
                self._sherpa_engine = SherpaStreamingASR(models_dir=self._sherpa_dir)
            return self._sherpa_engine

    def create_stream_session(self) -> SenseVoiceVadSession | StreamingASRSession:
        """Create a per-WebSocket streaming ASR session (Silero VAD + SenseVoice or Paraformer)."""
        if self.mode == "sensevoice":
            return self._ensure_sensevoice_engine().create_session()
        if self.mode == "paraformer":
            return self._ensure_sherpa_engine().create_session()
        raise RuntimeError(f"Streaming ASR is unavailable in mode={self.mode!r}")

    def preload(self) -> bool:
        """Eagerly load local ASR weights so the first voice command is instant."""
        if self.mode == "sensevoice":
            return self._ensure_sensevoice_engine().preload()
        if self.mode == "paraformer":
            return self._ensure_sherpa_engine().preload()
        if self.mode == "local":
            self._ensure_local_model()
            return True
        return False

    def _ensure_local_model(self) -> Any:
        if self._whisper_model is not None:
            return self._whisper_model
        with self._lock:
            if self._whisper_model is not None:
                return self._whisper_model
            from faster_whisper import WhisperModel

            t0 = time.monotonic()
            logger.info(
                "Loading local faster-whisper model=%s device=%s compute_type=%s",
                self.model_name,
                self.device,
                self.compute_type,
            )
            self._whisper_model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            logger.info("Loaded faster-whisper in %d ms", int((time.monotonic() - t0) * 1000))
            return self._whisper_model

    def _transcribe_local_sync(self, audio_bytes: bytes, language: str = "") -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            model = self._ensure_local_model()
            lang = (language or "").strip() or None
            audio_input: Any = _wav_bytes_to_float32_16k(audio_bytes)
            duration_s = 0.0
            if audio_input is None:
                audio_input = io.BytesIO(audio_bytes)
            else:
                duration_s = len(audio_input) / 16000.0
            # Client HUD already applies energy VAD with pre-roll on short utterances;
            # double-VAD on short clips often clips the first syllable of Chinese commands.
            use_vad = duration_s == 0.0 or duration_s > 15.0
            initial_prompt = (
                "以下是中文电脑桌面操作语音指令，如打开软件、点击链接、向下滚动、输入文字、停止。"
                if (lang and lang.lower().startswith("zh"))
                else None
            )
            transcribe_kwargs: dict[str, Any] = {
                "language": lang,
                "beam_size": 2,
                "best_of": 2,
                "vad_filter": use_vad,
                "condition_on_previous_text": False,
                "no_speech_threshold": 0.65,
            }
            if use_vad:
                transcribe_kwargs["vad_parameters"] = {
                    "min_silence_duration_ms": 400,
                    "speech_pad_ms": 250,
                }
            if initial_prompt:
                transcribe_kwargs["initial_prompt"] = initial_prompt
            with self._lock:
                segments, info = model.transcribe(audio_input, **transcribe_kwargs)
                kept: list[str] = []
                for seg in segments:
                    seg_text = (seg.text or "").strip()
                    if not seg_text:
                        continue
                    no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                    if no_speech_prob > 0.78 and len(seg_text) <= 40:
                        continue
                    kept.append(seg_text)
                text = " ".join(kept).strip()
            ms = int(round((time.monotonic() - t0) * 1000))
            return {
                "ok": True,
                "status": 200,
                "latency_ms": ms,
                "text": text,
                "language": getattr(info, "language", lang or ""),
                "backend": self.backend_name,
            }
        except Exception as exc:  # noqa: BLE001
            ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("Local faster-whisper transcription failed: %s", exc)
            return {
                "ok": False,
                "status": 500,
                "latency_ms": ms,
                "text": "",
                "error": f"Local STT failed: {type(exc).__name__}: {exc}",
                "backend": self.backend_name,
            }

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "voice.wav",
        content_type: str = "audio/wav",
        language: str = "",
        model: str = "",
    ) -> dict[str, Any]:
        if not audio_bytes:
            return {"ok": False, "status": 400, "latency_ms": 0, "text": "", "error": "Empty audio payload."}
        if self.mode == "off":
            return {
                "ok": False,
                "status": 503,
                "latency_ms": 0,
                "text": "",
                "gateway_stt_unavailable": True,
                "error": "Gateway STT is not enabled (install faster-whisper or pass --stt-base-url).",
            }
        if self.mode == "remote":
            return await transcribe_openai_compat(
                base_url=self.base_url,
                api_key=self.api_key,
                audio_bytes=audio_bytes,
                filename=filename,
                content_type=content_type,
                model=(model or self.model_name or "whisper-1"),
                language=language,
            )
        if self.mode == "sensevoice":
            engine = self._ensure_sensevoice_engine()
            return await asyncio.to_thread(engine.transcribe_wav_sync, audio_bytes)
        if self.mode == "paraformer":
            engine = self._ensure_sherpa_engine()
            return await asyncio.to_thread(engine.transcribe_wav_sync, audio_bytes)
        return await asyncio.to_thread(self._transcribe_local_sync, audio_bytes, language)
