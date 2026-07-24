from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from voice.errors import (
    TextToSpeechError,
    VoiceDependencyError,
)
from voice.models import SynthesisResult, TTSConfig
from voice.text_normalization import sanitize_for_speech
from voice.text_to_speech import TextToSpeech


PORTUGUESE_VOICES = (
    "pf_dora",
    "pm_alex",
    "pm_santa",
)


class KokoroTTS(TextToSpeech):
    """Síntese local pt-BR usando Kokoro e reprodução via sounddevice."""

    def __init__(self, config: TTSConfig | None = None) -> None:
        self.config = config or TTSConfig()
        self._pipeline: Any | None = None
        self._load_lock = threading.RLock()
        self._synthesis_lock = threading.Lock()
        self._playback_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    @staticmethod
    def available_voices() -> tuple[str, ...]:
        return PORTUGUESE_VOICES

    def preload(self) -> None:
        self._get_pipeline()

    def _get_pipeline(self) -> Any:
        with self._load_lock:
            if self._pipeline is not None:
                return self._pipeline

            try:
                from kokoro import KPipeline
            except ImportError as error:
                raise VoiceDependencyError(
                    "Instale kokoro e soundfile para usar o TTS."
                ) from error

            try:
                self._pipeline = KPipeline(
                    lang_code=self.config.lang_code
                )
            except Exception as error:
                raise TextToSpeechError(
                    "Não foi possível iniciar o Kokoro. "
                    "No Windows, confirme também a instalação do espeak-ng. "
                    f"Detalhes: {error}"
                ) from error

            return self._pipeline

    def synthesize(
        self,
        text: str,
        *,
        output_path: str | Path | None = None,
    ) -> SynthesisResult:
        content = sanitize_for_speech(text)
        if not content:
            raise ValueError("O texto para síntese não pode estar vazio.")

        if self.config.voice not in PORTUGUESE_VOICES:
            raise TextToSpeechError(
                "Voz pt-BR inválida. Use: " + ", ".join(PORTUGUESE_VOICES)
            )

        try:
            import numpy as np
        except ImportError as error:
            raise VoiceDependencyError(
                "Instale numpy para usar o Kokoro."
            ) from error

        pipeline = self._get_pipeline()
        chunks: list[Any] = []
        silence_samples = int(
            round(
                self.config.sample_rate
                * self.config.chunk_silence_seconds
            )
        )

        try:
            with self._synthesis_lock:
                generator = pipeline(
                    content,
                    voice=self.config.voice,
                    speed=self.config.speed,
                    split_pattern=r"\n+",
                )

                for _, _, raw_audio in generator:
                    audio = self._to_numpy(raw_audio)
                    if audio.size == 0:
                        continue
                    if chunks and silence_samples > 0:
                        chunks.append(
                            np.zeros(silence_samples, dtype=np.float32)
                        )
                    chunks.append(audio)
        except TextToSpeechError:
            raise
        except Exception as error:
            raise TextToSpeechError(
                f"Falha na síntese com Kokoro: {error}"
            ) from error

        if not chunks:
            raise TextToSpeechError("O Kokoro não gerou áudio.")

        combined = np.concatenate(chunks).astype(np.float32, copy=False)
        saved_path: Path | None = None
        if output_path is not None:
            saved_path = self._save_audio(combined, output_path)

        return SynthesisResult(
            audio=combined,
            sample_rate=self.config.sample_rate,
            duration_seconds=(
                float(combined.size) / self.config.sample_rate
            ),
            voice=self.config.voice,
            output_path=saved_path,
        )

    def speak(self, text: str) -> SynthesisResult:
        result = self.synthesize(text)

        try:
            import sounddevice as sd
        except ImportError as error:
            raise VoiceDependencyError(
                "Instale sounddevice para reproduzir o áudio."
            ) from error

        try:
            with self._playback_lock:
                sd.play(
                    result.audio,
                    samplerate=result.sample_rate,
                    device=self.config.output_device,
                    blocking=True,
                )
        except Exception as error:
            raise TextToSpeechError(
                f"Falha ao reproduzir a voz: {error}"
            ) from error

        return result

    def stop(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            return
        try:
            sd.stop()
        except Exception as error:
            raise TextToSpeechError(
                f"Não foi possível interromper o áudio: {error}"
            ) from error

    def _save_audio(self, audio: Any, output_path: str | Path) -> Path:
        try:
            import soundfile as sf
        except ImportError as error:
            raise VoiceDependencyError(
                "Instale soundfile para salvar o áudio."
            ) from error

        path = Path(output_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            sf.write(
                str(path),
                audio,
                self.config.sample_rate,
                subtype="PCM_16",
            )
        except Exception as error:
            raise TextToSpeechError(
                f"Falha ao salvar o áudio: {error}"
            ) from error
        return path

    @staticmethod
    def _to_numpy(raw_audio: Any) -> Any:
        try:
            import numpy as np
        except ImportError as error:
            raise VoiceDependencyError(
                "Instale numpy para usar o Kokoro."
            ) from error

        value = raw_audio
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()

        return np.asarray(value, dtype=np.float32).reshape(-1)

    def close(self) -> None:
        self.stop()
        with self._load_lock:
            self._pipeline = None
