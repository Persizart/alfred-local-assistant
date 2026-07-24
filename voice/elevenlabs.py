from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from voice.errors import TextToSpeechError, VoiceDependencyError
from voice.models import ElevenLabsTTSConfig, SynthesisResult
from voice.text_normalization import sanitize_for_speech
from voice.text_to_speech import TextToSpeech


class ElevenLabsTTS(TextToSpeech):
    def __init__(self, config: ElevenLabsTTSConfig | None = None) -> None:
        self.config = config or ElevenLabsTTSConfig()
        self._client: Any | None = None
        self._client_lock = threading.RLock()
        self._synthesis_lock = threading.Lock()
        self._playback_lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return bool(
            (self.config.api_key or "").strip()
            and self.config.voice_id.strip()
        )

    def preload(self) -> None:
        if not self.configured:
            return
        self._get_client()

    def _get_client(self) -> Any:
        with self._client_lock:
            if self._client is not None:
                return self._client
            try:
                import httpx
            except ImportError as error:
                raise VoiceDependencyError(
                    "Instale httpx para usar a voz da ElevenLabs."
                ) from error
            self._client = httpx.Client(
                base_url=self.config.base_url.rstrip("/"),
                timeout=self.config.timeout_seconds,
            )
            return self._client

    def synthesize(
        self,
        text: str,
        *,
        output_path: str | Path | None = None,
    ) -> SynthesisResult:
        content = sanitize_for_speech(text)
        if not content:
            raise ValueError("O texto para síntese não pode estar vazio.")
        if not self.configured:
            raise TextToSpeechError(
                "A voz ElevenLabs ainda não foi configurada."
            )
        try:
            import numpy as np
        except ImportError as error:
            raise VoiceDependencyError(
                "Instale numpy para usar a voz da ElevenLabs."
            ) from error

        payload = {
            "text": content,
            "model_id": self.config.model_id,
            "language_code": self.config.language_code,
            "voice_settings": {
                "stability": self.config.stability,
                "similarity_boost": self.config.similarity_boost,
                "style": self.config.style,
                "use_speaker_boost": self.config.use_speaker_boost,
                "speed": self.config.speed,
            },
        }
        try:
            with self._synthesis_lock:
                response = self._get_client().post(
                    f"/v1/text-to-speech/{self.config.voice_id.strip()}",
                    params={"output_format": self.config.output_format},
                    headers={
                        "xi-api-key": str(self.config.api_key),
                        "Accept": "audio/pcm",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                response.raise_for_status()
        except Exception as error:
            status_code = getattr(
                getattr(error, "response", None),
                "status_code",
                None,
            )
            if status_code == 401:
                message = "A chave da ElevenLabs foi recusada."
            elif status_code == 429:
                message = "Os créditos ou o limite da ElevenLabs foram atingidos."
            elif status_code:
                message = f"A ElevenLabs respondeu com o código {status_code}."
            else:
                message = "A ElevenLabs está indisponível no momento."
            raise TextToSpeechError(message) from error

        audio = np.frombuffer(response.content, dtype="<i2")
        if audio.size == 0:
            raise TextToSpeechError("A ElevenLabs não gerou áudio.")
        audio = audio.astype(np.float32) / 32768.0
        saved_path: Path | None = None
        if output_path is not None:
            saved_path = self._save_audio(audio, output_path)
        return SynthesisResult(
            audio=audio,
            sample_rate=self.config.sample_rate,
            duration_seconds=float(audio.size) / self.config.sample_rate,
            voice=self.config.voice_id,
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

    def close(self) -> None:
        self.stop()
        with self._client_lock:
            if self._client is not None:
                self._client.close()
                self._client = None
