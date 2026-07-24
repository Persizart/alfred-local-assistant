from __future__ import annotations

from pathlib import Path
from typing import Callable

from voice.audio import AudioRecorder
from voice.errors import VoiceControllerError
from voice.models import (
    SynthesisResult,
    TranscriptionResult,
    VoiceTurnResult,
)
from voice.speech_to_text import SpeechToText
from voice.text_to_speech import TextToSpeech
from voice.text_normalization import sanitize_for_speech


class VoiceService:
    """Coordena microfone, transcrição, resposta e fala."""

    def __init__(
        self,
        recorder: AudioRecorder,
        stt: SpeechToText,
        tts: TextToSpeech,
    ) -> None:
        self.recorder = recorder
        self.stt = stt
        self.tts = tts

    def preload(self) -> None:
        self.stt.preload()
        self.tts.preload()

    def listen_once(self) -> TranscriptionResult:
        audio = self.recorder.record_until_silence()
        result = self.stt.transcribe(audio)
        if not result.text.strip():
            raise VoiceControllerError(
                "Nenhuma fala reconhecível foi encontrada."
            )
        return result

    def transcribe_file(self, audio_path: str | Path) -> TranscriptionResult:
        return self.stt.transcribe(audio_path)

    def speak(self, text: str) -> SynthesisResult:
        content = sanitize_for_speech(text)
        if not content:
            raise ValueError("O texto para síntese não pode estar vazio.")
        return self.tts.speak(content)

    def replace_tts(self, tts: TextToSpeech) -> None:
        previous = self.tts
        try:
            previous.stop()
        except Exception:
            pass
        self.tts = tts
        try:
            previous.close()
        except Exception:
            pass

    def process_once(
        self,
        handler: Callable[[str], str],
        *,
        speak_response: bool = True,
    ) -> VoiceTurnResult:
        transcription = self.listen_once()
        response = str(handler(transcription.text)).strip()

        if speak_response and response:
            self.speak(response)

        return VoiceTurnResult(
            transcription=transcription,
            response=response,
        )

    def stop_speaking(self) -> None:
        self.tts.stop()

    def close(self) -> None:
        try:
            self.tts.close()
        finally:
            self.stt.close()
