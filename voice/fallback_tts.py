from __future__ import annotations

from pathlib import Path

from voice.errors import TextToSpeechError, VoiceDependencyError
from voice.models import SynthesisResult
from voice.text_to_speech import TextToSpeech


class PrimaryFallbackTTS(TextToSpeech):
    def __init__(self, primary: TextToSpeech, fallback: TextToSpeech) -> None:
        self.primary = primary
        self.fallback = fallback
        self.last_provider = "primary"
        self.last_primary_error = ""

    def preload(self) -> None:
        try:
            self.primary.preload()
        except (TextToSpeechError, VoiceDependencyError) as error:
            self.last_primary_error = str(error)
            self.fallback.preload()

    def synthesize(
        self,
        text: str,
        *,
        output_path: str | Path | None = None,
    ) -> SynthesisResult:
        try:
            result = self.primary.synthesize(text, output_path=output_path)
            self.last_provider = "primary"
            self.last_primary_error = ""
            return result
        except (TextToSpeechError, VoiceDependencyError) as error:
            self.last_provider = "fallback"
            self.last_primary_error = str(error)
            return self.fallback.synthesize(text, output_path=output_path)

    def speak(self, text: str) -> SynthesisResult:
        try:
            result = self.primary.speak(text)
            self.last_provider = "primary"
            self.last_primary_error = ""
            return result
        except (TextToSpeechError, VoiceDependencyError) as error:
            self.last_provider = "fallback"
            self.last_primary_error = str(error)
            return self.fallback.speak(text)

    def stop(self) -> None:
        for engine in (self.primary, self.fallback):
            try:
                engine.stop()
            except (TextToSpeechError, VoiceDependencyError):
                pass

    def close(self) -> None:
        for engine in (self.primary, self.fallback):
            try:
                engine.close()
            except Exception:
                pass
