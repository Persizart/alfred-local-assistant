from __future__ import annotations

from voice.activity import (
    SpeechActivityConfig,
    SpeechActivityDetector,
)
from voice.audio import AudioRecorder
from voice.barge_in import (
    BargeInConfig,
    BargeInMonitor,
)
from voice.continuous import (
    ContinuousVoiceConfig,
    ContinuousVoiceController,
    ContinuousVoiceState,
)
from voice.controller import (
    VoiceController,
    VoiceControllerState,
)
from voice.errors import (
    AudioCaptureError,
    AudioDeviceError,
    SpeechToTextError,
    TextToSpeechError,
    VoiceControllerError,
    VoiceDependencyError,
    VoiceError,
)
from voice.elevenlabs import ElevenLabsTTS
from voice.fallback_tts import PrimaryFallbackTTS
from voice.models import (
    AudioConfig,
    ElevenLabsTTSConfig,
    STTConfig,
    SynthesisResult,
    TTSConfig,
    TranscriptionResult,
    TranscriptionSegment,
    VoiceTurnResult,
)
from voice.service import VoiceService
from voice.speech_to_text import SpeechToText
from voice.stt import FasterWhisperSTT
from voice.text_to_speech import TextToSpeech
from voice.tts import KokoroTTS, PORTUGUESE_VOICES
from voice.wake_word import (
    WakeWordDetector,
    WakeWordMatch,
)


def create_default_tts(
    *,
    provider: str = "elevenlabs",
    tts_config: TTSConfig | None = None,
    elevenlabs_config: ElevenLabsTTSConfig | None = None,
) -> TextToSpeech:
    kokoro = KokoroTTS(tts_config)
    if provider.strip().casefold() == "kokoro":
        return kokoro
    return PrimaryFallbackTTS(
        ElevenLabsTTS(elevenlabs_config),
        kokoro,
    )


def create_default_voice_service(
    *,
    audio_config: AudioConfig | None = None,
    stt_config: STTConfig | None = None,
    tts_config: TTSConfig | None = None,
    tts_provider: str = "elevenlabs",
    elevenlabs_config: ElevenLabsTTSConfig | None = None,
) -> VoiceService:
    return VoiceService(
        recorder=AudioRecorder(audio_config),
        stt=FasterWhisperSTT(stt_config),
        tts=create_default_tts(
            provider=tts_provider,
            tts_config=tts_config,
            elevenlabs_config=elevenlabs_config,
        ),
    )


def create_continuous_voice_controller(
    handler,
    *,
    service: VoiceService | None = None,
    config: ContinuousVoiceConfig | None = None,
    wake_word_detector: WakeWordDetector | None = None,
    barge_in_config: BargeInConfig | None = None,
    on_state=None,
    on_transcription=None,
    on_result=None,
    on_error=None,
) -> ContinuousVoiceController:
    voice_service = (
        service
        if service is not None
        else create_default_voice_service()
    )

    return ContinuousVoiceController(
        voice_service,
        handler,
        config=config,
        wake_word_detector=wake_word_detector,
        barge_in_config=barge_in_config,
        on_state=on_state,
        on_transcription=on_transcription,
        on_result=on_result,
        on_error=on_error,
    )


__all__ = [
    "AudioCaptureError",
    "AudioConfig",
    "AudioDeviceError",
    "AudioRecorder",
    "BargeInConfig",
    "BargeInMonitor",
    "ContinuousVoiceConfig",
    "ContinuousVoiceController",
    "ContinuousVoiceState",
    "ElevenLabsTTS",
    "ElevenLabsTTSConfig",
    "FasterWhisperSTT",
    "KokoroTTS",
    "PORTUGUESE_VOICES",
    "PrimaryFallbackTTS",
    "STTConfig",
    "SpeechActivityConfig",
    "SpeechActivityDetector",
    "SpeechToText",
    "SpeechToTextError",
    "SynthesisResult",
    "TTSConfig",
    "TextToSpeech",
    "TextToSpeechError",
    "TranscriptionResult",
    "TranscriptionSegment",
    "VoiceController",
    "VoiceControllerError",
    "VoiceControllerState",
    "VoiceDependencyError",
    "VoiceError",
    "VoiceService",
    "VoiceTurnResult",
    "WakeWordDetector",
    "WakeWordMatch",
    "create_continuous_voice_controller",
    "create_default_voice_service",
    "create_default_tts",
]
