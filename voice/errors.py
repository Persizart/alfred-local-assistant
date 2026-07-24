from __future__ import annotations


class VoiceError(RuntimeError):
    """Erro base do subsistema de voz do Alfred."""


class VoiceDependencyError(VoiceError):
    """Uma dependência opcional de voz não está disponível."""


class AudioDeviceError(VoiceError):
    """Falha ao consultar ou abrir um dispositivo de áudio."""


class AudioCaptureError(VoiceError):
    """Falha durante a captura de áudio."""


class SpeechToTextError(VoiceError):
    """Falha durante a transcrição de fala para texto."""


class TextToSpeechError(VoiceError):
    """Falha durante a síntese ou reprodução de texto em fala."""


class VoiceControllerError(VoiceError):
    """Falha no controle de uma sessão de voz."""