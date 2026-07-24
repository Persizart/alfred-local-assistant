from __future__ import annotations

from typing import Any

from app.config import settings
from core.orchestrator import AlfredOrchestrator
from llm.ollama_client import OllamaError
from voice import (
    VoiceError,
    VoiceService,
    create_default_voice_service,
)


HELP_TEXT = """
Comandos disponíveis:
  /ajuda   Mostra os comandos
  /voz     Escuta uma fala, envia ao Alfred e responde com o Kokoro
  /limpar  Apaga o histórico permanente
  /sair    Encerra o Alfred
""".strip()


def _close_safely(resource: Any | None) -> None:
    if resource is None:
        return

    close = getattr(
        resource,
        "close",
        None,
    )

    if not callable(close):
        return

    try:
        close()

    except Exception:
        pass


def _get_voice_service(
    current: VoiceService | None,
) -> VoiceService:
    if current is not None:
        return current

    print(
        "\nAlfred: Inicializando o sistema de voz. "
        "A primeira execução pode demorar um pouco."
    )

    return create_default_voice_service()


def _run_voice_turn(
    alfred: AlfredOrchestrator,
    voice_service: VoiceService,
) -> None:
    print(
        "\nAlfred: Fale agora. "
        "A gravação termina quando você ficar em silêncio."
    )

    transcription = voice_service.listen_once()

    print(
        f"\nVocê (voz): {transcription.text}"
    )

    response = alfred.ask(
        transcription.text
    )

    print(
        f"\nAlfred: {response}"
    )

    voice_service.speak(
        response
    )


def main() -> None:
    alfred = AlfredOrchestrator(
        settings
    )
    voice_service: VoiceService | None = None

    print("=" * 50)
    print(
        f"{settings.app_name} iniciado"
    )
    print(
        f"Modelo: {settings.model_name}"
    )
    print(
        "Digite /ajuda para visualizar os comandos."
    )
    print("=" * 50)

    try:
        while True:
            try:
                message = input(
                    "\nVocê: "
                ).strip()

            except (
                KeyboardInterrupt,
                EOFError,
            ):
                print(
                    "\n\nAlfred: Até mais!"
                )
                break

            if not message:
                continue

            command = message.casefold()

            if command in {
                "/sair",
                "sair",
                "exit",
                "quit",
            }:
                print(
                    "\nAlfred: Até mais!"
                )
                break

            if command == "/ajuda":
                print(
                    f"\n{HELP_TEXT}"
                )
                continue

            if command == "/limpar":
                confirmation = input(
                    "Apagar todo o histórico do Alfred? [s/N]: "
                ).strip().casefold()

                if confirmation == "s":
                    alfred.clear_memory()
                    print(
                        "Alfred: Histórico apagado."
                    )

                else:
                    print(
                        "Alfred: Operação cancelada."
                    )

                continue

            if command == "/voz":
                try:
                    voice_service = (
                        _get_voice_service(
                            voice_service
                        )
                    )

                    _run_voice_turn(
                        alfred,
                        voice_service,
                    )

                except VoiceError as error:
                    print(
                        f"\nAlfred: Erro no sistema de voz: {error}"
                    )

                except OllamaError as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                except Exception as error:
                    print(
                        "\nAlfred: Não foi possível concluir "
                        f"o turno de voz. Motivo: {error}"
                    )

                continue

            try:
                response = alfred.ask(
                    message
                )

                print(
                    f"\nAlfred: {response}"
                )

            except OllamaError as error:
                print(
                    f"\nAlfred: {error}"
                )

            except Exception as error:
                print(
                    "\nAlfred: Não foi possível concluir "
                    f"a solicitação. Motivo: {error}"
                )

    finally:
        _close_safely(
            voice_service
        )
        _close_safely(
            alfred
        )


if __name__ == "__main__":
    main()