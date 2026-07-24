from __future__ import annotations

from typing import Any

from app.config import settings
from core.orchestrator import AlfredOrchestrator
from llm.ollama_client import OllamaError
from voice import (
    BargeInConfig,
    ContinuousVoiceConfig,
    ContinuousVoiceController,
    ContinuousVoiceState,
    VoiceError,
    VoiceService,
    VoiceTurnResult,
    create_default_voice_service,
)


HELP_TEXT = """
Comandos disponíveis:
  /ajuda          Mostra os comandos
  /voz            Executa um único turno de voz
  /voz-continua   Inicia conversa contínua com a palavra "Alfred"
  /limpar         Apaga o histórico permanente
  /sair           Encerra o Alfred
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


def _run_continuous_voice(
    alfred: AlfredOrchestrator,
    voice_service: VoiceService,
) -> None:
    last_state: ContinuousVoiceState | None = None

    def on_state(
        state: ContinuousVoiceState,
    ) -> None:
        nonlocal last_state

        if state == last_state:
            return

        last_state = state

        labels = {
            ContinuousVoiceState.WAITING_WAKE_WORD: (
                'Aguardando a palavra "Alfred"...'
            ),
            ContinuousVoiceState.LISTENING: "Ouvindo...",
            ContinuousVoiceState.THINKING: "Pensando...",
            ContinuousVoiceState.SPEAKING: "Falando...",
            ContinuousVoiceState.INTERRUPTED: (
                "Fala interrompida. Ouvindo novamente..."
            ),
            ContinuousVoiceState.ERROR: "Erro na conversa contínua.",
        }

        label = labels.get(state)
        if label:
            print(
                f"\n[voz] {label}"
            )

    def on_result(
        result: VoiceTurnResult,
    ) -> None:
        print(
            f"\nVocê (voz): {result.transcription.text}"
        )
        print(
            f"\nAlfred: {result.response}"
        )

    def on_error(
        error: Exception,
    ) -> None:
        print(
            f"\nAlfred: Erro no sistema de voz: {error}"
        )

    controller = ContinuousVoiceController(
        voice_service,
        alfred.ask,
        config=ContinuousVoiceConfig(
            require_wake_word=True,
            active_window_seconds=30.0,
            speak_responses=True,
            barge_in_enabled=True,
        ),
        barge_in_config=BargeInConfig(
            grace_seconds=0.5,
            threshold=0.008,
            active_blocks_required=2,
        ),
        on_state=on_state,
        on_result=on_result,
        on_error=on_error,
    )

    print(
        '\nAlfred: Conversa contínua iniciada. '
        'Diga "Alfred" seguido do pedido. '
        "Depois da primeira resposta, você pode continuar "
        "sem repetir a palavra por 30 segundos."
    )
    print(
        "Alfred: Fale durante a resposta para interrompê-la."
    )

    try:
        controller.start()
        input(
            "\nPressione Enter para encerrar a conversa contínua.\n"
        )
    finally:
        controller.stop(
            wait=True,
            timeout_seconds=25.0,
        )
        print(
            "\nAlfred: Conversa contínua encerrada."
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

            if command in {
                "/voz",
            }:
                try:
                    voice_service = _get_voice_service(
                        voice_service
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

            if command in {
                "/voz-continua",
                "/voz-contínua",
            }:
                try:
                    voice_service = _get_voice_service(
                        voice_service
                    )
                    _run_continuous_voice(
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
                        f"a conversa contínua. Motivo: {error}"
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
