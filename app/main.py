from app.config import settings
from core.orchestrator import AlfredOrchestrator
from llm.ollama_client import OllamaError
from security.defender import DefenderError
from security.scanner import ScannerError
from tools.filesystem import FileSystemError
from tools.terminal import (
    TerminalConfirmationRequired,
    TerminalError,
    TerminalPermissionError,
)


MAX_ANALYSIS_CHARS = 12_000

HELP_TEXT = """
Comandos disponíveis:

  /ajuda
      Mostra esta lista.

  /listar CAMINHO
      Lista os arquivos e pastas de um diretório.

  /ler CAMINHO_DO_ARQUIVO
      Exibe o conteúdo de um arquivo de texto.

  /analisar CAMINHO_DO_ARQUIVO
      Lê o arquivo e pede ao Alfred para analisá-lo.

  /verificar CAMINHO_DO_ARQUIVO
      Faz uma análise heurística local sem executar o arquivo.

  /defender CAMINHO
      Verifica um arquivo ou pasta com o Microsoft Defender.

  /seguranca CAMINHO_DO_ARQUIVO
      Combina a análise heurística com o Microsoft Defender.

  /executar COMANDO
      Executa um comando no PowerShell com controle de permissões.
      Comandos de risco exigem confirmação.
      Comandos críticos são bloqueados.

  /limpar
      Apaga o histórico permanente das conversas.

  /sair
      Encerra o Alfred.

RAG em linguagem natural:

  Mostre o status do RAG.

  Indexe o arquivo README.md.

  Indexe a pasta C:\\Users\\alexp\\Documents\\meus-documentos.

  Liste os documentos indexados.

  Pesquise nos meus documentos informações sobre Python.

  Responda usando meus documentos: o que é o Alfred?

  Remova o arquivo README.md do índice.

  Limpe o índice vetorial.
""".strip()


def extract_argument(
    message: str,
    command: str,
) -> str:
    argument = message[
        len(command):
    ].strip()

    if (
        len(argument) >= 2
        and argument[0] == argument[-1]
        and argument[0] in {'"', "'"}
    ):
        return argument[1:-1]

    return argument


def confirm_command(
    command: str,
    reason: str,
) -> bool:
    print(
        "\nAlfred: Este comando exige confirmação."
    )

    print(
        f"Comando: {command}"
    )

    print(
        f"Motivo: {reason}"
    )

    confirmation = input(
        "Digite AUTORIZAR para executar: "
    ).strip()

    return confirmation == "AUTORIZAR"


def main() -> None:
    alfred = AlfredOrchestrator(
        settings
    )

    try:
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

            command = message.lower()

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

            if command.startswith(
                "/executar"
            ):
                terminal_command = extract_argument(
                    message,
                    "/executar",
                )

                if not terminal_command:
                    print(
                        "\nAlfred: Informe o comando "
                        "que deseja executar.\n"
                        "Exemplo: /executar python --version"
                    )

                    continue

                try:
                    report = alfred.run_command(
                        terminal_command,
                    )

                    print(
                        "\nAlfred — resultado do comando:\n\n"
                        f"{report}"
                    )

                except (
                    TerminalConfirmationRequired
                ) as error:
                    authorized = confirm_command(
                        error.command,
                        error.reason,
                    )

                    if not authorized:
                        print(
                            "\nAlfred: Execução cancelada "
                            "pelo usuário."
                        )

                        continue

                    try:
                        report = alfred.run_command(
                            error.command,
                            confirmed=True,
                        )

                        print(
                            "\nAlfred — resultado do comando:\n\n"
                            f"{report}"
                        )

                    except (
                        TerminalPermissionError
                    ) as second_error:
                        print(
                            f"\nAlfred: {second_error}"
                        )

                    except (
                        TerminalError
                    ) as second_error:
                        print(
                            f"\nAlfred: {second_error}"
                        )

                except (
                    TerminalPermissionError
                ) as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                except TerminalError as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                continue

            if command.startswith(
                "/listar"
            ):
                path = extract_argument(
                    message,
                    "/listar",
                )

                if not path:
                    print(
                        "\nAlfred: Informe o caminho da pasta.\n"
                        "Exemplo: /listar "
                        "C:\\Users\\alexp\\Documents"
                    )

                    continue

                try:
                    result = alfred.list_directory(
                        path
                    )

                    print(
                        f"\nAlfred:\n{result}"
                    )

                except FileSystemError as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                continue

            if command.startswith(
                "/seguranca"
            ):
                path = extract_argument(
                    message,
                    "/seguranca",
                )

                if not path:
                    print(
                        "\nAlfred: Informe o caminho do arquivo.\n"
                        "Exemplo: /seguranca "
                        "C:\\Users\\alexp\\Downloads\\arquivo.exe"
                    )

                    continue

                try:
                    report = (
                        alfred.full_security_scan(
                            path
                        )
                    )

                    print(
                        "\nAlfred — análise completa "
                        "de segurança:\n\n"
                        f"{report}"
                    )

                except (
                    ScannerError,
                    DefenderError,
                ) as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                continue

            if command.startswith(
                "/defender"
            ):
                path = extract_argument(
                    message,
                    "/defender",
                )

                if not path:
                    print(
                        "\nAlfred: Informe o caminho "
                        "do arquivo ou pasta.\n"
                        "Exemplo: /defender "
                        "C:\\Users\\alexp\\Downloads\\arquivo.exe"
                    )

                    continue

                try:
                    report = alfred.defender_scan(
                        path
                    )

                    print(
                        "\nAlfred — relatório do "
                        "Microsoft Defender:\n\n"
                        f"{report}"
                    )

                except DefenderError as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                continue

            if command.startswith(
                "/verificar"
            ):
                path = extract_argument(
                    message,
                    "/verificar",
                )

                if not path:
                    print(
                        "\nAlfred: Informe o caminho do arquivo.\n"
                        "Exemplo: /verificar "
                        "C:\\Users\\alexp\\Downloads\\arquivo.exe"
                    )

                    continue

                try:
                    report = alfred.scan_file(
                        path
                    )

                    print(
                        "\nAlfred — relatório de segurança:\n\n"
                        f"{report}"
                    )

                except ScannerError as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                continue

            if command.startswith(
                "/analisar"
            ):
                path = extract_argument(
                    message,
                    "/analisar",
                )

                if not path:
                    print(
                        "\nAlfred: Informe o caminho do arquivo.\n"
                        "Exemplo: /analisar "
                        "C:\\Users\\alexp\\Documents\\arquivo.txt"
                    )

                    continue

                try:
                    content = alfred.read_file(
                        path
                    )

                    truncated = (
                        len(content)
                        > MAX_ANALYSIS_CHARS
                    )

                    analysis_content = content[
                        :MAX_ANALYSIS_CHARS
                    ]

                    prompt = (
                        "Analise o arquivo localizado em: "
                        f"{path}\n\n"
                        "Explique:\n"
                        "1. O objetivo ou assunto principal.\n"
                        "2. Os pontos mais importantes.\n"
                        "3. Possíveis erros, riscos ou melhorias.\n"
                        "4. Um resumo final objetivo.\n\n"
                        "Conteúdo do arquivo:\n"
                        f"{analysis_content}"
                    )

                    if truncated:
                        prompt += (
                            "\n\nAviso: o conteúdo foi limitado "
                            "aos primeiros "
                            f"{MAX_ANALYSIS_CHARS} caracteres."
                        )

                    response = alfred.ask(
                        prompt
                    )

                    print(
                        "\nAlfred — análise:\n\n"
                        f"{response}"
                    )

                except FileSystemError as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                except OllamaError as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                continue

            if command.startswith(
                "/ler"
            ):
                path = extract_argument(
                    message,
                    "/ler",
                )

                if not path:
                    print(
                        "\nAlfred: Informe o caminho do arquivo.\n"
                        "Exemplo: /ler "
                        "C:\\Users\\alexp\\Documents\\arquivo.txt"
                    )

                    continue

                try:
                    content = alfred.read_file(
                        path
                    )

                    print(
                        "\nAlfred — conteúdo do arquivo:\n\n"
                        f"{content}"
                    )

                except FileSystemError as error:
                    print(
                        f"\nAlfred: {error}"
                    )

                continue

            if command == "/limpar":
                confirmation = input(
                    "Apagar todo o histórico do Alfred? [s/N]: "
                ).strip().lower()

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
                    "\nAlfred: Ocorreu um erro inesperado: "
                    f"{error}"
                )

    finally:
        try:
            alfred.close()

        except Exception as error:
            print(
                "\nAlfred: Aviso ao encerrar recursos: "
                f"{error}"
            )


if __name__ == "__main__":
    main()