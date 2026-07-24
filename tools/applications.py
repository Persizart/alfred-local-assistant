from __future__ import annotations

import difflib
import os
import re
import shutil
import subprocess
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath


class ApplicationError(RuntimeError):
    """Erro ao localizar, validar ou abrir um aplicativo."""


@dataclass(frozen=True, slots=True)
class ApplicationCandidate:
    name: str
    target: str
    source: str


@dataclass(slots=True)
class ApplicationResult:
    application: str
    resolved_name: str
    target: str
    source: str
    process_id: int | None
    started: bool

    def format_report(self) -> str:
        process_text = (
            str(self.process_id)
            if self.process_id is not None
            else "(não disponível)"
        )

        return (
            f"Aplicativo solicitado: {self.application}\n"
            f"Aplicativo localizado: {self.resolved_name}\n"
            f"Destino: {self.target}\n"
            f"Origem: {self.source}\n"
            f"Abertura solicitada: "
            f"{'sim' if self.started else 'não'}\n"
            f"PID: {process_text}"
        )


class ApplicationTool:
    """
    Localiza e abre aplicativos instalados no Windows.

    A ferramenta não deve ser usada para abrir:

    - terminais;
    - interpretadores;
    - editores do Registro;
    - ferramentas administrativas sensíveis;
    - scripts;
    - arquivos de lote;
    - protocolos desconhecidos.

    Para execução de comandos ou código, devem ser usadas as
    ferramentas controladas do Alfred.
    """

    SENSITIVE_APPLICATIONS = {
        "cmd",
        "cmd exe",
        "prompt de comando",
        "powershell",
        "powershell exe",
        "windows powershell",
        "pwsh",
        "terminal",
        "windows terminal",
        "regedit",
        "editor do registro",
        "registro do windows",
        "wsl",
        "bash",
        "python",
        "python exe",
        "node",
        "node js",
        "script host",
        "gerenciador de discos",
        "diskpart",
        "editor de politica de grupo",
        "servicos do windows",
    }

    SENSITIVE_NAME_TOKENS = {
        "cmd",
        "powershell",
        "pwsh",
        "regedit",
        "terminal",
        "diskpart",
        "wscript",
        "cscript",
        "mshta",
        "rundll32",
        "certutil",
        "bitsadmin",
        "schtasks",
        "bcdedit",
        "vssadmin",
        "wbadmin",
        "wsl",
        "bash",
    }

    BLOCKED_EXECUTABLE_NAMES = {
        "cmd.exe",
        "powershell.exe",
        "powershell_ise.exe",
        "pwsh.exe",
        "wt.exe",
        "openconsole.exe",
        "conhost.exe",
        "regedit.exe",
        "reg.exe",
        "wscript.exe",
        "cscript.exe",
        "mshta.exe",
        "rundll32.exe",
        "installutil.exe",
        "msbuild.exe",
        "certutil.exe",
        "bitsadmin.exe",
        "schtasks.exe",
        "sc.exe",
        "net.exe",
        "net1.exe",
        "netsh.exe",
        "wmic.exe",
        "diskpart.exe",
        "diskmgmt.msc",
        "bcdedit.exe",
        "takeown.exe",
        "icacls.exe",
        "vssadmin.exe",
        "wbadmin.exe",
        "format.com",
        "cipher.exe",
        "wevtutil.exe",
        "auditpol.exe",
        "secedit.exe",
        "gpupdate.exe",
        "gpresult.exe",
        "runas.exe",
        "at.exe",
        "ftp.exe",
        "tftp.exe",
        "telnet.exe",
        "ssh.exe",
        "bash.exe",
        "wsl.exe",
        "wslhost.exe",
        "python.exe",
        "pythonw.exe",
        "py.exe",
        "node.exe",
        "deno.exe",
        "bun.exe",
        "ruby.exe",
        "perl.exe",
        "php.exe",
        "java.exe",
        "javaw.exe",
        "jscript.exe",
        "msiexec.exe",
        "setup.exe",
    }

    BLOCKED_FILE_EXTENSIONS = {
        ".bat",
        ".cmd",
        ".ps1",
        ".psm1",
        ".psd1",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".hta",
        ".msc",
        ".cpl",
        ".com",
        ".scr",
        ".reg",
        ".inf",
        ".jar",
        ".py",
        ".pyw",
        ".rb",
        ".pl",
        ".php",
        ".sh",
    }

    ALLOWED_APPLICATION_EXTENSIONS = {
        ".exe",
        ".lnk",
        ".appref-ms",
    }

    ALLOWED_PROTOCOL_SCHEMES = {
        "http",
        "https",
        "ms-settings",
        "ms-windows-store",
        "steam",
        "spotify",
        "discord",
    }

    TRUSTED_SHORTCUT_SOURCES = {
        "Menu Iniciar",
        "Windows",
        "Pasta de instalação",
    }

    def __init__(self) -> None:
        self._application_index: dict[
            str,
            list[ApplicationCandidate],
        ] = {}

        self._index_created = False

        self._built_in_applications = {
            "bloco de notas": ApplicationCandidate(
                name="Bloco de Notas",
                target="notepad.exe",
                source="Windows",
            ),
            "notepad": ApplicationCandidate(
                name="Bloco de Notas",
                target="notepad.exe",
                source="Windows",
            ),
            "calculadora": ApplicationCandidate(
                name="Calculadora",
                target="calc.exe",
                source="Windows",
            ),
            "calc": ApplicationCandidate(
                name="Calculadora",
                target="calc.exe",
                source="Windows",
            ),
            "explorador": ApplicationCandidate(
                name="Explorador de Arquivos",
                target="explorer.exe",
                source="Windows",
            ),
            "explorador de arquivos": ApplicationCandidate(
                name="Explorador de Arquivos",
                target="explorer.exe",
                source="Windows",
            ),
            "paint": ApplicationCandidate(
                name="Paint",
                target="mspaint.exe",
                source="Windows",
            ),
            "gerenciador de tarefas": ApplicationCandidate(
                name="Gerenciador de Tarefas",
                target="taskmgr.exe",
                source="Windows",
            ),
            "configurações": ApplicationCandidate(
                name="Configurações do Windows",
                target="ms-settings:",
                source="Protocolo do Windows",
            ),
            "configuracoes": ApplicationCandidate(
                name="Configurações do Windows",
                target="ms-settings:",
                source="Protocolo do Windows",
            ),
            "loja": ApplicationCandidate(
                name="Microsoft Store",
                target="ms-windows-store:",
                source="Protocolo do Windows",
            ),
            "microsoft store": ApplicationCandidate(
                name="Microsoft Store",
                target="ms-windows-store:",
                source="Protocolo do Windows",
            ),
            "steam": ApplicationCandidate(
                name="Steam",
                target="steam://open/main",
                source="Protocolo Steam",
            ),
        }

    @staticmethod
    def _normalize(
        value: str,
    ) -> str:
        value = unicodedata.normalize(
            "NFKD",
            value,
        )

        value = "".join(
            character
            for character in value
            if not unicodedata.combining(
                character
            )
        )

        value = value.casefold()

        value = re.sub(
            r"[^a-z0-9]+",
            " ",
            value,
        )

        return " ".join(
            value.split()
        )

    @staticmethod
    def _clean_registry_target(
        value: str,
    ) -> str:
        value = os.path.expandvars(
            value.strip()
        )

        if value.startswith('"'):
            closing_quote = value.find(
                '"',
                1,
            )

            if closing_quote > 1:
                return value[
                    1:closing_quote
                ]

        executable_match = re.search(
            r"^(.+?\.exe)",
            value,
            flags=re.IGNORECASE,
        )

        if executable_match:
            return (
                executable_match
                .group(1)
                .strip('" ')
            )

        return value.strip(
            '" '
        )

    @staticmethod
    def _protocol_scheme(
        target: str,
    ) -> str | None:
        """
        Retorna o protocolo do destino.

        Caminhos como C:\\Programa\\app.exe não devem ser confundidos
        com um protocolo chamado "c".
        """

        stripped_target = target.strip()

        if re.match(
            r"^[A-Za-z]:[\\/]",
            stripped_target,
        ):
            return None

        if stripped_target.startswith(
            ("\\\\", "//")
        ):
            return None

        match = re.match(
            r"^([a-z][a-z0-9+.-]*):",
            stripped_target,
            flags=re.IGNORECASE,
        )

        if match is None:
            return None

        return match.group(
            1
        ).casefold()

    @classmethod
    def _is_sensitive_name(
        cls,
        value: str,
    ) -> bool:
        normalized = cls._normalize(
            value
        )

        if normalized in cls.SENSITIVE_APPLICATIONS:
            return True

        tokens = set(
            normalized.split()
        )

        return bool(
            tokens
            & cls.SENSITIVE_NAME_TOKENS
        )

    @classmethod
    def _validate_application_name(
        cls,
        application: str,
    ) -> str:
        normalized = cls._normalize(
            application
        )

        if not normalized:
            raise ApplicationError(
                "O nome do aplicativo não pode estar vazio."
            )

        if cls._is_sensitive_name(
            application
        ):
            raise ApplicationError(
                "Aplicativos de terminal, interpretação de código "
                "ou administração não podem ser abertos diretamente "
                "por esta ferramenta. Use a execução controlada "
                "do Alfred."
            )

        return normalized

    @classmethod
    def _validate_executable_name(
        cls,
        target: str,
    ) -> None:
        cleaned_target = target.strip().strip('"')
        # Caminhos Windows precisam ser interpretados como Windows mesmo
        # quando os testes são executados em Linux/macOS.
        target_path = (
            PureWindowsPath(cleaned_target)
            if "\\" in cleaned_target or re.match(r"^[A-Za-z]:", cleaned_target)
            else Path(cleaned_target)
        )

        executable_name = target_path.name.casefold()

        if (
            executable_name
            in cls.BLOCKED_EXECUTABLE_NAMES
        ):
            raise ApplicationError(
                "O destino localizado é um executável sensível "
                f"e foi bloqueado: {executable_name}. "
                "Use a ferramenta controlada apropriada do Alfred."
            )

    @classmethod
    def _validate_candidate(
        cls,
        candidate: ApplicationCandidate,
    ) -> None:
        """
        Valida o candidato depois da resolução.

        Essa segunda validação impede que um caminho completo, uma
        entrada do Registro ou um resultado do PATH contorne o bloqueio
        aplicado ao nome solicitado pelo usuário.
        """

        if cls._is_sensitive_name(
            candidate.name
        ):
            raise ApplicationError(
                "O aplicativo localizado pertence a uma categoria "
                "sensível e não pode ser aberto por esta ferramenta."
            )

        target = os.path.expandvars(
            os.path.expanduser(
                candidate.target.strip().strip('"')
            )
        )

        if not target:
            raise ApplicationError(
                "O destino do aplicativo está vazio."
            )

        scheme = cls._protocol_scheme(
            target
        )

        if scheme is not None:
            if (
                scheme
                not in cls.ALLOWED_PROTOCOL_SCHEMES
            ):
                raise ApplicationError(
                    "O protocolo localizado não é permitido: "
                    f"{scheme}."
                )

            return

        cls._validate_executable_name(
            target
        )

        target_path = Path(
            target
        )

        suffix = (
            target_path.suffix
            .casefold()
        )

        if suffix in cls.BLOCKED_FILE_EXTENSIONS:
            raise ApplicationError(
                "Scripts, arquivos de lote e ferramentas "
                "administrativas não podem ser iniciados por "
                "esta ferramenta."
            )

        if (
            suffix == ".lnk"
            and candidate.source
            not in cls.TRUSTED_SHORTCUT_SOURCES
        ):
            raise ApplicationError(
                "Atalhos informados por caminho direto não são "
                "abertos por segurança. Use um aplicativo localizado "
                "pelo Menu Iniciar."
            )

        if (
            suffix == ".appref-ms"
            and candidate.source
            not in cls.TRUSTED_SHORTCUT_SOURCES
        ):
            raise ApplicationError(
                "Referências de aplicativo informadas por caminho "
                "direto não são permitidas."
            )

        if target_path.exists():
            try:
                resolved_path = target_path.resolve(
                    strict=True
                )

            except OSError as error:
                raise ApplicationError(
                    "Não foi possível validar o caminho real "
                    f"do aplicativo: {error}"
                ) from error

            if resolved_path.is_dir():
                return

            cls._validate_executable_name(
                str(resolved_path)
            )

            resolved_suffix = (
                resolved_path.suffix
                .casefold()
            )

            if (
                resolved_suffix
                in cls.BLOCKED_FILE_EXTENSIONS
            ):
                raise ApplicationError(
                    "O caminho real aponta para um tipo de arquivo "
                    "bloqueado."
                )

            if (
                resolved_suffix
                and resolved_suffix
                not in cls.ALLOWED_APPLICATION_EXTENSIONS
            ):
                raise ApplicationError(
                    "O caminho informado não aponta para um "
                    "aplicativo permitido."
                )

        elif (
            suffix
            and suffix
            not in cls.ALLOWED_APPLICATION_EXTENSIONS
        ):
            raise ApplicationError(
                "O destino localizado não possui um formato "
                "de aplicativo permitido."
            )

    def _add_candidate(
        self,
        candidate: ApplicationCandidate,
    ) -> None:
        normalized_name = self._normalize(
            candidate.name
        )

        if not normalized_name:
            return

        candidates = (
            self._application_index
            .setdefault(
                normalized_name,
                [],
            )
        )

        if candidate not in candidates:
            candidates.append(
                candidate
            )

    @staticmethod
    def _start_menu_directories() -> list[Path]:
        directories: list[Path] = []

        app_data = os.getenv(
            "APPDATA"
        )

        program_data = os.getenv(
            "PROGRAMDATA"
        )

        if app_data:
            directories.append(
                Path(app_data)
                / "Microsoft"
                / "Windows"
                / "Start Menu"
                / "Programs"
            )

        if program_data:
            directories.append(
                Path(program_data)
                / "Microsoft"
                / "Windows"
                / "Start Menu"
                / "Programs"
            )

        return directories

    def _index_start_menu(
        self,
    ) -> None:
        allowed_extensions = {
            ".lnk",
            ".appref-ms",
            ".exe",
        }

        for directory in (
            self._start_menu_directories()
        ):
            if not directory.exists():
                continue

            try:
                entries = directory.rglob(
                    "*"
                )

                for entry in entries:
                    try:
                        if not entry.is_file():
                            continue

                        if (
                            entry.suffix.casefold()
                            not in allowed_extensions
                        ):
                            continue

                        self._add_candidate(
                            ApplicationCandidate(
                                name=entry.stem,
                                target=str(entry),
                                source="Menu Iniciar",
                            )
                        )

                    except OSError:
                        continue

            except OSError:
                continue

    def _index_registry_app_paths(
        self,
    ) -> None:
        if os.name != "nt":
            return

        try:
            import winreg

        except ImportError:
            return

        registry_locations = [
            (
                winreg.HKEY_CURRENT_USER,
                (
                    r"Software\Microsoft\Windows"
                    r"\CurrentVersion\App Paths"
                ),
            ),
            (
                winreg.HKEY_LOCAL_MACHINE,
                (
                    r"Software\Microsoft\Windows"
                    r"\CurrentVersion\App Paths"
                ),
            ),
        ]

        registry_views = list(
            {
                0,
                getattr(
                    winreg,
                    "KEY_WOW64_64KEY",
                    0,
                ),
                getattr(
                    winreg,
                    "KEY_WOW64_32KEY",
                    0,
                ),
            }
        )

        for (
            registry_root,
            registry_path,
        ) in registry_locations:
            for registry_view in registry_views:
                access = (
                    winreg.KEY_READ
                    | registry_view
                )

                try:
                    parent_key = winreg.OpenKey(
                        registry_root,
                        registry_path,
                        0,
                        access,
                    )

                except OSError:
                    continue

                try:
                    index = 0

                    while True:
                        try:
                            subkey_name = (
                                winreg.EnumKey(
                                    parent_key,
                                    index,
                                )
                            )

                        except OSError:
                            break

                        index += 1
                        subkey = None

                        try:
                            subkey = winreg.OpenKey(
                                parent_key,
                                subkey_name,
                                0,
                                access,
                            )

                            target, _ = (
                                winreg.QueryValueEx(
                                    subkey,
                                    None,
                                )
                            )

                        except OSError:
                            continue

                        finally:
                            if subkey is not None:
                                try:
                                    subkey.Close()

                                except OSError:
                                    pass

                        target_text = (
                            self._clean_registry_target(
                                str(target)
                            )
                        )

                        if not target_text:
                            continue

                        display_name = Path(
                            subkey_name
                        ).stem

                        self._add_candidate(
                            ApplicationCandidate(
                                name=display_name,
                                target=target_text,
                                source=(
                                    "Registro do Windows"
                                ),
                            )
                        )

                finally:
                    try:
                        parent_key.Close()

                    except OSError:
                        pass

    def _index_common_paths(
        self,
    ) -> None:
        candidate_paths: list[Path] = []

        local_app_data = os.getenv(
            "LOCALAPPDATA"
        )

        program_files = os.getenv(
            "ProgramFiles"
        )

        program_files_x86 = os.getenv(
            "ProgramFiles(x86)"
        )

        if local_app_data:
            candidate_paths.extend(
                [
                    (
                        Path(local_app_data)
                        / "Programs"
                        / "Microsoft VS Code"
                        / "Code.exe"
                    ),
                    (
                        Path(local_app_data)
                        / "Google"
                        / "Chrome"
                        / "Application"
                        / "chrome.exe"
                    ),
                ]
            )

        if program_files:
            candidate_paths.extend(
                [
                    (
                        Path(program_files)
                        / "Microsoft VS Code"
                        / "Code.exe"
                    ),
                    (
                        Path(program_files)
                        / "Google"
                        / "Chrome"
                        / "Application"
                        / "chrome.exe"
                    ),
                    (
                        Path(program_files)
                        / "Mozilla Firefox"
                        / "firefox.exe"
                    ),
                    (
                        Path(program_files)
                        / "Steam"
                        / "steam.exe"
                    ),
                ]
            )

        if program_files_x86:
            candidate_paths.extend(
                [
                    (
                        Path(program_files_x86)
                        / "Microsoft VS Code"
                        / "Code.exe"
                    ),
                    (
                        Path(program_files_x86)
                        / "Google"
                        / "Chrome"
                        / "Application"
                        / "chrome.exe"
                    ),
                    (
                        Path(program_files_x86)
                        / "Mozilla Firefox"
                        / "firefox.exe"
                    ),
                    (
                        Path(program_files_x86)
                        / "Steam"
                        / "steam.exe"
                    ),
                ]
            )

        for path in candidate_paths:
            if not path.exists():
                continue

            self._add_candidate(
                ApplicationCandidate(
                    name=path.stem,
                    target=str(path),
                    source="Pasta de instalação",
                )
            )

    def refresh_index(
        self,
    ) -> None:
        self._application_index.clear()

        for candidate in (
            self._built_in_applications.values()
        ):
            self._add_candidate(
                candidate
            )

        self._index_start_menu()
        self._index_registry_app_paths()
        self._index_common_paths()

        self._index_created = True

    def _ensure_index(
        self,
    ) -> None:
        if not self._index_created:
            self.refresh_index()

    def _candidate_from_existing_path(
        self,
        application: str,
    ) -> ApplicationCandidate | None:
        expanded = os.path.expandvars(
            os.path.expanduser(
                application
                .strip()
                .strip('"')
            )
        )

        path = Path(
            expanded
        )

        try:
            exists = path.exists()

        except OSError:
            return None

        if not exists:
            return None

        try:
            resolved_path = path.resolve(
                strict=True
            )

        except OSError as error:
            raise ApplicationError(
                "Não foi possível resolver o caminho "
                f"informado: {error}"
            ) from error

        return ApplicationCandidate(
            name=(
                resolved_path.stem
                or resolved_path.name
            ),
            target=str(
                resolved_path
            ),
            source="Caminho informado",
        )

    def _candidate_from_path_environment(
        self,
        application: str,
    ) -> ApplicationCandidate | None:
        possible_names = [
            application,
            application.replace(
                " ",
                "",
            ),
            f"{application}.exe",
            (
                f"{application.replace(' ', '')}"
                ".exe"
            ),
        ]

        for possible_name in possible_names:
            executable = shutil.which(
                possible_name
            )

            if executable:
                return ApplicationCandidate(
                    name=Path(
                        executable
                    ).stem,
                    target=executable,
                    source="PATH do sistema",
                )

        return None

    def _find_candidate(
        self,
        application: str,
    ) -> ApplicationCandidate:
        normalized = (
            self._validate_application_name(
                application
            )
        )

        path_candidate = (
            self._candidate_from_existing_path(
                application
            )
        )

        if path_candidate:
            return path_candidate

        built_in = (
            self._built_in_applications.get(
                application
                .strip()
                .casefold()
            )
        )

        if built_in:
            return built_in

        path_environment_candidate = (
            self._candidate_from_path_environment(
                application
            )
        )

        if path_environment_candidate:
            return path_environment_candidate

        self._ensure_index()

        exact_candidates = (
            self._application_index.get(
                normalized
            )
        )

        if exact_candidates:
            return exact_candidates[0]

        containing_candidates: list[
            ApplicationCandidate
        ] = []

        requested_tokens = set(
            normalized.split()
        )

        for (
            indexed_name,
            candidates,
        ) in self._application_index.items():
            indexed_tokens = set(
                indexed_name.split()
            )

            if (
                requested_tokens
                and requested_tokens.issubset(
                    indexed_tokens
                )
            ):
                containing_candidates.extend(
                    candidates
                )

        unique_containing = list(
            dict.fromkeys(
                containing_candidates
            )
        )

        if len(
            unique_containing
        ) == 1:
            return unique_containing[0]

        scored_candidates: list[
            tuple[
                float,
                ApplicationCandidate,
            ]
        ] = []

        for (
            indexed_name,
            candidates,
        ) in self._application_index.items():
            score = difflib.SequenceMatcher(
                None,
                normalized,
                indexed_name,
            ).ratio()

            if score < 0.72:
                continue

            for candidate in candidates:
                scored_candidates.append(
                    (
                        score,
                        candidate,
                    )
                )

        scored_candidates.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        if scored_candidates:
            (
                best_score,
                best_candidate,
            ) = scored_candidates[0]

            second_score = (
                scored_candidates[1][0]
                if len(scored_candidates) > 1
                else 0.0
            )

            if (
                best_score >= 0.84
                and (
                    (
                        best_score
                        - second_score
                    )
                    >= 0.05
                    or best_score >= 0.95
                )
            ):
                return best_candidate

        suggestions: list[str] = []

        for (
            _,
            candidate,
        ) in scored_candidates[:5]:
            if (
                candidate.name
                not in suggestions
            ):
                suggestions.append(
                    candidate.name
                )

        if suggestions:
            suggestion_text = ", ".join(
                suggestions
            )

            raise ApplicationError(
                "Não encontrei exatamente "
                f"'{application}'. "
                "Resultados parecidos: "
                f"{suggestion_text}"
            )

        raise ApplicationError(
            "Não foi possível localizar o aplicativo "
            f"'{application}'. Verifique se ele está "
            "instalado ou informe o caminho completo."
        )

    @staticmethod
    def _open_with_windows(
        target: str,
    ) -> None:
        if (
            os.name != "nt"
            or not hasattr(
                os,
                "startfile",
            )
        ):
            raise ApplicationError(
                "A abertura de atalhos depende do Windows."
            )

        try:
            os.startfile(
                target
            )

        except OSError as error:
            raise ApplicationError(
                "O Windows não conseguiu abrir "
                f"o destino: {error}"
            ) from error

    def _launch_candidate(
        self,
        candidate: ApplicationCandidate,
        argument: str | None,
    ) -> tuple[int | None, bool]:
        # Defesa em profundidade: valida novamente imediatamente
        # antes da abertura.
        self._validate_candidate(
            candidate
        )

        target = candidate.target

        scheme = self._protocol_scheme(
            target
        )

        target_path = Path(
            target
        )

        target_suffix = (
            target_path.suffix
            .casefold()
        )

        shortcut_extensions = {
            ".lnk",
            ".appref-ms",
        }

        if (
            scheme is not None
            or target_suffix
            in shortcut_extensions
            or target_path.is_dir()
        ):
            if argument:
                raise ApplicationError(
                    "Esse tipo de aplicativo, protocolo "
                    "ou atalho não aceita um arquivo ou "
                    "pasta adicional."
                )

            self._open_with_windows(
                target
            )

            return None, True

        command = [
            target
        ]

        if argument:
            expanded_argument = (
                os.path.expandvars(
                    os.path.expanduser(
                        argument
                        .strip()
                        .strip('"')
                    )
                )
            )

            if not expanded_argument:
                raise ApplicationError(
                    "O argumento adicional está vazio."
                )

            command.append(
                expanded_argument
            )

        try:
            process = subprocess.Popen(
                command,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(
                    subprocess,
                    "CREATE_NEW_PROCESS_GROUP",
                    0,
                ),
            )

        except OSError as error:
            raise ApplicationError(
                "Não foi possível abrir o aplicativo: "
                f"{error}"
            ) from error

        time.sleep(
            0.3
        )

        return (
            process.pid,
            True,
        )

    def open(
        self,
        application: str,
        argument: str | None = None,
    ) -> ApplicationResult:
        application = application.strip()

        if not application:
            raise ApplicationError(
                "O nome do aplicativo não pode estar vazio."
            )

        candidate = self._find_candidate(
            application
        )

        # Validação obrigatória após a descoberta do destino.
        self._validate_candidate(
            candidate
        )

        (
            process_id,
            started,
        ) = self._launch_candidate(
            candidate,
            argument,
        )

        return ApplicationResult(
            application=application,
            resolved_name=candidate.name,
            target=candidate.target,
            source=candidate.source,
            process_id=process_id,
            started=started,
        )

    def available_applications(
        self,
    ) -> list[str]:
        self._ensure_index()

        names: set[str] = set()

        for candidates in (
            self._application_index.values()
        ):
            for candidate in candidates:
                try:
                    self._validate_candidate(
                        candidate
                    )

                except ApplicationError:
                    continue

                names.add(
                    candidate.name
                )

        return sorted(
            names,
            key=str.casefold,
        )