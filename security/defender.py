from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class DefenderError(RuntimeError):
    """Erro ao executar uma verificação com o Microsoft Defender."""


@dataclass(slots=True)
class DefenderScanResult:
    path: str
    status: str
    return_code: int
    output: str

    def format_report(self) -> str:
        output_text = self.output.strip()

        if not output_text:
            output_text = "O Microsoft Defender não retornou detalhes adicionais."

        return (
            f"Caminho analisado: {self.path}\n"
            f"Status: {self.status}\n"
            f"Código de retorno: {self.return_code}\n\n"
            f"Saída do Microsoft Defender:\n{output_text}\n\n"
            "Observação: a verificação foi executada sem remediação "
            "automática. Nenhum arquivo foi apagado ou colocado em "
            "quarentena por este comando."
        )


class DefenderScanner:
    def __init__(self, timeout_seconds: int = 300) -> None:
        self.timeout_seconds = timeout_seconds

        home = Path.home()

        self.allowed_roots = [
            home / "Desktop",
            home / "Documents",
            home / "Downloads",
        ]

    def _resolve_safe_path(self, raw_path: str) -> Path:
        path = Path(raw_path).expanduser().resolve()

        is_allowed = any(
            path == root.resolve() or root.resolve() in path.parents
            for root in self.allowed_roots
            if root.exists()
        )

        if not is_allowed:
            raise DefenderError(
                "A verificação está permitida somente nas pastas "
                "Desktop, Documents e Downloads."
            )

        if not path.exists():
            raise DefenderError(
                "O arquivo ou pasta informado não existe."
            )

        return path

    @staticmethod
    def _version_key(path: Path) -> tuple[int, ...]:
        numbers = re.findall(r"\d+", path.name)

        if not numbers:
            return (0,)

        return tuple(int(number) for number in numbers)

    def _find_mpcmdrun(self) -> Path:
        program_data = Path(
            os.environ.get("ProgramData", r"C:\ProgramData")
        )

        platform_root = (
            program_data
            / "Microsoft"
            / "Windows Defender"
            / "Platform"
        )

        candidates: list[Path] = []

        if platform_root.exists():
            platform_folders = sorted(
                (
                    folder
                    for folder in platform_root.iterdir()
                    if folder.is_dir()
                ),
                key=self._version_key,
                reverse=True,
            )

            for folder in platform_folders:
                executable = folder / "MpCmdRun.exe"

                if executable.exists():
                    candidates.append(executable)

        program_files = Path(
            os.environ.get("ProgramFiles", r"C:\Program Files")
        )

        fallback = (
            program_files
            / "Windows Defender"
            / "MpCmdRun.exe"
        )

        if fallback.exists():
            candidates.append(fallback)

        if not candidates:
            raise DefenderError(
                "Não foi possível localizar o MpCmdRun.exe "
                "do Microsoft Defender."
            )

        return candidates[0]

    @staticmethod
    def _interpret_status(return_code: int) -> str:
        if return_code == 0:
            return "VERIFICAÇÃO CONCLUÍDA"

        if return_code == 2:
            return (
                "ATENÇÃO: possível ameaça encontrada, "
                "ação necessária ou erro na verificação"
            )

        return "ERRO AO EXECUTAR A VERIFICAÇÃO"

    def scan(self, raw_path: str) -> DefenderScanResult:
        path = self._resolve_safe_path(raw_path)
        executable = self._find_mpcmdrun()

        command = [
            str(executable),
            "-Scan",
            "-ScanType",
            "3",
            "-File",
            str(path),
            "-DisableRemediation",
        ]

        try:
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
                shell=False,
                creationflags=getattr(
                    subprocess,
                    "CREATE_NO_WINDOW",
                    0,
                ),
            )

        except subprocess.TimeoutExpired as error:
            raise DefenderError(
                "A verificação ultrapassou o limite de tempo."
            ) from error

        except PermissionError as error:
            raise DefenderError(
                "O Windows bloqueou a execução. Talvez seja necessário "
                "abrir o VS Code como administrador."
            ) from error

        except OSError as error:
            raise DefenderError(
                f"Não foi possível executar o Microsoft Defender: {error}"
            ) from error

        combined_output = "\n".join(
            part.strip()
            for part in (process.stdout, process.stderr)
            if part and part.strip()
        )

        return DefenderScanResult(
            path=str(path),
            status=self._interpret_status(process.returncode),
            return_code=process.returncode,
            output=combined_output,
        )