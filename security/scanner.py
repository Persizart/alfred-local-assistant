from __future__ import annotations

import hashlib
import math
import mimetypes
from dataclasses import dataclass
from pathlib import Path


class ScannerError(RuntimeError):
    """Erro durante a análise de segurança do arquivo."""


@dataclass(slots=True)
class ScanResult:
    path: str
    file_name: str
    size_bytes: int
    sha256: str
    detected_type: str
    risk_level: str
    risk_score: int
    indicators: list[str]

    def format_report(self) -> str:
        indicators_text = (
            "\n".join(f"- {item}" for item in self.indicators)
            if self.indicators
            else "- Nenhum indicador suspeito básico foi encontrado."
        )

        return (
            f"Arquivo: {self.file_name}\n"
            f"Caminho: {self.path}\n"
            f"Tamanho: {self.size_bytes} bytes\n"
            f"Tipo estimado: {self.detected_type}\n"
            f"SHA-256: {self.sha256}\n"
            f"Nível de risco: {self.risk_level}\n"
            f"Pontuação heurística: {self.risk_score}/100\n\n"
            f"Indicadores:\n{indicators_text}\n\n"
            "Observação: esta é uma análise heurística local. "
            "Ela não substitui um antivírus."
        )


class SecurityScanner:
    SUSPICIOUS_EXTENSIONS = {
        ".exe",
        ".dll",
        ".scr",
        ".com",
        ".bat",
        ".cmd",
        ".ps1",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".hta",
        ".msi",
        ".jar",
        ".reg",
        ".lnk",
    }

    SCRIPT_EXTENSIONS = {
        ".bat",
        ".cmd",
        ".ps1",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".hta",
        ".py",
    }

    DECEPTIVE_EXTENSIONS = {
        ".pdf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".txt",
    }

    SUSPICIOUS_TEXT_PATTERNS = {
        "powershell -enc": "PowerShell codificado",
        "frombase64string": "decodificação Base64",
        "invoke-expression": "execução dinâmica com Invoke-Expression",
        "iex(": "atalho de Invoke-Expression",
        "downloadstring": "download remoto via script",
        "downloadfile": "download remoto de arquivo",
        "wscript.shell": "execução por Windows Script Host",
        "shell.application": "automação do shell do Windows",
        "cmd.exe /c": "execução de comando pelo cmd.exe",
        "reg add": "alteração do Registro do Windows",
        "schtasks": "criação ou modificação de tarefa agendada",
        "startup": "possível referência à inicialização automática",
        "subprocess.run": "execução de processo externo",
        "os.system(": "execução de comando pelo sistema operacional",
    }

    def __init__(
        self,
        max_file_size_mb: int = 100,
        sample_size_bytes: int = 1_000_000,
    ) -> None:
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self.sample_size_bytes = sample_size_bytes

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
            raise ScannerError(
                "A análise está permitida somente nas pastas "
                "Desktop, Documents e Downloads."
            )

        if not path.exists():
            raise ScannerError("O arquivo informado não existe.")

        if not path.is_file():
            raise ScannerError("O caminho informado não é um arquivo.")

        return path

    @staticmethod
    def _calculate_sha256(path: Path) -> str:
        digest = hashlib.sha256()

        try:
            with path.open("rb") as file:
                while chunk := file.read(1024 * 1024):
                    digest.update(chunk)

        except OSError as error:
            raise ScannerError(
                f"Não foi possível calcular o hash: {error}"
            ) from error

        return digest.hexdigest()

    def _read_sample(self, path: Path) -> bytes:
        try:
            with path.open("rb") as file:
                return file.read(self.sample_size_bytes)

        except OSError as error:
            raise ScannerError(
                f"Não foi possível ler o arquivo: {error}"
            ) from error

    @staticmethod
    def _calculate_entropy(data: bytes) -> float:
        if not data:
            return 0.0

        frequencies = [0] * 256

        for byte in data:
            frequencies[byte] += 1

        entropy = 0.0
        data_length = len(data)

        for frequency in frequencies:
            if frequency == 0:
                continue

            probability = frequency / data_length
            entropy -= probability * math.log2(probability)

        return entropy

    @staticmethod
    def _detect_magic_type(data: bytes, suffix: str) -> str:
        if data.startswith(b"MZ"):
            return "Executável do Windows (PE/MZ)"

        if data.startswith(b"%PDF"):
            return "Documento PDF"

        if data.startswith(b"PK\x03\x04"):
            return "Arquivo ZIP ou formato baseado em ZIP"

        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "Imagem PNG"

        if data.startswith(b"\xff\xd8\xff"):
            return "Imagem JPEG"

        if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
            return "Imagem GIF"

        mime_type, _ = mimetypes.guess_type(f"arquivo{suffix}")

        return mime_type or "Tipo desconhecido"

    @staticmethod
    def _has_double_extension(path: Path) -> bool:
        suffixes = [suffix.lower() for suffix in path.suffixes]

        return (
            len(suffixes) >= 2
            and suffixes[-2] in SecurityScanner.DECEPTIVE_EXTENSIONS
            and suffixes[-1] in SecurityScanner.SUSPICIOUS_EXTENSIONS
        )

    def scan(self, raw_path: str) -> ScanResult:
        path = self._resolve_safe_path(raw_path)
        file_size = path.stat().st_size

        if file_size > self.max_file_size_bytes:
            raise ScannerError(
                "O arquivo ultrapassa o limite de análise de "
                f"{self.max_file_size_bytes // (1024 * 1024)} MB."
            )

        suffix = path.suffix.lower()
        sample = self._read_sample(path)
        detected_type = self._detect_magic_type(sample, suffix)
        entropy = self._calculate_entropy(sample)

        score = 0
        indicators: list[str] = []

        if suffix in self.SUSPICIOUS_EXTENSIONS:
            score += 20
            indicators.append(
                f"Extensão que pode executar código: {suffix}"
            )

        if self._has_double_extension(path):
            score += 35
            indicators.append(
                "Nome com extensão dupla potencialmente enganosa."
            )

        if sample.startswith(b"MZ") and suffix not in {
            ".exe",
            ".dll",
            ".scr",
            ".com",
        }:
            score += 45
            indicators.append(
                "O conteúdo parece ser executável, "
                "mas a extensão não corresponde."
            )

        if entropy >= 7.5 and len(sample) >= 4096:
            score += 15
            indicators.append(
                f"Entropia elevada ({entropy:.2f}), "
                "possivelmente conteúdo compactado, cifrado ou ofuscado."
            )

        if suffix in self.SCRIPT_EXTENSIONS:
            decoded_text = sample.decode(
                "utf-8",
                errors="ignore",
            ).lower()

            for pattern, description in self.SUSPICIOUS_TEXT_PATTERNS.items():
                if pattern in decoded_text:
                    score += 10
                    indicators.append(
                        f"Padrão encontrado: {description}."
                    )

        score = min(score, 100)

        if score >= 70:
            risk_level = "ALTO"
        elif score >= 35:
            risk_level = "MÉDIO"
        elif score > 0:
            risk_level = "BAIXO"
        else:
            risk_level = "NÃO IDENTIFICADO"

        return ScanResult(
            path=str(path),
            file_name=path.name,
            size_bytes=file_size,
            sha256=self._calculate_sha256(path),
            detected_type=detected_type,
            risk_level=risk_level,
            risk_score=score,
            indicators=indicators,
        )
