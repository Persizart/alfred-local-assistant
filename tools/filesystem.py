from pathlib import Path


class FileSystemError(RuntimeError):
    """Erro ao acessar arquivos locais."""


class FileSystemTool:
    TEXT_EXTENSIONS = {
        ".txt",
        ".md",
        ".py",
        ".json",
        ".csv",
        ".html",
        ".css",
        ".js",
        ".ts",
        ".yaml",
        ".yml",
        ".xml",
        ".log",
        ".ini",
        ".toml",
    }

    def __init__(self, max_file_size_mb: int = 5) -> None:
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024

        home = Path.home()

        self.allowed_roots = [
            home / "Desktop",
            home / "Documents",
            home / "Downloads",
        ]

    def _resolve_safe_path(self, raw_path: str) -> Path:
        path = Path(raw_path).expanduser().resolve()

        is_allowed = any(
            path == root.resolve()
            or root.resolve() in path.parents
            for root in self.allowed_roots
            if root.exists()
        )

        if not is_allowed:
            raise FileSystemError(
                "O acesso está permitido somente nas pastas "
                "Desktop, Documents e Downloads."
            )

        return path

    def list_directory(self, raw_path: str) -> str:
        path = self._resolve_safe_path(raw_path)

        if not path.exists():
            raise FileSystemError("A pasta informada não existe.")

        if not path.is_dir():
            raise FileSystemError("O caminho informado não é uma pasta.")

        items = sorted(
            path.iterdir(),
            key=lambda item: (not item.is_dir(), item.name.lower()),
        )

        if not items:
            return "A pasta está vazia."

        lines: list[str] = []

        for item in items:
            item_type = "PASTA" if item.is_dir() else "ARQUIVO"
            lines.append(f"[{item_type}] {item.name}")

        return "\n".join(lines)

    def read_text_file(self, raw_path: str) -> str:
        path = self._resolve_safe_path(raw_path)

        if not path.exists():
            raise FileSystemError("O arquivo informado não existe.")

        if not path.is_file():
            raise FileSystemError("O caminho informado não é um arquivo.")

        if path.suffix.lower() not in self.TEXT_EXTENSIONS:
            raise FileSystemError(
                f"O formato {path.suffix or 'sem extensão'} "
                "ainda não é permitido para leitura."
            )

        file_size = path.stat().st_size

        if file_size > self.max_file_size_bytes:
            raise FileSystemError(
                "O arquivo é maior que o limite permitido de "
                f"{self.max_file_size_bytes // (1024 * 1024)} MB."
            )

        try:
            return path.read_text(encoding="utf-8")

        except UnicodeDecodeError:
            try:
                return path.read_text(encoding="latin-1")
            except UnicodeDecodeError as error:
                raise FileSystemError(
                    "Não foi possível identificar a codificação do arquivo."
                ) from error

        except OSError as error:
            raise FileSystemError(
                f"Não foi possível ler o arquivo: {error}"
            ) from error
