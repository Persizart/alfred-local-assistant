from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


class DataAgentError(RuntimeError):
    """Erro ao analisar dados locais."""


@dataclass(frozen=True, slots=True)
class NumericSummary:
    column: str
    count: int
    minimum: float
    maximum: float
    mean: float
    median: float

    def format_report(self) -> str:
        return (
            f"{self.column}: quantidade={self.count}, "
            f"mínimo={self.minimum:g}, máximo={self.maximum:g}, "
            f"média={self.mean:g}, mediana={self.median:g}"
        )


@dataclass(frozen=True, slots=True)
class DataAnalysis:
    file_path: str
    format_name: str
    row_count: int
    column_count: int
    columns: tuple[str, ...]
    missing_values: tuple[tuple[str, int], ...]
    numeric_summaries: tuple[NumericSummary, ...]
    preview_rows: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]

    def format_report(self) -> str:
        columns_text = (
            ", ".join(self.columns)
            if self.columns
            else "(nenhuma coluna)"
        )

        missing_text = (
            "\n".join(
                f"- {column}: {count}"
                for column, count in self.missing_values
            )
            if self.missing_values
            else "- Nenhum valor ausente identificado."
        )

        numeric_text = (
            "\n".join(
                f"- {summary.format_report()}"
                for summary in self.numeric_summaries
            )
            if self.numeric_summaries
            else "- Nenhuma coluna numérica identificada."
        )

        preview_text = (
            "\n".join(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    default=str,
                )
                for row in self.preview_rows
            )
            if self.preview_rows
            else "(sem linhas para exibir)"
        )

        warnings_text = (
            "\n".join(
                f"- {warning}"
                for warning in self.warnings
            )
            if self.warnings
            else "- Nenhum alerta."
        )

        return (
            f"Arquivo: {self.file_path}\n"
            f"Formato: {self.format_name}\n"
            f"Linhas: {self.row_count}\n"
            f"Colunas: {self.column_count}\n"
            f"Nomes das colunas: {columns_text}\n\n"
            f"Valores ausentes:\n{missing_text}\n\n"
            f"Resumo numérico:\n{numeric_text}\n\n"
            f"Prévia:\n{preview_text}\n\n"
            f"Alertas:\n{warnings_text}"
        )


class DataAgent:
    """
    Analisa arquivos tabulares locais sem modificar o conteúdo original.

    Formatos suportados:
    - CSV;
    - TSV;
    - JSON contendo lista de objetos;
    - JSONL/NDJSON contendo um objeto por linha.

    O agente não executa fórmulas, macros ou código contido nos arquivos.
    """

    SUPPORTED_EXTENSIONS = {
        ".csv": "CSV",
        ".tsv": "TSV",
        ".json": "JSON",
        ".jsonl": "JSONL",
        ".ndjson": "JSONL",
    }

    def __init__(
        self,
        *,
        allowed_roots: list[Path] | None = None,
        max_file_bytes: int = 20_000_000,
        max_rows: int = 100_000,
        preview_rows: int = 5,
        max_numeric_columns: int = 50,
    ) -> None:
        home = Path.home()

        self.allowed_roots = (
            allowed_roots
            if allowed_roots is not None
            else [
                home / "Desktop",
                home / "Documents",
                home / "Downloads",
            ]
        )

        self.max_file_bytes = max_file_bytes
        self.max_rows = max_rows
        self.preview_rows = preview_rows
        self.max_numeric_columns = max_numeric_columns

    def status(self) -> str:
        formats = ", ".join(
            sorted(
                set(self.SUPPORTED_EXTENSIONS.values())
            )
        )

        return (
            "Agente de dados disponível.\n"
            f"Formatos suportados: {formats}.\n"
            "Operação atual: análise somente leitura.\n"
            "O agente não altera arquivos e não executa conteúdo embutido."
        )

    def _is_allowed_path(
        self,
        path: Path,
    ) -> bool:
        resolved_path = path.resolve()

        for root in self.allowed_roots:
            try:
                resolved_root = (
                    root
                    .expanduser()
                    .resolve()
                )

            except OSError:
                continue

            if (
                resolved_path == resolved_root
                or resolved_root in resolved_path.parents
            ):
                return True

        return False

    def _resolve_file(
        self,
        file_path: str,
    ) -> Path:
        path = (
            Path(file_path)
            .expanduser()
            .resolve()
        )

        if not path.exists():
            raise DataAgentError(
                f"O arquivo não existe: {path}"
            )

        if not path.is_file():
            raise DataAgentError(
                "O caminho informado não é um arquivo."
            )

        if not self._is_allowed_path(path):
            raise DataAgentError(
                "O arquivo deve estar dentro de Desktop, "
                "Documents ou Downloads."
            )

        if path.suffix.casefold() not in self.SUPPORTED_EXTENSIONS:
            raise DataAgentError(
                "Formato não suportado pelo agente de dados: "
                f"{path.suffix or '(sem extensão)'}"
            )

        try:
            size = path.stat().st_size

        except OSError as error:
            raise DataAgentError(
                f"Não foi possível verificar o arquivo: {error}"
            ) from error

        if size > self.max_file_bytes:
            raise DataAgentError(
                "O arquivo ultrapassa o limite de tamanho permitido."
            )

        return path

    @staticmethod
    def _normalize_value(
        value: Any,
    ) -> Any:
        if value is None:
            return None

        if isinstance(
            value,
            (str, int, float, bool),
        ):
            return value

        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )

    @staticmethod
    def _is_missing(
        value: Any,
    ) -> bool:
        if value is None:
            return True

        if isinstance(value, str):
            return not value.strip()

        return False

    @staticmethod
    def _to_float(
        value: Any,
    ) -> float | None:
        if value is None:
            return None

        if isinstance(value, bool):
            return None

        if isinstance(
            value,
            (int, float),
        ):
            numeric = float(value)

            if math.isfinite(numeric):
                return numeric

            return None

        if not isinstance(value, str):
            return None

        text = value.strip()

        if not text:
            return None

        normalized = text.replace(
            "\u00a0",
            " ",
        ).strip()

        if (
            normalized.count(",") == 1
            and normalized.count(".") == 0
        ):
            normalized = normalized.replace(
                ",",
                ".",
            )

        try:
            numeric = float(normalized)

        except ValueError:
            return None

        if not math.isfinite(numeric):
            return None

        return numeric

    @staticmethod
    def _merge_columns(
        rows: Iterable[dict[str, Any]],
    ) -> tuple[str, ...]:
        result: list[str] = []

        for row in rows:
            for key in row:
                column = str(key)

                if column not in result:
                    result.append(column)

        return tuple(result)

    def _read_csv_rows(
        self,
        path: Path,
        *,
        delimiter: str | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        warnings: list[str] = []

        try:
            with path.open(
                "r",
                encoding="utf-8-sig",
                errors="replace",
                newline="",
            ) as source_file:
                sample = source_file.read(
                    16_384
                )

                source_file.seek(0)

                selected_delimiter = delimiter

                if selected_delimiter is None:
                    try:
                        dialect = csv.Sniffer().sniff(
                            sample,
                            delimiters=",;\t|",
                        )

                        selected_delimiter = (
                            dialect.delimiter
                        )

                    except csv.Error:
                        selected_delimiter = (
                            "\t"
                            if path.suffix.casefold() == ".tsv"
                            else ","
                        )

                        warnings.append(
                            "O separador não pôde ser detectado; "
                            f"foi usado {selected_delimiter!r}."
                        )

                reader = csv.DictReader(
                    source_file,
                    delimiter=selected_delimiter,
                )

                if reader.fieldnames is None:
                    raise DataAgentError(
                        "O arquivo não possui cabeçalho tabular válido."
                    )

                rows: list[dict[str, Any]] = []

                for index, row in enumerate(
                    reader,
                    start=1,
                ):
                    if index > self.max_rows:
                        warnings.append(
                            "A análise foi limitada às primeiras "
                            f"{self.max_rows} linhas."
                        )
                        break

                    normalized_row = {
                        str(key): self._normalize_value(
                            value
                        )
                        for key, value in row.items()
                        if key is not None
                    }

                    rows.append(
                        normalized_row
                    )

        except DataAgentError:
            raise

        except OSError as error:
            raise DataAgentError(
                f"Não foi possível ler o arquivo: {error}"
            ) from error

        return rows, warnings

    def _read_json_rows(
        self,
        path: Path,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        warnings: list[str] = []

        try:
            with path.open(
                "r",
                encoding="utf-8-sig",
                errors="strict",
            ) as source_file:
                data = json.load(
                    source_file
                )

        except json.JSONDecodeError as error:
            raise DataAgentError(
                "O JSON é inválido em "
                f"linha {error.lineno}, coluna {error.colno}: "
                f"{error.msg}"
            ) from error

        except (OSError, UnicodeError) as error:
            raise DataAgentError(
                f"Não foi possível ler o JSON: {error}"
            ) from error

        if isinstance(data, dict):
            if all(
                isinstance(value, list)
                for value in data.values()
            ):
                rows = self._columns_to_rows(
                    data
                )

                warnings.append(
                    "O objeto JSON foi interpretado como colunas."
                )

            else:
                rows = [
                    {
                        str(key): self._normalize_value(
                            value
                        )
                        for key, value in data.items()
                    }
                ]

                warnings.append(
                    "O JSON contém um único objeto; "
                    "ele foi tratado como uma linha."
                )

        elif isinstance(data, list):
            rows = []

            for index, item in enumerate(
                data,
                start=1,
            ):
                if index > self.max_rows:
                    warnings.append(
                        "A análise foi limitada aos primeiros "
                        f"{self.max_rows} registros."
                    )
                    break

                if not isinstance(item, dict):
                    raise DataAgentError(
                        "O JSON deve conter uma lista de objetos."
                    )

                rows.append(
                    {
                        str(key): self._normalize_value(
                            value
                        )
                        for key, value in item.items()
                    }
                )

        else:
            raise DataAgentError(
                "O JSON deve conter um objeto ou uma lista de objetos."
            )

        return rows, warnings

    def _read_jsonl_rows(
        self,
        path: Path,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        rows: list[dict[str, Any]] = []
        warnings: list[str] = []

        try:
            with path.open(
                "r",
                encoding="utf-8-sig",
                errors="strict",
            ) as source_file:
                for line_number, line in enumerate(
                    source_file,
                    start=1,
                ):
                    if not line.strip():
                        continue

                    if len(rows) >= self.max_rows:
                        warnings.append(
                            "A análise foi limitada aos primeiros "
                            f"{self.max_rows} registros."
                        )
                        break

                    try:
                        item = json.loads(
                            line
                        )

                    except json.JSONDecodeError as error:
                        raise DataAgentError(
                            "JSONL inválido na linha "
                            f"{line_number}: {error.msg}"
                        ) from error

                    if not isinstance(item, dict):
                        raise DataAgentError(
                            "Cada linha do JSONL deve conter um objeto."
                        )

                    rows.append(
                        {
                            str(key): self._normalize_value(
                                value
                            )
                            for key, value in item.items()
                        }
                    )

        except DataAgentError:
            raise

        except (OSError, UnicodeError) as error:
            raise DataAgentError(
                f"Não foi possível ler o JSONL: {error}"
            ) from error

        return rows, warnings

    def _columns_to_rows(
        self,
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        lengths = {
            len(value)
            for value in data.values()
            if isinstance(value, list)
        }

        if not lengths:
            return []

        maximum_length = max(
            lengths
        )

        rows: list[dict[str, Any]] = []

        for index in range(
            min(
                maximum_length,
                self.max_rows,
            )
        ):
            row: dict[str, Any] = {}

            for key, values in data.items():
                if not isinstance(values, list):
                    continue

                value = (
                    values[index]
                    if index < len(values)
                    else None
                )

                row[str(key)] = (
                    self._normalize_value(
                        value
                    )
                )

            rows.append(
                row
            )

        return rows

    def _build_numeric_summaries(
        self,
        rows: list[dict[str, Any]],
        columns: tuple[str, ...],
    ) -> tuple[NumericSummary, ...]:
        summaries: list[NumericSummary] = []

        for column in columns:
            values: list[float] = []
            non_missing_count = 0

            for row in rows:
                value = row.get(
                    column
                )

                if self._is_missing(value):
                    continue

                non_missing_count += 1

                numeric = self._to_float(
                    value
                )

                if numeric is not None:
                    values.append(
                        numeric
                    )

            if not values:
                continue

            if len(values) < non_missing_count:
                numeric_ratio = (
                    len(values)
                    / non_missing_count
                )

                if numeric_ratio < 0.8:
                    continue

            summaries.append(
                NumericSummary(
                    column=column,
                    count=len(values),
                    minimum=min(values),
                    maximum=max(values),
                    mean=statistics.fmean(
                        values
                    ),
                    median=statistics.median(
                        values
                    ),
                )
            )

            if (
                len(summaries)
                >= self.max_numeric_columns
            ):
                break

        return tuple(
            summaries
        )

    def analyze_file(
        self,
        file_path: str,
        *,
        delimiter: str | None = None,
    ) -> DataAnalysis:
        path = self._resolve_file(
            file_path
        )

        extension = path.suffix.casefold()
        format_name = (
            self.SUPPORTED_EXTENSIONS[
                extension
            ]
        )

        if extension in {
            ".csv",
            ".tsv",
        }:
            selected_delimiter = delimiter

            if (
                selected_delimiter is None
                and extension == ".tsv"
            ):
                selected_delimiter = "\t"

            rows, warnings = (
                self._read_csv_rows(
                    path,
                    delimiter=selected_delimiter,
                )
            )

        elif extension == ".json":
            rows, warnings = (
                self._read_json_rows(
                    path
                )
            )

        else:
            rows, warnings = (
                self._read_jsonl_rows(
                    path
                )
            )

        columns = self._merge_columns(
            rows
        )

        missing_values = tuple(
            (
                column,
                sum(
                    1
                    for row in rows
                    if self._is_missing(
                        row.get(column)
                    )
                ),
            )
            for column in columns
        )

        numeric_summaries = (
            self._build_numeric_summaries(
                rows,
                columns,
            )
        )

        preview = tuple(
            {
                column: row.get(
                    column
                )
                for column in columns
            }
            for row in rows[
                : self.preview_rows
            ]
        )

        return DataAnalysis(
            file_path=str(path),
            format_name=format_name,
            row_count=len(rows),
            column_count=len(columns),
            columns=columns,
            missing_values=missing_values,
            numeric_summaries=numeric_summaries,
            preview_rows=preview,
            warnings=tuple(warnings),
        )
