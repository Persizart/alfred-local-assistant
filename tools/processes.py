from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

try:
    import psutil
except ImportError as error:  # pragma: no cover - validado em tempo de execução
    psutil = None  # type: ignore[assignment]
    _PSUTIL_IMPORT_ERROR: ImportError | None = error
else:
    _PSUTIL_IMPORT_ERROR = None


class ProcessError(RuntimeError):
    """Erro ao consultar, monitorar ou encerrar processos do sistema."""


class ProcessConfirmationRequired(ProcessError):
    """Indica que o encerramento depende de autorização explícita."""

    def __init__(
        self,
        *,
        process_id: int,
        process_name: str,
        reason: str,
        expected_create_time: float,
    ) -> None:
        super().__init__(reason)
        self.process_id = process_id
        self.process_name = process_name
        self.reason = reason
        self.expected_create_time = expected_create_time


@dataclass(frozen=True, slots=True)
class ProcessInformation:
    process_id: int
    name: str
    username: str | None
    status: str
    cpu_percent: float
    memory_bytes: int
    memory_percent: float
    thread_count: int | None
    create_time: float
    started_at: str
    executable: str | None

    def format_report(self) -> str:
        username = self.username or "(não disponível)"
        executable = self.executable or "(não disponível)"

        return (
            f"PID: {self.process_id}\n"
            f"Nome: {self.name}\n"
            f"Usuário: {username}\n"
            f"Status: {self.status}\n"
            f"CPU: {self.cpu_percent:.2f}%\n"
            f"Memória: {self.memory_bytes} bytes "
            f"({self.memory_percent:.2f}%)\n"
            f"Threads: {self.thread_count if self.thread_count is not None else '-'}\n"
            f"Iniciado em: {self.started_at}\n"
            f"Executável: {executable}"
        )


@dataclass(frozen=True, slots=True)
class ProcessListing:
    processes: tuple[ProcessInformation, ...]
    scanned_processes: int
    skipped_processes: int
    query: str | None
    sort_by: str
    descending: bool
    truncated: bool

    def format_report(self) -> str:
        if self.processes:
            lines = [
                (
                    f"{item.process_id:>7} | "
                    f"CPU {item.cpu_percent:>7.2f}% | "
                    f"RAM {item.memory_percent:>6.2f}% | "
                    f"{item.memory_bytes:>12} bytes | "
                    f"{item.name}"
                )
                for item in self.processes
            ]
            process_text = "\n".join(lines)
        else:
            process_text = "(nenhum processo encontrado)"

        query_text = self.query or "(nenhuma)"
        truncation_text = (
            "\nA listagem foi reduzida pelo limite de resultados."
            if self.truncated
            else ""
        )

        return (
            f"Consulta: {query_text}\n"
            f"Ordenação: {self.sort_by} "
            f"({'decrescente' if self.descending else 'crescente'})\n"
            f"Processos analisados: {self.scanned_processes}\n"
            f"Processos ignorados: {self.skipped_processes}\n"
            f"Processos exibidos: {len(self.processes)}\n\n"
            f"{process_text}"
            f"{truncation_text}"
        )


@dataclass(frozen=True, slots=True)
class ProcessSample:
    captured_at: str
    cpu_percent: float
    memory_bytes: int
    memory_percent: float
    status: str

    def format_report(self) -> str:
        return (
            f"{self.captured_at} | "
            f"CPU {self.cpu_percent:.2f}% | "
            f"RAM {self.memory_percent:.2f}% "
            f"({self.memory_bytes} bytes) | "
            f"status={self.status}"
        )


@dataclass(frozen=True, slots=True)
class ProcessMonitorResult:
    process_id: int
    name: str
    duration_seconds: float
    interval_seconds: float
    samples: tuple[ProcessSample, ...]
    ended_early: bool

    def format_report(self) -> str:
        if self.samples:
            samples_text = "\n".join(
                sample.format_report()
                for sample in self.samples
            )
            average_cpu = sum(
                sample.cpu_percent
                for sample in self.samples
            ) / len(self.samples)
            peak_cpu = max(
                sample.cpu_percent
                for sample in self.samples
            )
            peak_memory = max(
                sample.memory_bytes
                for sample in self.samples
            )
        else:
            samples_text = "(nenhuma amostra coletada)"
            average_cpu = 0.0
            peak_cpu = 0.0
            peak_memory = 0

        return (
            f"Processo: {self.name} (PID {self.process_id})\n"
            f"Duração solicitada: {self.duration_seconds:.2f}s\n"
            f"Intervalo: {self.interval_seconds:.2f}s\n"
            f"Amostras: {len(self.samples)}\n"
            f"Finalizado antes do prazo: "
            f"{'sim' if self.ended_early else 'não'}\n"
            f"CPU média: {average_cpu:.2f}%\n"
            f"Pico de CPU: {peak_cpu:.2f}%\n"
            f"Pico de memória: {peak_memory} bytes\n\n"
            f"{samples_text}"
        )


@dataclass(frozen=True, slots=True)
class ProcessTerminationResult:
    process_id: int
    name: str
    force: bool
    terminated: bool
    exit_code: int | None

    def format_report(self) -> str:
        return (
            f"Processo: {self.name}\n"
            f"PID: {self.process_id}\n"
            f"Modo forçado: {'sim' if self.force else 'não'}\n"
            f"Encerrado: {'sim' if self.terminated else 'não'}\n"
            f"Código de saída: "
            f"{self.exit_code if self.exit_code is not None else '(não disponível)'}"
        )


class ProcessTool:
    """
    Consulta e monitora processos locais do Windows.

    Listagem, detalhes e monitoramento são somente leitura. Encerramento exige
    autorização explícita, validação da identidade do processo e bloqueios para
    processos críticos, para o próprio Alfred e para sua cadeia de processos.
    """

    SORT_FIELDS = {
        "cpu": "cpu_percent",
        "memory": "memory_bytes",
        "memory_percent": "memory_percent",
        "name": "name",
        "pid": "process_id",
        "started": "create_time",
    }

    PROTECTED_PROCESS_NAMES = {
        "audiodg.exe",
        "csrss.exe",
        "dwm.exe",
        "fontdrvhost.exe",
        "lsass.exe",
        "lsm.exe",
        "memory compression",
        "registry",
        "services.exe",
        "smss.exe",
        "spoolsv.exe",
        "system",
        "system idle process",
        "taskhostw.exe",
        "wininit.exe",
        "winlogon.exe",
    }

    def __init__(
        self,
        *,
        max_list_results: int = 250,
        max_monitor_seconds: float = 300.0,
        minimum_interval_seconds: float = 0.2,
        termination_timeout_seconds: float = 5.0,
    ) -> None:
        self._require_psutil()

        if max_list_results <= 0:
            raise ValueError(
                "max_list_results deve ser maior que zero."
            )

        if max_monitor_seconds <= 0:
            raise ValueError(
                "max_monitor_seconds deve ser maior que zero."
            )

        if minimum_interval_seconds <= 0:
            raise ValueError(
                "minimum_interval_seconds deve ser maior que zero."
            )

        if termination_timeout_seconds <= 0:
            raise ValueError(
                "termination_timeout_seconds deve ser maior que zero."
            )

        self.max_list_results = max_list_results
        self.max_monitor_seconds = max_monitor_seconds
        self.minimum_interval_seconds = minimum_interval_seconds
        self.termination_timeout_seconds = termination_timeout_seconds

    @staticmethod
    def _require_psutil() -> None:
        if psutil is None:
            raise ProcessError(
                "A biblioteca 'psutil' é obrigatória para o gerenciamento "
                "de processos. Instale-a com: pip install psutil"
            ) from _PSUTIL_IMPORT_ERROR

    def status(self) -> str:
        return (
            "Ferramenta de processos disponível.\n"
            "Capacidades:\n"
            "- listar processos;\n"
            "- consultar CPU, memória, status e executável;\n"
            "- acompanhar CPU e memória por intervalo;\n"
            "- encerrar processo somente com autorização explícita.\n\n"
            "Proteções:\n"
            "- bloqueio de processos críticos do Windows;\n"
            "- bloqueio do próprio Alfred e da cadeia de processos atual;\n"
            "- validação do horário de criação antes do encerramento."
        )

    @staticmethod
    def _timestamp(value: float) -> str:
        return datetime.fromtimestamp(
            value
        ).astimezone().isoformat(
            timespec="seconds"
        )

    @staticmethod
    def _normalize_query(value: str | None) -> str | None:
        if value is None:
            return None

        text = str(value).strip()

        if not text:
            return None

        if "\x00" in text:
            raise ProcessError(
                "A consulta contém caractere inválido."
            )

        return text.casefold()

    @staticmethod
    def _safe_process_name(process: "psutil.Process") -> str:
        try:
            name = process.name().strip()
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            name = "(não disponível)"

        return name or "(não disponível)"

    @staticmethod
    def _safe_exit_code(process: "psutil.Process") -> int | None:
        try:
            return process.wait(timeout=0)
        except psutil.TimeoutExpired:
            return None
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            return None

    @classmethod
    def _information_from_process(
        cls,
        process: "psutil.Process",
        *,
        cpu_percent: float | None = None,
    ) -> ProcessInformation:
        try:
            with process.oneshot():
                name = process.name().strip() or "(não disponível)"

                try:
                    username = process.username()
                except (psutil.AccessDenied, OSError):
                    username = None

                try:
                    status = process.status()
                except (psutil.AccessDenied, OSError):
                    status = "unknown"

                try:
                    memory_info = process.memory_info()
                    memory_bytes = int(memory_info.rss)
                except (psutil.AccessDenied, OSError):
                    memory_bytes = 0

                try:
                    memory_percent = float(
                        process.memory_percent()
                    )
                except (psutil.AccessDenied, OSError):
                    memory_percent = 0.0

                try:
                    thread_count = int(
                        process.num_threads()
                    )
                except (psutil.AccessDenied, OSError):
                    thread_count = None

                create_time = float(
                    process.create_time()
                )

                try:
                    executable = process.exe() or None
                except (psutil.AccessDenied, OSError):
                    executable = None

                if cpu_percent is None:
                    try:
                        cpu_percent = float(
                            process.cpu_percent(
                                interval=None
                            )
                        )
                    except (psutil.AccessDenied, OSError):
                        cpu_percent = 0.0

        except psutil.NoSuchProcess as error:
            raise ProcessError(
                "O processo deixou de existir durante a consulta."
            ) from error

        return ProcessInformation(
            process_id=process.pid,
            name=name,
            username=username,
            status=status,
            cpu_percent=float(cpu_percent),
            memory_bytes=memory_bytes,
            memory_percent=memory_percent,
            thread_count=thread_count,
            create_time=create_time,
            started_at=cls._timestamp(
                create_time
            ),
            executable=executable,
        )

    @staticmethod
    def _iter_processes() -> Iterable["psutil.Process"]:
        return psutil.process_iter()

    def list_processes(
        self,
        *,
        query: str | None = None,
        sort_by: str = "memory",
        descending: bool = True,
        limit: int | None = None,
        sample_seconds: float = 0.15,
    ) -> ProcessListing:
        normalized_query = self._normalize_query(
            query
        )

        sort_key = str(sort_by).strip().casefold()

        if sort_key not in self.SORT_FIELDS:
            allowed = ", ".join(
                sorted(self.SORT_FIELDS)
            )
            raise ProcessError(
                "Ordenação inválida. Valores permitidos: "
                f"{allowed}."
            )

        effective_limit = (
            self.max_list_results
            if limit is None
            else int(limit)
        )

        if effective_limit <= 0:
            raise ProcessError(
                "O limite deve ser maior que zero."
            )

        effective_limit = min(
            effective_limit,
            self.max_list_results,
        )

        if sample_seconds < 0 or sample_seconds > 2.0:
            raise ProcessError(
                "sample_seconds deve ficar entre 0 e 2 segundos."
            )

        candidates: list["psutil.Process"] = []
        scanned = 0
        skipped = 0

        for process in self._iter_processes():
            scanned += 1

            try:
                name = process.name().strip()
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                skipped += 1
                continue

            if normalized_query is not None:
                searchable = f"{process.pid} {name}".casefold()

                if normalized_query not in searchable:
                    continue

            try:
                process.cpu_percent(
                    interval=None
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                skipped += 1
                continue

            candidates.append(
                process
            )

        if sample_seconds:
            time.sleep(
                sample_seconds
            )

        information: list[ProcessInformation] = []

        for process in candidates:
            try:
                cpu_percent = float(
                    process.cpu_percent(
                        interval=None
                    )
                )
                information.append(
                    self._information_from_process(
                        process,
                        cpu_percent=cpu_percent,
                    )
                )
            except ProcessError:
                skipped += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                skipped += 1

        attribute_name = self.SORT_FIELDS[
            sort_key
        ]

        information.sort(
            key=lambda item: (
                getattr(
                    item,
                    attribute_name,
                ).casefold()
                if attribute_name == "name"
                else getattr(
                    item,
                    attribute_name,
                )
            ),
            reverse=bool(descending),
        )

        truncated = len(information) > effective_limit
        visible = tuple(
            information[:effective_limit]
        )

        return ProcessListing(
            processes=visible,
            scanned_processes=scanned,
            skipped_processes=skipped,
            query=(
                query.strip()
                if query is not None and query.strip()
                else None
            ),
            sort_by=sort_key,
            descending=bool(descending),
            truncated=truncated,
        )

    @staticmethod
    def _validate_pid(process_id: int) -> int:
        if isinstance(process_id, bool):
            raise ProcessError(
                "O PID deve ser um número inteiro."
            )

        try:
            pid = int(process_id)
        except (TypeError, ValueError) as error:
            raise ProcessError(
                "O PID deve ser um número inteiro."
            ) from error

        if pid <= 0:
            raise ProcessError(
                "O PID deve ser maior que zero."
            )

        return pid

    @classmethod
    def _get_process(
        cls,
        process_id: int,
    ) -> "psutil.Process":
        pid = cls._validate_pid(
            process_id
        )

        try:
            return psutil.Process(
                pid
            )
        except psutil.NoSuchProcess as error:
            raise ProcessError(
                f"Não existe processo com PID {pid}."
            ) from error
        except (psutil.AccessDenied, OSError) as error:
            raise ProcessError(
                f"Não foi possível acessar o processo {pid}: {error}"
            ) from error

    def process_information(
        self,
        process_id: int,
        *,
        sample_seconds: float = 0.15,
    ) -> ProcessInformation:
        if sample_seconds < 0 or sample_seconds > 2.0:
            raise ProcessError(
                "sample_seconds deve ficar entre 0 e 2 segundos."
            )

        process = self._get_process(
            process_id
        )

        try:
            process.cpu_percent(
                interval=None
            )

            if sample_seconds:
                time.sleep(
                    sample_seconds
                )

            cpu_percent = process.cpu_percent(
                interval=None
            )

            return self._information_from_process(
                process,
                cpu_percent=cpu_percent,
            )

        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError) as error:
            raise ProcessError(
                f"Não foi possível consultar o processo: {error}"
            ) from error

    def monitor_process(
        self,
        process_id: int,
        *,
        duration_seconds: float = 5.0,
        interval_seconds: float = 1.0,
    ) -> ProcessMonitorResult:
        try:
            duration = float(
                duration_seconds
            )
            interval = float(
                interval_seconds
            )
        except (TypeError, ValueError) as error:
            raise ProcessError(
                "Duração e intervalo devem ser números."
            ) from error

        if duration <= 0:
            raise ProcessError(
                "A duração deve ser maior que zero."
            )

        if duration > self.max_monitor_seconds:
            raise ProcessError(
                "A duração máxima permitida é "
                f"{self.max_monitor_seconds:.0f} segundos."
            )

        if interval < self.minimum_interval_seconds:
            raise ProcessError(
                "O intervalo mínimo permitido é "
                f"{self.minimum_interval_seconds:.2f} segundos."
            )

        if interval > duration:
            raise ProcessError(
                "O intervalo não pode ser maior que a duração."
            )

        process = self._get_process(
            process_id
        )
        process_name = self._safe_process_name(
            process
        )
        samples: list[ProcessSample] = []
        ended_early = False
        deadline = time.monotonic() + duration

        try:
            process.cpu_percent(
                interval=None
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError) as error:
            raise ProcessError(
                f"Não foi possível iniciar o monitoramento: {error}"
            ) from error

        while True:
            remaining = deadline - time.monotonic()

            if remaining <= 0:
                break

            time.sleep(
                min(interval, remaining)
            )

            try:
                with process.oneshot():
                    cpu_percent = float(
                        process.cpu_percent(
                            interval=None
                        )
                    )
                    memory_info = process.memory_info()
                    memory_percent = float(
                        process.memory_percent()
                    )
                    status = process.status()

            except psutil.NoSuchProcess:
                ended_early = True
                break

            except (psutil.AccessDenied, OSError) as error:
                raise ProcessError(
                    f"O monitoramento foi interrompido: {error}"
                ) from error

            samples.append(
                ProcessSample(
                    captured_at=datetime.now()
                    .astimezone()
                    .isoformat(
                        timespec="seconds"
                    ),
                    cpu_percent=cpu_percent,
                    memory_bytes=int(
                        memory_info.rss
                    ),
                    memory_percent=memory_percent,
                    status=status,
                )
            )

        return ProcessMonitorResult(
            process_id=process.pid,
            name=process_name,
            duration_seconds=duration,
            interval_seconds=interval,
            samples=tuple(samples),
            ended_early=ended_early,
        )

    @classmethod
    def _current_process_chain(cls) -> set[int]:
        protected = {
            os.getpid(),
        }

        try:
            process = psutil.Process(
                os.getpid()
            )

            while True:
                parent = process.parent()

                if parent is None:
                    break

                protected.add(
                    parent.pid
                )
                process = parent

        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            pass

        return protected

    @classmethod
    def _validate_termination_target(
        cls,
        process: "psutil.Process",
    ) -> tuple[str, float]:
        pid = process.pid

        if pid in {
            0,
            4,
        }:
            raise ProcessError(
                "Processos centrais do Windows não podem ser encerrados."
            )

        if pid in cls._current_process_chain():
            raise ProcessError(
                "O Alfred, o Python atual e seus processos ancestrais "
                "não podem ser encerrados por esta ferramenta."
            )

        try:
            name = process.name().strip() or "(não disponível)"
            create_time = float(
                process.create_time()
            )
        except psutil.NoSuchProcess as error:
            raise ProcessError(
                "O processo já foi encerrado."
            ) from error
        except (psutil.AccessDenied, OSError) as error:
            raise ProcessError(
                f"Não foi possível validar o processo: {error}"
            ) from error

        if name.casefold() in cls.PROTECTED_PROCESS_NAMES:
            raise ProcessError(
                f"O processo '{name}' é protegido e não pode ser encerrado."
            )

        return name, create_time

    def terminate_process(
        self,
        process_id: int,
        *,
        confirmed: bool = False,
        force: bool = False,
        expected_create_time: float | None = None,
    ) -> ProcessTerminationResult:
        process = self._get_process(
            process_id
        )
        name, create_time = self._validate_termination_target(
            process
        )

        if not confirmed:
            raise ProcessConfirmationRequired(
                process_id=process.pid,
                process_name=name,
                reason=(
                    "Encerrar um processo pode causar perda de dados. "
                    "A operação exige autorização explícita."
                ),
                expected_create_time=create_time,
            )

        if expected_create_time is None:
            raise ProcessError(
                "A confirmação deve incluir o horário de criação aprovado."
            )

        try:
            approved_create_time = float(
                expected_create_time
            )
        except (TypeError, ValueError) as error:
            raise ProcessError(
                "O horário de criação aprovado é inválido."
            ) from error

        if abs(create_time - approved_create_time) > 0.001:
            raise ProcessError(
                "O PID agora pertence a outro processo. "
                "Solicite uma nova autorização."
            )

        try:
            if force:
                process.kill()
            else:
                process.terminate()

            try:
                exit_code = process.wait(
                    timeout=self.termination_timeout_seconds
                )
            except psutil.TimeoutExpired as error:
                raise ProcessError(
                    "O processo não encerrou dentro do prazo. "
                    "Uma nova autorização é necessária para forçar."
                ) from error

        except psutil.NoSuchProcess:
            exit_code = self._safe_exit_code(
                process
            )
        except (psutil.AccessDenied, OSError) as error:
            raise ProcessError(
                f"O Windows bloqueou o encerramento: {error}"
            ) from error

        return ProcessTerminationResult(
            process_id=process.pid,
            name=name,
            force=bool(force),
            terminated=True,
            exit_code=exit_code,
        )