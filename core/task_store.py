from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from core.planning import PlanStatus
from core.task_state import TaskState


class TaskStoreError(RuntimeError):
    """Erro geral da persistência de tarefas."""


class TaskStoreValidationError(TaskStoreError):
    """A configuração ou o estado recebido é inválido."""


class TaskNotFoundError(TaskStoreError):
    """A tarefa solicitada não existe no banco."""


class TaskConflictError(TaskStoreError):
    """A tarefa foi alterada por outro fluxo antes da gravação."""


@dataclass(frozen=True, slots=True)
class TaskSummary:
    task_id: str
    plan_id: str
    status: PlanStatus
    revision: int
    user_request: str
    summary: str
    created_at: str
    updated_at: str
    current_step_id: str | None
    pending_permission_request_id: str | None
    last_checkpoint_id: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "plan_id": self.plan_id,
            "status": self.status.value,
            "revision": self.revision,
            "user_request": self.user_request,
            "summary": self.summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "current_step_id": self.current_step_id,
            "pending_permission_request_id": (
                self.pending_permission_request_id
            ),
            "last_checkpoint_id": self.last_checkpoint_id,
        }


class SQLiteTaskStore:
    """
    Persistência SQLite dos estados completos das tarefas.

    Cada gravação salva um snapshot JSON integral de TaskState e mantém
    colunas indexadas para listagem, recuperação e controle de concorrência.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        database_path: str | Path,
        *,
        timeout_seconds: float = 10.0,
        initialize: bool = True,
    ) -> None:
        path = Path(database_path).expanduser()

        if not str(path).strip():
            raise TaskStoreValidationError(
                "O caminho do banco não pode estar vazio."
            )

        if timeout_seconds <= 0:
            raise TaskStoreValidationError(
                "timeout_seconds deve ser maior que zero."
            )

        self.database_path = path.resolve()
        self.timeout_seconds = float(timeout_seconds)
        self._lock = threading.RLock()
        self._closed = False

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if initialize:
            self.initialize()

    def _ensure_open(self) -> None:
        if self._closed:
            raise TaskStoreError(
                "O armazenamento de tarefas está fechado."
            )

    def _connect(self) -> sqlite3.Connection:
        self._ensure_open()

        connection = sqlite3.connect(
            self.database_path,
            timeout=self.timeout_seconds,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(
            "PRAGMA foreign_keys = ON"
        )
        connection.execute(
            "PRAGMA journal_mode = WAL"
        )
        connection.execute(
            "PRAGMA synchronous = NORMAL"
        )
        connection.execute(
            "PRAGMA busy_timeout = 10000"
        )

        return connection

    def initialize(self) -> None:
        with self._lock:
            connection = self._connect()

            try:
                connection.executescript(
                    """
                    BEGIN IMMEDIATE;

                    CREATE TABLE IF NOT EXISTS task_store_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS tasks (
                        task_id TEXT PRIMARY KEY,
                        plan_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        revision INTEGER NOT NULL,
                        user_request TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        current_step_id TEXT,
                        pending_permission_request_id TEXT,
                        last_checkpoint_id TEXT,
                        state_json TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_tasks_status
                    ON tasks(status);

                    CREATE INDEX IF NOT EXISTS idx_tasks_updated_at
                    ON tasks(updated_at DESC);

                    CREATE INDEX IF NOT EXISTS idx_tasks_plan_id
                    ON tasks(plan_id);

                    INSERT INTO task_store_meta(key, value)
                    VALUES ('schema_version', '1')
                    ON CONFLICT(key) DO NOTHING;

                    COMMIT;
                    """
                )

            except sqlite3.Error as error:
                try:
                    connection.execute(
                        "ROLLBACK"
                    )
                except sqlite3.Error:
                    pass

                raise TaskStoreError(
                    f"Falha ao inicializar o banco de tarefas: {error}"
                ) from error

            finally:
                connection.close()

    @staticmethod
    def _validate_state(
        state: TaskState,
    ) -> None:
        if not isinstance(
            state,
            TaskState,
        ):
            raise TaskStoreValidationError(
                "state deve ser uma instância de TaskState."
            )

        state.plan.validate()

        if state.revision < 0:
            raise TaskStoreValidationError(
                "A revisão da tarefa não pode ser negativa."
            )

    @staticmethod
    def _serialize_state(
        state: TaskState,
    ) -> str:
        try:
            return state.to_json(
                indent=None
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise TaskStoreValidationError(
                "O estado da tarefa não pode ser serializado."
            ) from error

    @staticmethod
    def _row_values(
        state: TaskState,
        state_json: str,
    ) -> tuple[object, ...]:
        return (
            state.task_id,
            state.plan.plan_id,
            state.plan.status.value,
            state.revision,
            state.plan.user_request,
            state.plan.summary,
            state.created_at,
            state.updated_at,
            state.plan.current_step_id,
            state.pending_permission_request_id,
            state.last_checkpoint_id,
            state_json,
        )

    def create(
        self,
        state: TaskState,
    ) -> None:
        self._validate_state(
            state
        )
        state_json = self._serialize_state(
            state
        )

        with self._lock:
            connection = self._connect()

            try:
                connection.execute(
                    "BEGIN IMMEDIATE"
                )
                connection.execute(
                    """
                    INSERT INTO tasks (
                        task_id,
                        plan_id,
                        status,
                        revision,
                        user_request,
                        summary,
                        created_at,
                        updated_at,
                        current_step_id,
                        pending_permission_request_id,
                        last_checkpoint_id,
                        state_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    self._row_values(
                        state,
                        state_json,
                    ),
                )
                connection.execute(
                    "COMMIT"
                )

            except sqlite3.IntegrityError as error:
                try:
                    connection.execute(
                        "ROLLBACK"
                    )
                except sqlite3.Error:
                    pass

                raise TaskConflictError(
                    f"A tarefa '{state.task_id}' já existe."
                ) from error

            except sqlite3.Error as error:
                try:
                    connection.execute(
                        "ROLLBACK"
                    )
                except sqlite3.Error:
                    pass

                raise TaskStoreError(
                    f"Falha ao criar a tarefa: {error}"
                ) from error

            finally:
                connection.close()

    def save(
        self,
        state: TaskState,
        *,
        expected_revision: int | None = None,
    ) -> None:
        """
        Atualiza uma tarefa existente.

        Quando expected_revision é informado, a atualização somente ocorre
        se a revisão atualmente gravada for exatamente a esperada.
        """

        self._validate_state(
            state
        )

        if (
            expected_revision is not None
            and expected_revision < 0
        ):
            raise TaskStoreValidationError(
                "expected_revision não pode ser negativa."
            )

        state_json = self._serialize_state(
            state
        )

        with self._lock:
            connection = self._connect()

            try:
                connection.execute(
                    "BEGIN IMMEDIATE"
                )

                if expected_revision is None:
                    cursor = connection.execute(
                        """
                        UPDATE tasks
                        SET
                            plan_id = ?,
                            status = ?,
                            revision = ?,
                            user_request = ?,
                            summary = ?,
                            created_at = ?,
                            updated_at = ?,
                            current_step_id = ?,
                            pending_permission_request_id = ?,
                            last_checkpoint_id = ?,
                            state_json = ?
                        WHERE task_id = ?
                        """,
                        (
                            state.plan.plan_id,
                            state.plan.status.value,
                            state.revision,
                            state.plan.user_request,
                            state.plan.summary,
                            state.created_at,
                            state.updated_at,
                            state.plan.current_step_id,
                            state.pending_permission_request_id,
                            state.last_checkpoint_id,
                            state_json,
                            state.task_id,
                        ),
                    )

                else:
                    cursor = connection.execute(
                        """
                        UPDATE tasks
                        SET
                            plan_id = ?,
                            status = ?,
                            revision = ?,
                            user_request = ?,
                            summary = ?,
                            created_at = ?,
                            updated_at = ?,
                            current_step_id = ?,
                            pending_permission_request_id = ?,
                            last_checkpoint_id = ?,
                            state_json = ?
                        WHERE task_id = ?
                          AND revision = ?
                        """,
                        (
                            state.plan.plan_id,
                            state.plan.status.value,
                            state.revision,
                            state.plan.user_request,
                            state.plan.summary,
                            state.created_at,
                            state.updated_at,
                            state.plan.current_step_id,
                            state.pending_permission_request_id,
                            state.last_checkpoint_id,
                            state_json,
                            state.task_id,
                            expected_revision,
                        ),
                    )

                if cursor.rowcount != 1:
                    exists = connection.execute(
                        """
                        SELECT revision
                        FROM tasks
                        WHERE task_id = ?
                        """,
                        (
                            state.task_id,
                        ),
                    ).fetchone()

                    connection.execute(
                        "ROLLBACK"
                    )

                    if exists is None:
                        raise TaskNotFoundError(
                            f"A tarefa '{state.task_id}' não existe."
                        )

                    raise TaskConflictError(
                        "A tarefa foi alterada antes desta gravação. "
                        f"Revisão atual={exists['revision']}; "
                        f"revisão esperada={expected_revision}."
                    )

                connection.execute(
                    "COMMIT"
                )

            except (
                TaskNotFoundError,
                TaskConflictError,
            ):
                raise

            except sqlite3.Error as error:
                try:
                    connection.execute(
                        "ROLLBACK"
                    )
                except sqlite3.Error:
                    pass

                raise TaskStoreError(
                    f"Falha ao salvar a tarefa: {error}"
                ) from error

            finally:
                connection.close()

    def upsert(
        self,
        state: TaskState,
    ) -> None:
        """
        Cria ou substitui o snapshot da tarefa sem controle de revisão.

        Use apenas em inicialização, importação ou recuperação controlada.
        Fluxos normais devem preferir create() e save(expected_revision=...).
        """

        self._validate_state(
            state
        )
        state_json = self._serialize_state(
            state
        )

        with self._lock:
            connection = self._connect()

            try:
                connection.execute(
                    "BEGIN IMMEDIATE"
                )
                connection.execute(
                    """
                    INSERT INTO tasks (
                        task_id,
                        plan_id,
                        status,
                        revision,
                        user_request,
                        summary,
                        created_at,
                        updated_at,
                        current_step_id,
                        pending_permission_request_id,
                        last_checkpoint_id,
                        state_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        plan_id = excluded.plan_id,
                        status = excluded.status,
                        revision = excluded.revision,
                        user_request = excluded.user_request,
                        summary = excluded.summary,
                        created_at = excluded.created_at,
                        updated_at = excluded.updated_at,
                        current_step_id = excluded.current_step_id,
                        pending_permission_request_id =
                            excluded.pending_permission_request_id,
                        last_checkpoint_id = excluded.last_checkpoint_id,
                        state_json = excluded.state_json
                    """,
                    self._row_values(
                        state,
                        state_json,
                    ),
                )
                connection.execute(
                    "COMMIT"
                )

            except sqlite3.Error as error:
                try:
                    connection.execute(
                        "ROLLBACK"
                    )
                except sqlite3.Error:
                    pass

                raise TaskStoreError(
                    f"Falha ao gravar a tarefa: {error}"
                ) from error

            finally:
                connection.close()

    def load(
        self,
        task_id: str,
    ) -> TaskState:
        task_id = str(
            task_id
        ).strip()

        if not task_id:
            raise TaskStoreValidationError(
                "task_id não pode estar vazio."
            )

        with self._lock:
            connection = self._connect()

            try:
                row = connection.execute(
                    """
                    SELECT state_json
                    FROM tasks
                    WHERE task_id = ?
                    """,
                    (
                        task_id,
                    ),
                ).fetchone()

            except sqlite3.Error as error:
                raise TaskStoreError(
                    f"Falha ao carregar a tarefa: {error}"
                ) from error

            finally:
                connection.close()

        if row is None:
            raise TaskNotFoundError(
                f"A tarefa '{task_id}' não existe."
            )

        try:
            state = TaskState.from_json(
                row["state_json"]
            )

        except Exception as error:
            raise TaskStoreError(
                f"O estado armazenado da tarefa '{task_id}' é inválido: "
                f"{error}"
            ) from error

        if state.task_id != task_id:
            raise TaskStoreError(
                "O identificador interno do estado não corresponde "
                "à chave armazenada."
            )

        return state

    def exists(
        self,
        task_id: str,
    ) -> bool:
        task_id = str(
            task_id
        ).strip()

        if not task_id:
            return False

        with self._lock:
            connection = self._connect()

            try:
                row = connection.execute(
                    """
                    SELECT 1
                    FROM tasks
                    WHERE task_id = ?
                    LIMIT 1
                    """,
                    (
                        task_id,
                    ),
                ).fetchone()

            except sqlite3.Error as error:
                raise TaskStoreError(
                    f"Falha ao consultar a tarefa: {error}"
                ) from error

            finally:
                connection.close()

        return row is not None

    @staticmethod
    def _normalize_statuses(
        statuses: Iterable[PlanStatus | str] | None,
    ) -> tuple[str, ...]:
        if statuses is None:
            return ()

        normalized: list[str] = []

        for status in statuses:
            try:
                normalized.append(
                    PlanStatus(
                        status
                    ).value
                )

            except ValueError as error:
                raise TaskStoreValidationError(
                    f"Status de plano inválido: {status}"
                ) from error

        return tuple(
            dict.fromkeys(
                normalized
            )
        )

    def list_tasks(
        self,
        *,
        statuses: Iterable[PlanStatus | str] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[TaskSummary, ...]:
        if limit < 1 or limit > 1000:
            raise TaskStoreValidationError(
                "limit deve estar entre 1 e 1000."
            )

        if offset < 0:
            raise TaskStoreValidationError(
                "offset não pode ser negativo."
            )

        normalized_statuses = self._normalize_statuses(
            statuses
        )

        parameters: list[object] = []
        where_clause = ""

        if normalized_statuses:
            placeholders = ", ".join(
                "?"
                for _ in normalized_statuses
            )
            where_clause = (
                f"WHERE status IN ({placeholders})"
            )
            parameters.extend(
                normalized_statuses
            )

        parameters.extend(
            [
                limit,
                offset,
            ]
        )

        query = f"""
            SELECT
                task_id,
                plan_id,
                status,
                revision,
                user_request,
                summary,
                created_at,
                updated_at,
                current_step_id,
                pending_permission_request_id,
                last_checkpoint_id
            FROM tasks
            {where_clause}
            ORDER BY updated_at DESC, task_id ASC
            LIMIT ? OFFSET ?
        """

        with self._lock:
            connection = self._connect()

            try:
                rows = connection.execute(
                    query,
                    tuple(
                        parameters
                    ),
                ).fetchall()

            except sqlite3.Error as error:
                raise TaskStoreError(
                    f"Falha ao listar tarefas: {error}"
                ) from error

            finally:
                connection.close()

        return tuple(
            TaskSummary(
                task_id=row["task_id"],
                plan_id=row["plan_id"],
                status=PlanStatus(
                    row["status"]
                ),
                revision=int(
                    row["revision"]
                ),
                user_request=row["user_request"],
                summary=row["summary"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                current_step_id=row["current_step_id"],
                pending_permission_request_id=(
                    row["pending_permission_request_id"]
                ),
                last_checkpoint_id=row["last_checkpoint_id"],
            )
            for row in rows
        )

    def list_recoverable(
        self,
        *,
        limit: int = 100,
    ) -> tuple[TaskSummary, ...]:
        return self.list_tasks(
            statuses=(
                PlanStatus.READY,
                PlanStatus.RUNNING,
                PlanStatus.PAUSED,
            ),
            limit=limit,
        )

    def count(
        self,
        *,
        statuses: Iterable[PlanStatus | str] | None = None,
    ) -> int:
        normalized_statuses = self._normalize_statuses(
            statuses
        )

        parameters: list[object] = []
        where_clause = ""

        if normalized_statuses:
            placeholders = ", ".join(
                "?"
                for _ in normalized_statuses
            )
            where_clause = (
                f"WHERE status IN ({placeholders})"
            )
            parameters.extend(
                normalized_statuses
            )

        with self._lock:
            connection = self._connect()

            try:
                row = connection.execute(
                    f"""
                    SELECT COUNT(*) AS total
                    FROM tasks
                    {where_clause}
                    """,
                    tuple(
                        parameters
                    ),
                ).fetchone()

            except sqlite3.Error as error:
                raise TaskStoreError(
                    f"Falha ao contar tarefas: {error}"
                ) from error

            finally:
                connection.close()

        return int(
            row["total"]
            if row is not None
            else 0
        )

    def delete(
        self,
        task_id: str,
    ) -> None:
        task_id = str(
            task_id
        ).strip()

        if not task_id:
            raise TaskStoreValidationError(
                "task_id não pode estar vazio."
            )

        with self._lock:
            connection = self._connect()

            try:
                connection.execute(
                    "BEGIN IMMEDIATE"
                )
                cursor = connection.execute(
                    """
                    DELETE FROM tasks
                    WHERE task_id = ?
                    """,
                    (
                        task_id,
                    ),
                )

                if cursor.rowcount != 1:
                    connection.execute(
                        "ROLLBACK"
                    )
                    raise TaskNotFoundError(
                        f"A tarefa '{task_id}' não existe."
                    )

                connection.execute(
                    "COMMIT"
                )

            except TaskNotFoundError:
                raise

            except sqlite3.Error as error:
                try:
                    connection.execute(
                        "ROLLBACK"
                    )
                except sqlite3.Error:
                    pass

                raise TaskStoreError(
                    f"Falha ao remover a tarefa: {error}"
                ) from error

            finally:
                connection.close()

    def schema_version(
        self,
    ) -> int:
        with self._lock:
            connection = self._connect()

            try:
                row = connection.execute(
                    """
                    SELECT value
                    FROM task_store_meta
                    WHERE key = 'schema_version'
                    """
                ).fetchone()

            except sqlite3.Error as error:
                raise TaskStoreError(
                    f"Falha ao consultar a versão do banco: {error}"
                ) from error

            finally:
                connection.close()

        if row is None:
            raise TaskStoreError(
                "A versão do banco de tarefas não foi encontrada."
            )

        try:
            return int(
                row["value"]
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise TaskStoreError(
                "A versão armazenada do banco é inválida."
            ) from error

    def export_task_json(
        self,
        task_id: str,
        *,
        indent: int | None = 2,
    ) -> str:
        state = self.load(
            task_id
        )

        return state.to_json(
            indent=indent
        )

    def import_task_json(
        self,
        text: str,
        *,
        replace: bool = False,
    ) -> TaskState:
        try:
            parsed = json.loads(
                text
            )

        except json.JSONDecodeError as error:
            raise TaskStoreValidationError(
                "JSON de tarefa inválido em "
                f"linha {error.lineno}, coluna {error.colno}: "
                f"{error.msg}"
            ) from error

        if not isinstance(
            parsed,
            dict,
        ):
            raise TaskStoreValidationError(
                "O JSON deve conter um objeto de tarefa."
            )

        state = TaskState.from_dict(
            parsed
        )

        if replace:
            self.upsert(
                state
            )
        else:
            self.create(
                state
            )

        return state

    def close(
        self,
    ) -> None:
        self._closed = True

    def __enter__(
        self,
    ) -> SQLiteTaskStore:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()