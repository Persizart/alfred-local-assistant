from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TypedDict


class ChatMessage(TypedDict):
    role: str
    content: str


class SQLiteStoreError(RuntimeError):
    """Erro ao acessar o histórico de conversa do Alfred."""


class SQLiteStore:
    """
    Armazena o histórico de conversa do Alfred em SQLite.

    As conexões são abertas somente durante cada operação e fechadas
    imediatamente, evitando arquivos bloqueados no Windows.
    """

    VALID_ROLES = {
        "user",
        "assistant",
    }

    def __init__(
        self,
        database_path: str | Path,
    ) -> None:
        self.database_path = Path(
            database_path
        )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize()

    def _connect(
        self,
    ) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=15.0,
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA busy_timeout = 15000"
        )

        return connection

    def _initialize(
        self,
    ) -> None:
        connection = self._connect()

        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    role TEXT NOT NULL
                        CHECK(
                            role IN (
                                'user',
                                'assistant'
                            )
                        ),

                    content TEXT NOT NULL,

                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                    idx_messages_created_at
                ON messages(
                    created_at
                )
                """
            )

            connection.commit()

        except sqlite3.Error as error:
            connection.rollback()

            raise SQLiteStoreError(
                "Não foi possível inicializar "
                f"o histórico: {error}"
            ) from error

        finally:
            connection.close()

    def add_message(
        self,
        role: str,
        content: str,
    ) -> None:
        normalized_role = (
            str(role)
            .strip()
            .casefold()
        )

        normalized_content = str(
            content
        ).strip()

        if normalized_role not in self.VALID_ROLES:
            raise ValueError(
                f"Role inválida: {role}"
            )

        if not normalized_content:
            return

        connection = self._connect()

        try:
            connection.execute(
                """
                INSERT INTO messages (
                    role,
                    content
                )
                VALUES (?, ?)
                """,
                (
                    normalized_role,
                    normalized_content,
                ),
            )

            connection.commit()

        except sqlite3.Error as error:
            connection.rollback()

            raise SQLiteStoreError(
                "Não foi possível salvar "
                f"a mensagem: {error}"
            ) from error

        finally:
            connection.close()

    def get_recent_messages(
        self,
        limit: int = 30,
    ) -> list[ChatMessage]:
        limit = int(
            limit
        )

        if limit < 1:
            return []

        connection = self._connect()

        try:
            rows = connection.execute(
                """
                SELECT
                    role,
                    content
                FROM messages
                ORDER BY id DESC
                LIMIT ?
                """,
                (
                    limit,
                ),
            ).fetchall()

        except sqlite3.Error as error:
            raise SQLiteStoreError(
                "Não foi possível consultar "
                f"o histórico: {error}"
            ) from error

        finally:
            connection.close()

        return [
            {
                "role": str(
                    row["role"]
                ),
                "content": str(
                    row["content"]
                ),
            }
            for row in reversed(
                rows
            )
        ]

    def clear_messages(
        self,
    ) -> None:
        connection = self._connect()

        try:
            connection.execute(
                """
                DELETE FROM messages
                """
            )

            connection.commit()

        except sqlite3.Error as error:
            connection.rollback()

            raise SQLiteStoreError(
                "Não foi possível apagar "
                f"o histórico: {error}"
            ) from error

        finally:
            connection.close()

    def count_messages(
        self,
    ) -> int:
        connection = self._connect()

        try:
            row = connection.execute(
                """
                SELECT COUNT(*) AS total
                FROM messages
                """
            ).fetchone()

            if row is None:
                return 0

            return int(
                row["total"]
            )

        except sqlite3.Error as error:
            raise SQLiteStoreError(
                "Não foi possível contar "
                f"as mensagens: {error}"
            ) from error

        finally:
            connection.close()

    def close(
        self,
    ) -> None:
        """
        Método de compatibilidade.

        Não existe uma conexão persistente para encerrar,
        pois cada operação fecha sua própria conexão.
        """