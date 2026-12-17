"""Local SQLite storage for saved conversations and their source references."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Literal

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatSummary:
    id: str
    title: str
    updated_at: str


@dataclass(frozen=True)
class StoredMessage:
    id: int
    role: Role
    content: str
    sources: list[dict[str, Any]]
    created_at: str


class ChatMemory:
    """Persist chat transcripts on this machine and expose recent model context."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS messages_chat_id_id ON messages(chat_id, id)"
            )

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_chat(self, title: str = "New chat") -> str:
        chat_id = str(uuid.uuid4())
        now = self._now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (chat_id, title[:80], now, now),
            )
        return chat_id

    def list_chats(self) -> list[ChatSummary]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, title, updated_at FROM chats ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [
            ChatSummary(id=row["id"], title=row["title"], updated_at=row["updated_at"])
            for row in rows
        ]

    def get_messages(self, chat_id: str) -> list[StoredMessage]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, role, content, sources_json, created_at
                FROM messages WHERE chat_id = ? ORDER BY id
                """,
                (chat_id,),
            ).fetchall()
        return [
            StoredMessage(
                id=row["id"],
                role=row["role"],
                content=row["content"],
                sources=json.loads(row["sources_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_recent_history(self, chat_id: str, turns: int) -> list[tuple[str, str]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT role, content FROM messages
                WHERE chat_id = ? ORDER BY id DESC LIMIT ?
                """,
                (chat_id, turns * 2),
            ).fetchall()
        return [(row["role"], row["content"]) for row in reversed(rows)]

    def add_message(
        self,
        chat_id: str,
        role: Role,
        content: str,
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported chat role: {role}")
        now = self._now()
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO messages (chat_id, role, content, sources_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (chat_id, role, content, json.dumps(sources or [], ensure_ascii=False), now),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("The chat message was not saved.")
            if role == "user":
                connection.execute(
                    """
                    UPDATE chats
                    SET title = CASE WHEN title = 'New chat' THEN substr(?, 1, 80) ELSE title END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (content.strip() or "New chat", now, chat_id),
                )
            else:
                connection.execute(
                    "UPDATE chats SET updated_at = ? WHERE id = ?",
                    (now, chat_id),
                )

    def clear_all(self) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM messages")
            connection.execute("DELETE FROM chats")

