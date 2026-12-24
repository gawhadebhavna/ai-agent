from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

UTC = timezone.utc
from pathlib import Path
from typing import Any

_CREDENTIAL_ASSIGNMENT = re.compile(
    r'''(?i)(\b(?:password|passwd|pwd|client[_ -]?secret|secret[_ -]?value|secret|api[_-]?key|token)\b["'`]?[ \t]*[:=][ \t]*)'''
    r'''(<[^>\r\n]*>|"[^"\r\n]*"|'[^'\r\n]*'|`[^`\r\n]*`|[^\s,;'"`]+)'''
)
_CREDENTIAL_HEADER = re.compile(r"(?i)(\bAuthorization[ \t]*:[ \t]*(?:Basic|Bearer)[ \t]+)[^\s'\"]+")
_COOKIE_HEADER = re.compile(r"(?im)(\bCookie[ \t]*:[ \t]*)(?=[\w-]+=)[^\r\n]+")
_BARE_USER_CREDENTIAL = re.compile(
    r"""(?i)(\b(?:password|passwd|pwd|secret|api[_-]?key|token|client_secret)\b[ \t]+)["']?[^\s"',;}{:=]+"""
)
_PLACEHOLDERS = {"<value>", "<secret value>", "<your-secret-value>", "<paste value here>", "<the actual value>"}


def _redact_message(text: str, *, assistant: bool = False) -> str:
    def redact_value(match: re.Match) -> str:
        if assistant and match[2].lower() in _PLACEHOLDERS:
            return match[0]
        return f"{match[1]}[REDACTED]"

    text = _CREDENTIAL_HEADER.sub(r"\1[REDACTED]", text)
    text = _COOKIE_HEADER.sub(r"\1[REDACTED]", text)
    text = _CREDENTIAL_ASSIGNMENT.sub(redact_value, text)
    return text if assistant else _BARE_USER_CREDENTIAL.sub(r"\1[REDACTED]", text)


class SessionRepository:
    """Manages migration sessions and conversation history in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _initialize(self) -> None:
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id      TEXT PRIMARY KEY,
                    migration_phase TEXT NOT NULL DEFAULT 'INIT',
                    cloud_provider  TEXT,
                    source_system   TEXT,
                    phase_data      TEXT NOT NULL DEFAULT '{}',
                    completed_phases TEXT NOT NULL DEFAULT '[]',
                    created_at      TEXT NOT NULL,
                    updated_at      TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversation_history (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id      TEXT NOT NULL REFERENCES sessions(session_id),
                    role            TEXT NOT NULL,
                    content         TEXT NOT NULL,
                    redacted_content TEXT NOT NULL,
                    timestamp       TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pending_approvals (
                    approval_id     TEXT PRIMARY KEY,
                    session_id      TEXT NOT NULL REFERENCES sessions(session_id),
                    status          TEXT NOT NULL DEFAULT 'pending',
                    tool_name       TEXT NOT NULL,
                    tool_args       TEXT NOT NULL DEFAULT '{}',
                    summary         TEXT NOT NULL,
                    cloud_resource_type TEXT,
                    expires_at      TEXT NOT NULL,
                    created_at      TEXT NOT NULL,
                    resolved_at     TEXT
                );
                """
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def create_session(self, session_id: str) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, migration_phase, phase_data, completed_phases, created_at, updated_at)
                VALUES (?, 'INIT', '{}', '[]', ?, ?)
                """,
                (session_id, now, now),
            )
            conn.commit()
        return self.get_session(session_id)  # type: ignore[return-value]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["phase_data"] = json.loads(d["phase_data"])
        d["completed_phases"] = json.loads(d["completed_phases"])
        return d

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT session_id, migration_phase, source_system, cloud_provider, created_at, updated_at
                FROM sessions ORDER BY updated_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> bool:
        with closing(sqlite3.connect(self._db_path)) as conn, conn:
            conn.execute("DELETE FROM conversation_history WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM pending_approvals WHERE session_id = ?", (session_id,))
            return conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,)).rowcount == 1

    def update_phase(
        self,
        session_id: str,
        phase: str,
        *,
        phase_data_patch: dict[str, Any] | None = None,
        cloud_provider: str | None = None,
        source_system: str | None = None,
    ) -> None:
        session = self.get_session(session_id)
        if session is None:
            return
        now = datetime.now(UTC).isoformat()
        merged_data: dict[str, Any] = session["phase_data"]
        if phase_data_patch:
            merged_data.update(phase_data_patch)

        # Track completed phases
        completed: list[str] = session["completed_phases"]
        prev = session["migration_phase"]
        if prev != phase and prev not in completed:
            completed.append(prev)

        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute(
                """
                UPDATE sessions
                SET migration_phase = ?,
                    phase_data = ?,
                    completed_phases = ?,
                    cloud_provider = COALESCE(?, cloud_provider),
                    source_system = COALESCE(?, source_system),
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    phase,
                    json.dumps(merged_data),
                    json.dumps(completed),
                    cloud_provider,
                    source_system,
                    now,
                    session_id,
                ),
            )
            conn.commit()

    def patch_phase_data(self, session_id: str, patch: dict[str, Any]) -> None:
        """Merge patch into phase_data without changing the phase."""
        session = self.get_session(session_id)
        if session is None:
            return
        merged: dict[str, Any] = session["phase_data"]
        merged.update(patch)
        now = datetime.now(UTC).isoformat()
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute(
                "UPDATE sessions SET phase_data = ?, updated_at = ? WHERE session_id = ?",
                (json.dumps(merged), now, session_id),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Conversation history
    # ------------------------------------------------------------------

    def append_message(self, session_id: str, role: str, content: str) -> None:
        redacted = _redact_message(content, assistant=role == "assistant")
        now = datetime.now(UTC).isoformat()
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute(
                """
                INSERT INTO conversation_history (session_id, role, content, redacted_content, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, redacted, now),
            )
            conn.commit()

    def get_history(self, session_id: str, limit: int = 30) -> list[dict[str, Any]]:
        """Return redacted conversation history (newest last)."""
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT role, CASE WHEN role = 'assistant' THEN content ELSE redacted_content END AS content, timestamp
                FROM conversation_history
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        history = [dict(row) for row in reversed(rows)]
        for entry in history:
            if entry["role"] == "assistant":
                entry["content"] = _redact_message(entry["content"], assistant=True)
        return history

    def get_raw_history(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Return raw (un-redacted) history for LLM context injection (credentials stay in mem)."""
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT role, content, timestamp
                FROM conversation_history
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return list(reversed([dict(r) for r in rows]))

    # ------------------------------------------------------------------
    # Pending approvals
    # ------------------------------------------------------------------

    def create_approval(
        self,
        *,
        approval_id: str,
        session_id: str,
        tool_name: str,
        tool_args: dict[str, Any],
        summary: str,
        expires_at: datetime,
        cloud_resource_type: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO pending_approvals
                    (approval_id, session_id, status, tool_name, tool_args, summary, cloud_resource_type, expires_at, created_at)
                VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    session_id,
                    tool_name,
                    json.dumps(tool_args),
                    summary,
                    cloud_resource_type,
                    expires_at.isoformat(),
                    now,
                ),
            )
            conn.commit()

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM pending_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["tool_args"] = json.loads(d["tool_args"])
        return d

    def resolve_approval(self, approval_id: str, status: str) -> None:
        now = datetime.now(UTC).isoformat()
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute(
                "UPDATE pending_approvals SET status = ?, resolved_at = ? WHERE approval_id = ?",
                (status, now, approval_id),
            )
            conn.commit()

    def list_pending_approvals(self, session_id: str) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM pending_approvals
                WHERE session_id = ? AND status = 'pending'
                ORDER BY created_at ASC
                """,
                (session_id,),
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["tool_args"] = json.loads(d["tool_args"])
            result.append(d)
        return result
