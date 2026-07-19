"""SQLite persistence for past analyses.

Deliberately lightweight: the standard library `sqlite3` module with a
connection per operation. That keeps the store thread-safe under FastAPI's
threadpool without connection-pool machinery, which would be overkill here.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from app.schemas import AnalysisRecord, AnalysisResult, AnalysisSummary

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS analyses (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    char_count  INTEGER NOT NULL,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses (created_at DESC);
"""


class AnalysisStore:
    """Stores and retrieves `AnalysisRecord`s in a SQLite database."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = str(db_path)
        with closing(self._connect()) as conn, conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, filename: str, char_count: int, result: AnalysisResult) -> AnalysisRecord:
        record = AnalysisRecord(
            id=uuid.uuid4().hex,
            filename=filename,
            created_at=datetime.now(UTC),
            char_count=char_count,
            result=result,
        )
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO analyses (id, filename, created_at, char_count, result_json)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.filename,
                    record.created_at.isoformat(),
                    record.char_count,
                    record.result.model_dump_json(),
                ),
            )
        return record

    def list_summaries(self, limit: int = 50) -> list[AnalysisSummary]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, filename, created_at, char_count, result_json"
                " FROM analyses ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        summaries: list[AnalysisSummary] = []
        for row in rows:
            result = AnalysisResult.model_validate_json(row["result_json"])
            summaries.append(
                AnalysisSummary(
                    id=row["id"],
                    filename=row["filename"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    char_count=row["char_count"],
                    summary=result.summary,
                    sentiment=result.sentiment,
                )
            )
        return summaries

    def get(self, analysis_id: str) -> AnalysisRecord | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT id, filename, created_at, char_count, result_json"
                " FROM analyses WHERE id = ?",
                (analysis_id,),
            ).fetchone()
        if row is None:
            return None
        return AnalysisRecord(
            id=row["id"],
            filename=row["filename"],
            created_at=datetime.fromisoformat(row["created_at"]),
            char_count=row["char_count"],
            result=AnalysisResult.model_validate_json(row["result_json"]),
        )

    def delete(self, analysis_id: str) -> bool:
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
            return cursor.rowcount > 0
