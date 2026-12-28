"""SQLite persistence and evidence path helpers for violation records."""

from __future__ import annotations

import csv
import logging
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

if __package__:
    from .config import COOLDOWN_SECONDS, DATABASE_PATH, EVIDENCE_DIR
else:
    from config import COOLDOWN_SECONDS, DATABASE_PATH, EVIDENCE_DIR

LOGGER = logging.getLogger(__name__)
PLATE_COOLDOWN_SECONDS = COOLDOWN_SECONDS
INDIAN_PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    tracker_id INTEGER NOT NULL,
    violation_type TEXT NOT NULL,
    vehicle_type TEXT NOT NULL,
    plate_number TEXT NOT NULL,
    ocr_confidence REAL NOT NULL,
    frame_image_path TEXT NOT NULL,
    plate_image_path TEXT NOT NULL,
    session_id TEXT
)
"""

CSV_COLUMNS = (
    "id",
    "timestamp",
    "violation_type",
    "tracker_id",
    "vehicle_type",
    "plate_number",
    "ocr_confidence",
    "frame_image_path",
    "plate_image_path",
)


def _normalize_plate_number(plate_number: str) -> str:
    normalized = re.sub(r"[^A-Z0-9]", "", plate_number.upper())
    return normalized if len(normalized) >= 6 else ""


def _is_better_plate_read(
    current_text: str,
    current_confidence: float,
    candidate_text: str,
    candidate_confidence: float,
) -> bool:
    current = _normalize_plate_number(current_text)
    candidate = _normalize_plate_number(candidate_text)
    if not candidate:
        return False
    current_valid = bool(INDIAN_PLATE_PATTERN.fullmatch(current))
    candidate_valid = bool(INDIAN_PLATE_PATTERN.fullmatch(candidate))
    return (candidate_valid, len(candidate), candidate_confidence) > (
        current_valid,
        len(current),
        current_confidence,
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class ViolationDatabase:
    """Manage violation records in a local SQLite database."""

    def __init__(
        self,
        database_path: Path | str = DATABASE_PATH,
        evidence_dir: Path | str = EVIDENCE_DIR,
    ) -> None:
        self.database_path = Path(database_path)
        self.evidence_dir = Path(evidence_dir)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(SCHEMA)
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(violations)")
            }
            if "session_id" not in columns:
                connection.execute(
                    "ALTER TABLE violations ADD COLUMN session_id TEXT"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_violations_timestamp "
                "ON violations(timestamp)"
            )
            # Keep a lookup index; add_violation enforces the permanent
            # session/track/type key while holding an immediate transaction.
            connection.execute(
                "DROP INDEX IF EXISTS idx_violations_session_tracker_type"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS "
                "idx_violations_session_tracker_type "
                "ON violations(session_id, tracker_id, violation_type, timestamp)"
            )

    @staticmethod
    def _is_recent_timestamp(
        value: str, occurred_at: datetime, cooldown_seconds: int
    ) -> bool:
        try:
            recorded_at = datetime.fromisoformat(value)
        except ValueError:
            LOGGER.warning("Ignoring malformed violation timestamp %r", value)
            return False
        cutoff = _as_utc(occurred_at) - timedelta(seconds=cooldown_seconds)
        normalized_recorded_at = _as_utc(recorded_at)
        return cutoff <= normalized_recorded_at <= _as_utc(occurred_at)

    @staticmethod
    def _has_session_violation(
        connection: sqlite3.Connection,
        *,
        tracker_id: int,
        violation_type: str,
        session_id: str | None,
    ) -> bool:
        if session_id is None:
            query = (
                "SELECT 1 FROM violations "
                "WHERE session_id IS NULL AND tracker_id = ? "
                "AND violation_type = ? LIMIT 1"
            )
            parameters: tuple[Any, ...] = (tracker_id, violation_type)
        else:
            query = (
                "SELECT 1 FROM violations "
                "WHERE session_id = ? AND tracker_id = ? "
                "AND violation_type = ? LIMIT 1"
            )
            parameters = (session_id, tracker_id, violation_type)
        return connection.execute(query, parameters).fetchone() is not None

    def has_session_violation(
        self,
        *,
        tracker_id: int,
        violation_type: str,
        session_id: str | None,
    ) -> bool:
        """Check whether this track/type pair was recorded in the session."""
        with self._connect() as connection:
            return self._has_session_violation(
                connection,
                tracker_id=tracker_id,
                violation_type=violation_type,
                session_id=session_id,
            )

    def _has_recent_violation(
        self,
        connection: sqlite3.Connection,
        *,
        tracker_id: int,
        violation_type: str,
        plate_number: str,
        occurred_at: datetime,
        session_id: str | None,
        cooldown_seconds: int,
    ) -> bool:
        tracker_query = (
            "SELECT timestamp FROM violations "
            "WHERE tracker_id = ? AND violation_type = ?"
        )
        tracker_parameters: tuple[Any, ...] = (tracker_id, violation_type)
        if session_id is not None:
            tracker_query += " AND session_id = ?"
            tracker_parameters += (session_id,)
        for record in connection.execute(tracker_query, tracker_parameters):
            if self._is_recent_timestamp(
                record["timestamp"], occurred_at, cooldown_seconds
            ):
                return True

        normalized_plate = _normalize_plate_number(plate_number)
        if not INDIAN_PLATE_PATTERN.fullmatch(normalized_plate):
            return False
        for record in connection.execute(
            """
            SELECT plate_number, timestamp FROM violations
            WHERE violation_type = ? AND plate_number != ''
            """,
            (violation_type,),
        ):
            if _normalize_plate_number(record["plate_number"]) != normalized_plate:
                continue
            if self._is_recent_timestamp(
                record["timestamp"], occurred_at, cooldown_seconds
            ):
                return True
        return False

    def has_recent_violation(
        self,
        *,
        tracker_id: int,
        violation_type: str,
        plate_number: str = "",
        timestamp: datetime | None = None,
        session_id: str | None = None,
        cooldown_seconds: int = COOLDOWN_SECONDS,
    ) -> bool:
        """Check the tracker key and valid-plate fallback within the cooldown."""
        occurred_at = timestamp or datetime.now().astimezone()
        with self._connect() as connection:
            return self._has_recent_violation(
                connection,
                tracker_id=tracker_id,
                violation_type=violation_type,
                plate_number=plate_number,
                occurred_at=occurred_at,
                session_id=session_id,
                cooldown_seconds=cooldown_seconds,
            )

    def add_violation(
        self,
        *,
        tracker_id: int,
        violation_type: str,
        vehicle_type: str,
        plate_number: str,
        ocr_confidence: float,
        frame_image_path: Path | str,
        plate_image_path: Path | str,
        timestamp: datetime | None = None,
        session_id: str | None = None,
        cooldown_seconds: int = COOLDOWN_SECONDS,
    ) -> int | None:
        """Insert once per session/track/type, returning None for duplicates."""
        occurred_at_time = timestamp or datetime.now().astimezone()
        occurred_at = occurred_at_time.isoformat(timespec="seconds")
        values = (
            occurred_at,
            tracker_id,
            violation_type,
            vehicle_type,
            plate_number,
            float(ocr_confidence),
            str(frame_image_path),
            str(plate_image_path),
            session_id,
        )
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if self._has_session_violation(
                connection,
                tracker_id=tracker_id,
                violation_type=violation_type,
                session_id=session_id,
            ):
                return None
            if self._has_recent_violation(
                connection,
                tracker_id=tracker_id,
                violation_type=violation_type,
                plate_number=plate_number,
                occurred_at=occurred_at_time,
                session_id=session_id,
                cooldown_seconds=cooldown_seconds,
            ):
                return None

            cursor = connection.execute(
                """
                INSERT INTO violations (
                    timestamp, tracker_id, violation_type, vehicle_type,
                    plate_number, ocr_confidence, frame_image_path,
                    plate_image_path, session_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )
            return int(cursor.lastrowid)

    def update_violation_plate(
        self,
        *,
        violation_id: int,
        plate_number: str,
        ocr_confidence: float,
        plate_image_path: Path | str,
    ) -> bool:
        """Upgrade a record's plate and evidence only when the read improves."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT plate_number, ocr_confidence FROM violations WHERE id = ?
                """,
                (violation_id,),
            ).fetchone()
            if row is None:
                return False
            if not _is_better_plate_read(
                row["plate_number"],
                float(row["ocr_confidence"]),
                plate_number,
                float(ocr_confidence),
            ):
                return False
            connection.execute(
                """
                UPDATE violations
                SET plate_number = ?, ocr_confidence = ?, plate_image_path = ?
                WHERE id = ?
                """,
                (
                    plate_number,
                    float(ocr_confidence),
                    str(plate_image_path),
                    violation_id,
                ),
            )
            return True

    def list_violations(
        self, *, search: str = "", violation_type: str = "All"
    ) -> list[dict[str, Any]]:
        """Return records newest-first, optionally filtered by text and type."""
        clauses: list[str] = []
        parameters: list[str] = []
        if violation_type != "All":
            clauses.append("violation_type = ?")
            parameters.append(violation_type)
        if search.strip():
            clauses.append(
                "(plate_number LIKE ? OR vehicle_type LIKE ? OR "
                "CAST(tracker_id AS TEXT) LIKE ?)"
            )
            term = f"%{search.strip()}%"
            parameters.extend((term, term, term))
        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {', '.join(CSV_COLUMNS)} FROM violations "
                f"{where_clause} ORDER BY timestamp DESC, id DESC",
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def count_violations(self) -> int:
        """Return the number of saved violation records."""
        with self._connect() as connection:
            result = connection.execute(
                "SELECT COUNT(*) FROM violations"
            ).fetchone()
        return int(result[0])

    def clear(self) -> None:
        """Delete all violation rows and their generated evidence files."""
        records = self.list_violations()
        with self._connect() as connection:
            connection.execute("DELETE FROM violations")
        for record in records:
            for key in ("frame_image_path", "plate_image_path"):
                image_path = Path(record[key]).resolve()
                try:
                    image_path.relative_to(self.evidence_dir.resolve())
                except ValueError:
                    LOGGER.warning("Skipping evidence outside evidence folder: %s", image_path)
                    continue
                if image_path.is_file():
                    image_path.unlink()

    @staticmethod
    def records_to_csv(records: list[dict[str, Any]]) -> str:
        """Serialize violation records as UTF-8-friendly CSV text."""
        from io import StringIO

        output = StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
        return output.getvalue()
