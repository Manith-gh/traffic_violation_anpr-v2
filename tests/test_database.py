import csv
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

from database import ViolationDatabase


class ViolationDatabaseDeduplicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.database = ViolationDatabase(
            database_path=root / "violations.db",
            evidence_dir=root / "evidence",
        )
        self.timestamp = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def add_violation(
        self,
        *,
        tracker_id: int,
        plate_number: str = "UNKNOWN",
        violation_type: str = "Rider Without Helmet",
        timestamp: datetime | None = None,
        session_id: str | None = None,
    ) -> int | None:
        return self.database.add_violation(
            tracker_id=tracker_id,
            violation_type=violation_type,
            vehicle_type="motorcycle",
            plate_number=plate_number,
            ocr_confidence=0.4,
            frame_image_path="frame.jpg",
            plate_image_path="plate.jpg",
            timestamp=timestamp or self.timestamp,
            session_id=session_id,
        )

    def test_tracker_and_violation_are_deduplicated_permanently_in_session(self) -> None:
        record_id = self.add_violation(tracker_id=4, session_id="video-a")

        duplicate_id = self.add_violation(
            tracker_id=4,
            violation_type="Rider Without Helmet",
            timestamp=self.timestamp + timedelta(seconds=299),
            session_id="video-a",
        )
        after_cooldown_id = self.add_violation(
            tracker_id=4,
            timestamp=self.timestamp + timedelta(seconds=301),
            session_id="video-a",
        )

        self.assertIsNotNone(record_id)
        self.assertIsNone(duplicate_id)
        self.assertIsNone(after_cooldown_id)
        self.assertEqual(self.database.count_violations(), 1)

    def test_same_tracker_violation_is_allowed_in_a_different_session(self) -> None:
        self.add_violation(tracker_id=4, session_id="video-a")

        record_id = self.add_violation(
            tracker_id=4,
            timestamp=self.timestamp + timedelta(seconds=301),
            session_id="video-b",
        )

        self.assertIsNotNone(record_id)
        self.assertEqual(self.database.count_violations(), 2)

    def test_normalized_plate_cooldown_is_scoped_by_violation_type(self) -> None:
        self.add_violation(
            tracker_id=1,
            plate_number="UP15DJ1493",
            session_id="video-a",
        )

        duplicate_id = self.add_violation(
            tracker_id=2,
            plate_number="UP 15 DJ 1493",
            timestamp=self.timestamp + timedelta(seconds=59),
            session_id="video-b",
        )
        other_type_id = self.add_violation(
            tracker_id=2,
            plate_number="UP 15 DJ 1493",
            violation_type="Wrong Way",
            timestamp=self.timestamp + timedelta(seconds=59),
            session_id="video-a",
        )
        expired_cooldown_id = self.add_violation(
            tracker_id=3,
            plate_number="UP15DJ1493",
            timestamp=self.timestamp + timedelta(seconds=301),
            session_id="video-c",
        )

        self.assertIsNone(duplicate_id)
        self.assertIsNotNone(other_type_id)
        self.assertIsNotNone(expired_cooldown_id)
        self.assertEqual(self.database.count_violations(), 3)

    def test_same_track_cannot_be_logged_again_after_cooldown_in_session(self) -> None:
        self.add_violation(
            tracker_id=1,
            plate_number="UP15DJ1493",
            session_id="video-a",
        )

        duplicate_id = self.add_violation(
            tracker_id=1,
            plate_number="UP 15 DJ 1493",
            timestamp=self.timestamp + timedelta(seconds=301),
            session_id="video-a",
        )

        self.assertIsNone(duplicate_id)
        self.assertEqual(self.database.count_violations(), 1)

    def test_recent_valid_plate_deduplicates_reassigned_track(self) -> None:
        self.add_violation(
            tracker_id=1,
            plate_number="UP15DJ1493",
            session_id="video-a",
        )

        self.assertTrue(
            self.database.has_recent_violation(
                tracker_id=28,
                violation_type="Rider Without Helmet",
                plate_number="UP 15 DJ 1493",
                timestamp=self.timestamp + timedelta(seconds=299),
                session_id="video-a",
            )
        )

    def test_distinct_violations_for_same_track_are_independent(self) -> None:
        self.add_violation(
            tracker_id=1,
            violation_type="Rider Without Helmet",
            session_id="video-a",
        )

        distinct_violation_id = self.add_violation(
            tracker_id=1,
            violation_type="Wrong Way",
            session_id="video-a",
        )

        self.assertIsNotNone(distinct_violation_id)

    def test_tracker_id_is_persisted_and_exported_with_violation_and_plate(self) -> None:
        self.add_violation(
            tracker_id=42,
            plate_number="UP15DJ1493",
            violation_type="Rider Without Helmet",
            session_id="video-a",
        )

        record = self.database.list_violations()[0]
        exported = next(
            csv.DictReader(StringIO(self.database.records_to_csv([record])))
        )

        self.assertEqual(record["tracker_id"], 42)
        self.assertEqual(record["violation_type"], "Rider Without Helmet")
        self.assertEqual(record["plate_number"], "UP15DJ1493")
        self.assertEqual(exported["tracker_id"], "42")
        self.assertEqual(exported["violation_type"], "Rider Without Helmet")
        self.assertEqual(exported["plate_number"], "UP15DJ1493")

    def test_better_plate_read_updates_existing_record_evidence(self) -> None:
        record_id = self.add_violation(
            tracker_id=7,
            plate_number="UP15DJ",
            session_id="video-a",
        )
        assert record_id is not None

        updated = self.database.update_violation_plate(
            violation_id=record_id,
            plate_number="UP15DJ1493",
            ocr_confidence=0.88,
            plate_image_path="clear-plate.jpg",
        )
        rejected = self.database.update_violation_plate(
            violation_id=record_id,
            plate_number="UP15DJ",
            ocr_confidence=0.99,
            plate_image_path="worse-plate.jpg",
        )

        record = self.database.list_violations()[0]
        self.assertTrue(updated)
        self.assertFalse(rejected)
        self.assertEqual(record["plate_number"], "UP15DJ1493")
        self.assertEqual(record["ocr_confidence"], 0.88)
        self.assertEqual(record["plate_image_path"], "clear-plate.jpg")

    def test_initialization_migrates_existing_database(self) -> None:
        legacy_path = Path(self.temp_dir.name) / "legacy.db"
        with closing(sqlite3.connect(legacy_path)) as connection:
            connection.execute(
                """
                CREATE TABLE violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    tracker_id INTEGER NOT NULL,
                    violation_type TEXT NOT NULL,
                    vehicle_type TEXT NOT NULL,
                    plate_number TEXT NOT NULL,
                    ocr_confidence REAL NOT NULL,
                    frame_image_path TEXT NOT NULL,
                    plate_image_path TEXT NOT NULL
                )
                """
            )
            connection.commit()

        ViolationDatabase(
            legacy_path, Path(self.temp_dir.name) / "legacy-evidence"
        )

        with closing(sqlite3.connect(legacy_path)) as connection:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(violations)")
            }
        self.assertIn("session_id", columns)


if __name__ == "__main__":
    unittest.main()
