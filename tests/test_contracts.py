from __future__ import annotations

import json
import sqlite3
import sys
import unittest
from datetime import datetime, timezone
from subprocess import CompletedProcess
from unittest.mock import patch

from pydantic import TypeAdapter, ValidationError

from app.main import app
from app.config import model_config
from app.models.qwen import parse_qwen_visual_result
import app.models.embedding as embedding
from app.models.embedding import _normalize_vectors
from app.schemas import UUIDString
from app.services.media import effective_segment_seconds, normalize_audio_events, video_segment_ranges
from app.services.question_answer import _is_asset_count_question, _validate_answer_citations
from app.services.search import _valid_vector, collect_question_sources
from app.workers.analysis import _synthesize_multimodal_result, _upsert_events, _upsert_segments, _verify_speech_quotes
from app.workers.runtime import recover_interrupted_jobs


class ContractTests(unittest.TestCase):
    def test_video_segment_ranges_skip_rounding_only_tail(self) -> None:
        ranges = video_segment_ranges(600.012, 30, 2)
        self.assertEqual(len(ranges), 20)
        self.assertAlmostEqual(ranges[-1][0], 570.0)
        self.assertAlmostEqual(ranges[-1][1], 600.012)
        self.assertTrue(all(end > start for start, end in ranges))

    def test_multimodal_result_marks_visual_evidence_available(self) -> None:
        result = _synthesize_multimodal_result(
            {
                "summary": "В кадре человек.",
                "observations": [{"text": "человек"}],
                "events": [],
                "screen_text": [],
                "interpretations": [],
            },
            "",
            [],
            [],
            audio_available=True,
            audio_enabled=True,
        )
        self.assertEqual(result["evidence"]["visual"]["status"], "available")
        self.assertEqual(result["evidence"]["visual"]["count"], 1)

    def test_speech_quote_uses_matching_whisper_interval(self) -> None:
        quotes, rejected = _verify_speech_quotes(
            [{"text": "редкая фраза", "start_sec": 1, "end_sec": 2}],
            "редкая фраза",
            [{"text": "редкая фраза", "start_sec": 1100, "end_sec": 1105}],
        )
        self.assertEqual(rejected, 0)
        self.assertEqual(quotes[0]["start_sec"], 1100)
        self.assertEqual(quotes[0]["end_sec"], 1105)

    def test_speech_quote_without_whisper_interval_is_rejected(self) -> None:
        quotes, rejected = _verify_speech_quotes(
            [{"text": "редкая фраза", "start_sec": 1, "end_sec": 2}],
            "редкая фраза",
            [],
        )
        self.assertEqual(quotes, [])
        self.assertEqual(rejected, 1)

    def test_reprocessing_segments_matches_ids_by_evidence_not_ordinal(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(
            """
            CREATE TABLE segments (
                id TEXT PRIMARY KEY, analysis_id TEXT, kind TEXT,
                start_sec REAL, end_sec REAL, text TEXT, language TEXT,
                speaker_id TEXT, evidence_kind TEXT, review_status TEXT DEFAULT 'unreviewed',
                revision INTEGER DEFAULT 1, created_at TEXT, updated_at TEXT
            );
            INSERT INTO segments (id, analysis_id, kind, start_sec, end_sec, text, created_at, updated_at)
            VALUES ('old-a', 'analysis', 'transcript', 0, 2, 'первый', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
            INSERT INTO segments (id, analysis_id, kind, start_sec, end_sec, text, created_at, updated_at)
            VALUES ('old-b', 'analysis', 'transcript', 2, 4, 'второй', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
            """
        )
        _upsert_segments(
            connection,
            "analysis",
            "transcript",
            [
                {"start_sec": -2, "end_sec": 0, "text": "новый"},
                {"start_sec": 2, "end_sec": 4, "text": "второй"},
                {"start_sec": 0, "end_sec": 2, "text": "первый"},
            ],
            "2026-01-02T00:00:00+00:00",
            "ru",
        )
        rows = connection.execute("SELECT id, text FROM segments ORDER BY start_sec").fetchall()
        self.assertEqual([(row["id"], row["text"]) for row in rows[:2]], [
            (rows[0]["id"], "новый"), ("old-a", "первый"),
        ])
        self.assertEqual(rows[2]["id"], "old-b")
        self.assertEqual(rows[2]["text"], "второй")

    def test_startup_recovery_can_requeue_recent_running_jobs_after_lease(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        now = datetime.now(timezone.utc).isoformat()
        previous = (datetime.now(timezone.utc).replace(microsecond=0)).isoformat()
        connection.executescript(
            """
            CREATE TABLE analyses (id TEXT PRIMARY KEY, status TEXT, created_at TEXT, updated_at TEXT);
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY, type TEXT, analysis_id TEXT, dedupe_key TEXT,
                status TEXT, stage TEXT, progress TEXT, attempt INTEGER,
                error TEXT, cancel_requested INTEGER DEFAULT 0,
                created_at TEXT, started_at TEXT, finished_at TEXT, updated_at TEXT
            );
            """
        )
        connection.execute("INSERT INTO analyses VALUES ('a', 'running', ?, ?)", (previous, previous))
        connection.execute(
            "INSERT INTO jobs (id, type, analysis_id, status, stage, progress, attempt, created_at, updated_at) VALUES ('j', 'analysis', 'a', 'running', 'vision', '{}', 1, ?, ?)",
            (previous, previous),
        )
        recovered = recover_interrupted_jobs(
            connection,
            now_factory=lambda: now,
            id_factory=lambda: "legacy",
            recover_all_running=True,
        )
        self.assertEqual(recovered, ["a"])
        self.assertEqual(connection.execute("SELECT status FROM analyses WHERE id = 'a'").fetchone()[0], "queued")
        self.assertEqual(connection.execute("SELECT status FROM jobs WHERE id = 'j'").fetchone()[0], "queued")

    def test_reprocessing_changed_segment_keeps_old_source_as_superseded(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(
            """
            CREATE TABLE segments (
                id TEXT PRIMARY KEY, analysis_id TEXT, kind TEXT,
                start_sec REAL, end_sec REAL, text TEXT, language TEXT,
                speaker_id TEXT, evidence_kind TEXT DEFAULT 'speech',
                review_status TEXT DEFAULT 'unreviewed', revision INTEGER DEFAULT 1,
                created_at TEXT, updated_at TEXT
            );
            INSERT INTO segments
                (id, analysis_id, kind, start_sec, end_sec, text, created_at, updated_at)
            VALUES ('old', 'analysis', 'transcript', 0, 2, 'старый текст', '2026-01-01', '2026-01-01');
            """
        )
        _upsert_segments(
            connection,
            "analysis",
            "transcript",
            [{"start_sec": 0, "end_sec": 2, "text": "новый текст"}],
            "2026-01-02",
            "ru",
        )
        rows = connection.execute(
            "SELECT id, text, review_status FROM segments"
        ).fetchall()
        self.assertEqual(len(rows), 2)
        old = next(row for row in rows if row["id"] == "old")
        new = next(row for row in rows if row["id"] != "old")
        self.assertEqual((old["text"], old["review_status"]), ("старый текст", "superseded"))
        self.assertEqual(new["text"], "новый текст")

    def test_reprocessing_identical_segment_keeps_id_and_review_status(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(
            """
            CREATE TABLE segments (
                id TEXT PRIMARY KEY, analysis_id TEXT, kind TEXT,
                start_sec REAL, end_sec REAL, text TEXT, language TEXT,
                speaker_id TEXT, evidence_kind TEXT DEFAULT 'speech',
                review_status TEXT DEFAULT 'unreviewed', revision INTEGER DEFAULT 1,
                created_at TEXT, updated_at TEXT
            );
            INSERT INTO segments
                (id, analysis_id, kind, start_sec, end_sec, text, language,
                 review_status, created_at, updated_at)
            VALUES ('stable', 'analysis', 'transcript', 0, 2, 'одинаковый текст', 'ru',
                    'confirmed', '2026-01-01', '2026-01-01');
            """
        )
        _upsert_segments(
            connection,
            "analysis",
            "transcript",
            [{"start_sec": 0, "end_sec": 2, "text": "одинаковый текст"}],
            "2026-01-02",
            "ru",
        )
        row = connection.execute(
            "SELECT id, review_status FROM segments WHERE analysis_id = 'analysis'"
        ).fetchone()
        self.assertEqual((row["id"], row["review_status"]), ("stable", "confirmed"))

    def test_reprocessing_changed_event_keeps_old_source_as_superseded(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(
            """
            CREATE TABLE events (
                id TEXT PRIMARY KEY, analysis_id TEXT, category TEXT, label TEXT,
                start_sec REAL, end_sec REAL, score REAL,
                evidence_kind TEXT, details TEXT DEFAULT '{}',
                review_status TEXT DEFAULT 'unreviewed', revision INTEGER DEFAULT 1,
                created_at TEXT, updated_at TEXT
            );
            INSERT INTO events
                (id, analysis_id, category, label, start_sec, end_sec, evidence_kind, created_at, updated_at)
            VALUES ('old', 'analysis', 'visual', 'старое событие', 0, 2, 'visual', '2026-01-01', '2026-01-01');
            """
        )
        _upsert_events(
            connection,
            "analysis",
            "visual",
            [{"category": "visual", "label": "новое событие", "start_sec": 0, "end_sec": 2}],
            "2026-01-02",
        )
        rows = connection.execute(
            "SELECT id, label, review_status FROM events"
        ).fetchall()
        self.assertEqual(len(rows), 2)
        old = next(row for row in rows if row["id"] == "old")
        new = next(row for row in rows if row["id"] != "old")
        self.assertEqual((old["label"], old["review_status"]), ("старое событие", "superseded"))
        self.assertEqual(new["label"], "новое событие")

    def test_reprocessing_changed_event_details_keeps_old_source_as_superseded(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(
            """
            CREATE TABLE events (
                id TEXT PRIMARY KEY, analysis_id TEXT, category TEXT, label TEXT,
                start_sec REAL, end_sec REAL, score REAL,
                evidence_kind TEXT, details TEXT DEFAULT '{}',
                review_status TEXT DEFAULT 'confirmed', revision INTEGER DEFAULT 1,
                created_at TEXT, updated_at TEXT
            );
            INSERT INTO events
                (id, analysis_id, category, label, start_sec, end_sec, score, evidence_kind, details, created_at, updated_at)
            VALUES ('old', 'analysis', 'visual', 'жест', 0, 2, 0.8, 'visual', '{"finger_count":2}', '2026-01-01', '2026-01-01');
            """
        )
        _upsert_events(
            connection,
            "analysis",
            "visual",
            [{"category": "visual", "label": "жест", "start_sec": 0, "end_sec": 2, "score": 0.8, "details": '{"finger_count":5}'}],
            "2026-01-02",
        )
        rows = connection.execute("SELECT id, details, review_status FROM events").fetchall()
        old = next(row for row in rows if row["id"] == "old")
        new = next(row for row in rows if row["id"] != "old")
        self.assertEqual(old["review_status"], "superseded")
        self.assertEqual(new["details"], '{"finger_count":5}')

    def test_source_collection_prioritizes_late_evidence_and_interleaves_materials(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(
            """
            CREATE TABLE segments (
                id TEXT PRIMARY KEY, analysis_id TEXT, kind TEXT,
                start_sec REAL, end_sec REAL, text TEXT, review_status TEXT DEFAULT 'unreviewed'
            );
            CREATE TABLE events (
                id TEXT PRIMARY KEY, analysis_id TEXT, evidence_kind TEXT,
                start_sec REAL, end_sec REAL, label TEXT,
                review_status TEXT DEFAULT 'unreviewed', details TEXT
            );
            INSERT INTO segments (id, analysis_id, kind, start_sec, end_sec, text)
            VALUES ('early', 'a', 'transcript', 0, 2, 'обычный фрагмент');
            INSERT INTO segments (id, analysis_id, kind, start_sec, end_sec, text)
            VALUES ('late', 'a', 'transcript', 1080, 1082, 'редкий факт в конце записи');
            INSERT INTO segments (id, analysis_id, kind, start_sec, end_sec, text)
            VALUES ('other', 'b', 'transcript', 20, 22, 'материал второго видео');
            """
        )

        class Deps:
            db_factory = lambda self: connection

        matches = [
            {"id": "a", "asset_id": "asset-a", "title": "Видео A", "review_status": "unreviewed", "summary": "", "revision": 1},
            {"id": "b", "asset_id": "asset-b", "title": "Видео B", "review_status": "unreviewed", "summary": "", "revision": 1},
        ]
        sources = collect_question_sources(
            matches, [], Deps(), max_sources=3, question="где редкий факт?"
        )
        self.assertEqual(sources[0]["evidence_id"], "late")
        self.assertEqual(sources[1]["evidence_id"], "other")

    def test_source_collection_keeps_timeline_anchors_for_broad_question(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(
            """
            CREATE TABLE segments (
                id TEXT PRIMARY KEY, analysis_id TEXT, kind TEXT,
                start_sec REAL, end_sec REAL, text TEXT, review_status TEXT DEFAULT 'unreviewed'
            );
            CREATE TABLE events (
                id TEXT PRIMARY KEY, analysis_id TEXT, evidence_kind TEXT,
                start_sec REAL, end_sec REAL, label TEXT, review_status TEXT DEFAULT 'unreviewed', details TEXT
            );
            """
        )
        for index in range(120):
            connection.execute(
                "INSERT INTO segments (id, analysis_id, kind, start_sec, end_sec, text) VALUES (?, 'a', 'transcript', ?, ?, ?)",
                (f"seg-{index}", index * 10, index * 10 + 2, f"фрагмент {index}"),
            )

        class Deps:
            db_factory = lambda self: connection

        sources = collect_question_sources(
            [{"id": "a", "asset_id": "asset-a", "title": "Видео A", "review_status": "unreviewed", "summary": "", "revision": 1}],
            [],
            Deps(),
            max_sources=3,
            question="опиши видео",
        )
        self.assertEqual([source["evidence_id"] for source in sources], ["seg-0", "seg-60", "seg-119"])

    def test_corrected_analysis_summary_is_first_class_question_source(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(
            """
            CREATE TABLE segments (
                id TEXT PRIMARY KEY, analysis_id TEXT, kind TEXT,
                start_sec REAL, end_sec REAL, text TEXT, review_status TEXT DEFAULT 'unreviewed'
            );
            CREATE TABLE events (
                id TEXT PRIMARY KEY, analysis_id TEXT, evidence_kind TEXT,
                start_sec REAL, end_sec REAL, label TEXT, review_status TEXT DEFAULT 'unreviewed', details TEXT
            );
            """
        )

        class Deps:
            db_factory = lambda self: connection

        sources = collect_question_sources(
            [{"id": "analysis", "asset_id": "asset-a", "title": "Видео A", "review_status": "corrected", "summary": "Проверенная последовательность: один, два, три.", "revision": 4}],
            [],
            Deps(),
            max_sources=1,
            question="какая последовательность?",
        )
        self.assertEqual(sources[0]["kind"], "analysis_correction")
        self.assertEqual(sources[0]["evidence_id"], "analysis")

    def test_citation_validation_rejects_marker_without_supporting_content(self) -> None:
        status, warnings = _validate_answer_citations(
            "Стример выиграл миллион [S1].",
            [{"id": "S1", "title": "Видео", "excerpt": "Стример пьёт воду."}],
        )
        self.assertEqual(status, "unverified")
        self.assertTrue(warnings)

    def test_citation_validation_rejects_contradictory_count(self) -> None:
        status, warnings = _validate_answer_citations(
            "Показаны пять пальцев [S1].",
            [{"id": "S1", "kind": "visual", "title": "Видео", "excerpt": "Показаны два пальца."}],
        )
        self.assertEqual(status, "unverified")
        self.assertTrue(warnings)

    def test_citation_validation_requires_provenance_for_speech_quote(self) -> None:
        status, warnings = _validate_answer_citations(
            "В ролике звучит фраза [S1].",
            [{"id": "S1", "kind": "quote", "title": "Видео", "excerpt": "В ролике звучит фраза", "start_sec": 1, "end_sec": 2}],
        )
        self.assertEqual(status, "unverified")
        self.assertTrue(warnings)

    def test_uuid_identifiers_are_strict(self) -> None:
        adapter = TypeAdapter(UUIDString)
        self.assertEqual(
            adapter.validate_python("a3c9abd1-826a-427c-b5c8-4d02e737ceb8"),
            "a3c9abd1-826a-427c-b5c8-4d02e737ceb8",
        )
        with self.assertRaises(ValidationError):
            adapter.validate_python("not-a-uuid")

    def test_visual_contract_rejects_out_of_range_evidence(self) -> None:
        result = parse_qwen_visual_result(
            json.dumps({
                "summary": "ok",
                "events": [{"start_sec": -1, "end_sec": 9, "label": "bad"}],
            }),
            duration_sec=5,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["events"], [])
        self.assertTrue(result["warnings"])

    def test_frame_budget_splits_visual_segments(self) -> None:
        self.assertEqual(
            effective_segment_seconds({
                "segment_seconds": 30,
                "frame_interval_seconds": 0.5,
                "max_frames_per_segment": 24,
            }),
            12,
        )

    def test_embedding_contract_requires_qwen_dimension(self) -> None:
        settings = {"embedding_dimension": 1024}
        valid = [0.0] * 1024
        self.assertTrue(_valid_vector(valid, settings))
        self.assertFalse(_valid_vector([0.0] * 1023, settings))
        self.assertFalse(_valid_vector([float("nan")] * 1024, settings))
        self.assertEqual(_normalize_vectors([valid], 1024), [valid])
        self.assertIsNone(_normalize_vectors([[0.0] * 1023], 1024))
        self.assertEqual(model_config().get("embedding_dimension"), 1024)
        self.assertTrue(model_config().get("embedding_model_revision"))
        self.assertTrue(model_config().get("whisper_model_revision"))

    def test_embedding_adapter_returns_validated_vectors(self) -> None:
        vector = [0.0] * 1024
        settings = {
            "enable_embeddings": True,
            "embedding_python_bin": sys.executable,
            "embedding_dimension": 1024,
        }
        fake_result = CompletedProcess(
            args=[sys.executable],
            returncode=0,
            stdout=json.dumps([vector]),
            stderr="",
        )
        with patch.object(embedding, "run_process", return_value=fake_result):
            self.assertEqual(embedding.run_qwen_embeddings(["тест"], settings), [vector])

    def test_count_intent_is_separate_from_event_count(self) -> None:
        self.assertTrue(_is_asset_count_question("Сколько видео загружено?"))
        self.assertTrue(_is_asset_count_question("Какое количество материалов в базе?"))
        self.assertFalse(_is_asset_count_question("Сколько раз человек показал жест?"))
        self.assertFalse(_is_asset_count_question("Сколько событий музыки было в видео?"))
        self.assertFalse(_is_asset_count_question("Сколько минут длится видео?"))

    def test_audio_events_keep_threshold_provenance(self) -> None:
        events = normalize_audio_events(
            [{"label": "Music", "score": 0.8, "start_sec": 1, "end_sec": 2}],
            {"audio_event_categories": ["music"], "audio_event_min_score": 0.25},
            10,
        )
        self.assertEqual(events[0]["threshold"], 0.25)

    def test_openapi_declares_revision_and_disk_errors(self) -> None:
        schema = app.openapi()
        self.assertIn("expected_revision", schema["components"]["schemas"]["FeedbackCreate"]["required"])
        self.assertIn("507", schema["paths"]["/api/v1/assets"]["post"]["responses"])
        revision_error = schema["paths"]["/api/v1/profiles/{profile_id}"]["patch"]["responses"]["409"]
        self.assertEqual(revision_error["content"]["application/json"]["example"]["error"]["code"], "REVISION_CONFLICT")
        empty_scope = schema["paths"]["/api/v1/questions"]["post"]["responses"]["422"]
        self.assertEqual(empty_scope["content"]["application/json"]["examples"]["Ошибка проверки"]["value"]["error"]["code"], "EMPTY_SCOPE")
        ticket = schema["paths"]["/api/v1/media/tickets"]["post"]
        self.assertEqual(
            ticket["responses"]["201"]["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/MediaTicket",
        )
        self.assertEqual(schema["paths"]["/api/v1/media/tickets/{ticket}/content"]["get"].get("security"), [])
        self.assertIn("embedding_model_revision", schema["components"]["schemas"]["ProcessingConfig"]["properties"])
        self.assertIn("enable_summary_synthesis", schema["components"]["schemas"]["ProcessingConfig"]["properties"])
        self.assertIn("threshold", schema["components"]["schemas"]["AudioEvent"]["properties"])
        ready_parameters = schema["paths"]["/api/v1/ready"]["get"]["parameters"]
        self.assertIn("probe", {parameter["name"] for parameter in ready_parameters})

    def test_openapi_uses_named_response_models_and_discriminated_sources(self) -> None:
        schema = app.openapi()
        sources = schema["components"]["schemas"]["EvidenceSource"]
        self.assertEqual(sources["discriminator"]["propertyName"], "kind")
        self.assertGreaterEqual(len(sources["oneOf"]), 5)
        self.assertEqual(
            sources["discriminator"]["mapping"]["analysis_correction"],
            "#/components/schemas/AnalysisCorrectionSource",
        )
        self.assertIn("superseded", schema["components"]["schemas"]["Segment"]["properties"]["review_status"]["enum"])
        self.assertIn("superseded", schema["components"]["schemas"]["Event"]["properties"]["review_status"]["enum"])
        binary_suffixes = ("/content", "/download", "/export")
        for path, operations in schema["paths"].items():
            if not path.startswith("/api/v1/") or path.endswith(binary_suffixes):
                continue
            for method, operation in operations.items():
                if method not in {"get", "post", "patch", "put", "delete"}:
                    continue
                for status in ("200", "201", "202"):
                    response = operation.get("responses", {}).get(status)
                    if not response:
                        continue
                    content = response.get("content", {}).get("application/json")
                    if content:
                        self.assertIn("$ref", content.get("schema", {}), f"{method.upper()} {path} {status}")

    def test_openapi_documents_uuid_path_parameters(self) -> None:
        schema = app.openapi()
        for path, operations in schema["paths"].items():
            for operation in operations.values():
                if not isinstance(operation, dict):
                    continue
                for parameter in operation.get("parameters", []):
                    if parameter.get("in") != "path" or parameter.get("name") == "filename" or not parameter.get("name", "").endswith("_id"):
                        continue
                    parameter_schema = parameter.get("schema", {})
                    self.assertEqual(parameter_schema.get("format"), "uuid", f"{path} {parameter.get('name')}")


if __name__ == "__main__":
    unittest.main()
