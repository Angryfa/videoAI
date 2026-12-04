from __future__ import annotations

import json
import sys
import unittest
from subprocess import CompletedProcess
from unittest.mock import patch

from pydantic import TypeAdapter, ValidationError

from app.main import app
from app.config import model_config
from app.models.qwen import parse_qwen_visual_result
import app.models.embedding as embedding
from app.models.embedding import _normalize_vectors
from app.schemas import UUIDString
from app.services.media import effective_segment_seconds, normalize_audio_events
from app.services.question_answer import _is_asset_count_question
from app.services.search import _valid_vector


class ContractTests(unittest.TestCase):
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
        self.assertIn("threshold", schema["components"]["schemas"]["AudioEvent"]["properties"])

    def test_openapi_uses_named_response_models_and_discriminated_sources(self) -> None:
        schema = app.openapi()
        sources = schema["components"]["schemas"]["EvidenceSource"]
        self.assertEqual(sources["discriminator"]["propertyName"], "kind")
        self.assertGreaterEqual(len(sources["oneOf"]), 4)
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
