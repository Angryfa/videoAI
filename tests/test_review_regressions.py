"""Integration regressions from the 2026-12-07 review; no real models required."""
from __future__ import annotations

import json
from contextlib import contextmanager
import re
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import app.main as main
from app.models.qwen import run_qwen_question
from app.schemas import QuestionCreate
from app.services.search import SearchDependencies, reindex_analysis
from app.services.synthesis import summarize_all_evidence, synthesis_context_budget


class QuestionPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        for name, value in (("DATA_DIR", folder), ("DB_PATH", folder / "app.db")):
            patcher = patch.object(main, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        original_db = main.db
        @contextmanager
        def closed_db():
            connection = original_db()
            try:
                with connection:
                    yield connection
            finally:
                connection.close()
        patcher = patch.object(main, "db", closed_db)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.settings = {**main.model_config(), "enable_embeddings": False, "enable_audio_events": False}
        patcher = patch.object(main, "model_config", return_value=self.settings)
        patcher.start()
        self.addCleanup(patcher.stop)
        main.init_db()
        with main.db() as connection:
            main.upgrade_schema(connection, save_result_revision=main.save_result_revision)
        self.asset, self.analysis, self.streamer = self.seed_recording()

    def seed_recording(self):
        asset, analysis, streamer = (str(uuid.uuid4()) for _ in range(3))
        ts = main.now()
        with main.db() as connection:
            connection.execute("INSERT INTO streamers (id,display_name,created_at,updated_at) VALUES (?,?,?,?)", (streamer, "Test", ts, ts))
            connection.execute("INSERT INTO assets (id,streamer_id,title,filename,media_type,size_bytes,sha256,path,status,created_at,duration_sec,has_audio) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (asset, streamer, "20 minutes", "test.mp4", "video/mp4", 1, "test", "unused", "ready", ts, 1200, 1))
            connection.execute("INSERT INTO analyses (id,asset_id,status,created_at,updated_at,transcript,summary) VALUES (?,?,?,?,?,?,?)", (analysis, asset, "completed", ts, ts, "", ""))
            for i in range(120):
                text = "редкаякомета VIDEO_LATE_FACT" if i == 110 else f"background {i}"
                connection.execute("INSERT INTO segments (id,analysis_id,kind,start_sec,end_sec,text,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?)", (str(uuid.uuid4()), analysis, "transcript", i*10, i*10+5, text, ts, ts))
        return asset, analysis, streamer

    def seed_knowledge(self, streamer=None, text="редкаякомета USER_KNOWLEDGE"):
        item = str(uuid.uuid4())
        with main.db() as connection:
            connection.execute("INSERT INTO knowledge_items (id,streamer_id,text,source,created_at,updated_at) VALUES (?,?,?,?,?,?)", (item, streamer, text, "test", main.now(), main.now()))
        return item

    def answer(self, **kwargs):
        calls = []
        def generate(question, context, **options):
            calls.append(context)
            return "редкаякомета [S1]"
        with patch.object(main, "run_qwen_question", generate), patch.object(main, "run_qwen_embedding", return_value=None):
            result = main.complete_question(QuestionCreate(question="редкаякомета", **kwargs))
        self.assertTrue(calls)
        return calls[-1], result

    def test_unindexed_late_fact_reaches_real_application_adapter(self):
        context, _ = self.answer(scope={"asset_ids": [self.asset]})
        self.assertIn("VIDEO_LATE_FACT", context)

    def test_found_knowledge_and_video_both_reach_model(self):
        self.seed_knowledge()
        context, result = self.answer()
        self.assertIn("USER_KNOWLEDGE", context)
        self.assertIn("VIDEO_LATE_FACT", context)
        self.assertTrue(any(s["kind"] == "knowledge" for s in result["sources"]))

    def test_scoped_question_does_not_import_another_streamer_knowledge(self):
        _, _, other_streamer = self.seed_recording()
        self.seed_knowledge(self.streamer, "редкаякомета OWN_NOTE")
        self.seed_knowledge(other_streamer, "редкаякомета OTHER_NOTE")
        context, _ = self.answer(scope={"asset_ids": [self.asset]})
        self.assertIn("OWN_NOTE", context)
        self.assertNotIn("OTHER_NOTE", context)

    def test_multiple_materials_and_knowledge_share_source_budget(self):
        other_asset, _, _ = self.seed_recording()
        self.seed_knowledge()
        _, result = self.answer(scope={"asset_ids": [self.asset, other_asset]})
        self.assertEqual({s['asset_id'] for s in result['sources'] if s.get('asset_id')}, {self.asset, other_asset})
        self.assertTrue(any(s['kind'] == 'knowledge' for s in result['sources']))
        self.assertEqual(len(result['sources']), 50)
        self.assertEqual(len({s['id'] for s in result['sources']}), 50)

    def test_indexed_late_hit_still_reaches_model(self):
        vector = [1.0] + [0.0] * 1023
        settings = {**self.settings, "enable_embeddings": True}
        deps = SearchDependencies(main.db, main.now, lambda: settings, lambda *a, **k: vector, lambda texts, *a, **k: [vector for _ in texts])
        self.assertTrue(reindex_analysis(self.analysis, deps))
        context, _ = self.answer(scope={"asset_ids": [self.asset]})
        self.assertIn("VIDEO_LATE_FACT", context)

    def test_knowledge_only_empty_and_small_budget(self):
        self.seed_knowledge()
        knowledge = main.search_knowledge("редкаякомета")
        sources = main.collect_question_sources([], knowledge, max_sources=1, question="редкаякомета")
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]['kind'], 'knowledge')
        self.assertEqual(main.collect_question_sources([], [], question="ничего"), [])

    def run_worker(self, generation):
        job = str(uuid.uuid4())
        with main.db() as connection:
            connection.execute("INSERT INTO jobs(id,type,analysis_id,status,stage,progress,attempt,created_at,updated_at) VALUES(?,'analysis',?,'queued','queued','{}',1,?,?)", (job, self.analysis, main.now(), main.now()))
        def whisper(*args, segments_out, **kwargs):
            segments_out.extend(SynthesisTests.speech())
            return '\n'.join(item['text'] for item in segments_out)
        visual = json.dumps({"summary": "В кадре стример", "observations": [], "events": [], "screen_text": [], "quotes": [], "interpretations": [], "warnings": []})
        with patch.object(main, "extract_analysis_frames", return_value=1), patch.object(main, "run_whisper_transcription", whisper), patch.object(main, "run_qwen_visual", return_value=visual), patch.object(main, "run_qwen_question", generation), patch.object(main, "reindex_analysis", return_value=True):
            main.process_asset(job, self.analysis, self.asset)
        with main.db() as connection:
            row = connection.execute('SELECT status,structured_result,warnings FROM analyses WHERE id=?', (self.analysis,)).fetchone()
        self.assertEqual(row['status'], 'completed', dict(row))
        return json.loads(row['structured_result']), json.loads(row['warnings'])

    def test_worker_persists_all_input_coverage_and_partial_summaries(self):
        contexts = []
        def generate(question, context, **kwargs):
            contexts.append(context)
            return "Сводка с временными отметками."
        result, _ = self.run_worker(generate)
        synthesis = result['synthesis']
        self.assertEqual(synthesis['status'], 'completed')
        self.assertEqual(synthesis['coverage'], 'all_inputs')
        self.assertEqual(synthesis['processed_input_parts'], synthesis['input_parts'])
        self.assertGreater(len(synthesis['chunks']), 1)
        inputs = {i['id'] for c in synthesis['chunks'] for i in c['inputs']}
        self.assertTrue({f'speech:{i}' for i in range(120)} <= inputs)
        self.assertEqual(result['stage_results']['synthesis']['status'], 'success')

    def test_worker_marks_failed_summary_partial(self):
        result, warnings = self.run_worker(lambda *a, **k: None)
        self.assertEqual(result['synthesis']['status'], 'partial')
        self.assertEqual(result['stage_results']['synthesis']['status'], 'partial')
        self.assertTrue(warnings)


class SynthesisTests(unittest.TestCase):
    settings = {'context_max_tokens': 4096, 'question_max_tokens': 256}

    @staticmethod
    def speech():
        return [{'start_sec': i*10, 'end_sec': i*10+5, 'text': f'UNIQUE_{i:03d} ' + 'Существенный факт этого момента. ' * 5} for i in range(120)]

    def run_synthesis(self, generate, **overrides):
        args = dict(visual={'summary': 'Визуальная сводка'}, transcript='', speech=self.speech(), audio=[], settings=self.settings, generate=generate, cancel_check=lambda: None, cancelled_error=main.JobCancelled)
        args.update(overrides)
        return summarize_all_evidence(**args)

    def test_every_segment_is_submitted_with_bounded_context_and_audit(self):
        contexts = []
        def generate(q, context):
            contexts.append(context)
            return 'Краткая сводка части.'
        summary, audit = self.run_synthesis(generate)
        self.assertTrue(summary)
        self.assertEqual(audit['status'], 'completed')
        seen = re.findall(r'UNIQUE_\d{3}', '\n'.join(contexts))
        self.assertCountEqual(seen, [f'UNIQUE_{i:03d}' for i in range(120)])
        self.assertTrue(all(len(c.encode('utf-8')) <= synthesis_context_budget(self.settings) for c in contexts))
        self.assertEqual(audit['input_parts'], audit['processed_input_parts'])
        self.assertTrue(audit['reductions'])

    def test_single_oversized_unicode_segment_is_not_truncated(self):
        contexts = []
        text = 'Ёж🎄漢字' * 2000
        def generate(q, context):
            contexts.append(context)
            return 'Кратко.'
        _, audit = self.run_synthesis(generate, visual={}, speech=[{'text': text}])
        leaf_contexts = contexts[:len(audit['chunks'])]
        reconstructed = ''.join(c.split('] ', 1)[1] for c in leaf_contexts)
        self.assertEqual(reconstructed, text)
        self.assertEqual(audit['status'], 'completed')

    def test_visual_and_audio_events_are_all_submitted_with_times(self):
        contexts = []
        def generate(q, context):
            contexts.append(context)
            return 'Часть.'
        _, audit = self.run_synthesis(generate, speech=[], visual={'events': [{'text': f'V{i}', 'start_sec': i, 'end_sec': i+1} for i in range(90)]}, audio=[{'label': f'A{i}', 'start_sec': i, 'end_sec': i+1} for i in range(90)])
        ids = {i['id'] for c in audit['chunks'] for i in c['inputs']}
        self.assertTrue({f'events:{i}' for i in range(90)} <= ids)
        self.assertTrue({f'audio:{i}' for i in range(90)} <= ids)
        self.assertIn('89–90 сек', '\n'.join(contexts))

    def test_failed_chunk_is_visible_and_cannot_claim_full_coverage(self):
        count = 0
        def generate(q, context):
            nonlocal count
            count += 1
            return None if count == 2 else 'Кратко.'
        summary, audit = self.run_synthesis(generate)
        self.assertEqual(audit['status'], 'partial')
        self.assertLess(audit['processed_input_parts'], audit['input_parts'])
        self.assertTrue(audit['warnings'])
        self.assertTrue(summary.startswith('Частичная сводка'))

    def test_failed_merge_retains_leaf_summaries(self):
        def generate(question, context):
            return None if question.startswith('Объедини') else 'Кратко.'
        summary, audit = self.run_synthesis(generate)
        self.assertIsNone(summary)
        self.assertEqual(audit['status'], 'partial')
        self.assertTrue(all(c['summary'] for c in audit['chunks']))
        self.assertTrue(audit['warnings'])

    def test_cancel_during_inference_propagates(self):
        def generate(q, context):
            raise main.JobCancelled()
        with self.assertRaises(main.JobCancelled):
            self.run_synthesis(generate)

    def test_noncompressing_model_cannot_loop_or_claim_success(self):
        summary, audit = self.run_synthesis(lambda q, context: context)
        self.assertIsNone(summary)
        self.assertEqual(audit['status'], 'partial')
        self.assertTrue(audit['warnings'])

    def test_low_context_reports_partial_without_model_call(self):
        def generate(q, context):
            self.fail('Model must not run with an impossible input budget')
        summary, audit = self.run_synthesis(generate, settings={'context_max_tokens': 1024})
        self.assertIsNone(summary)
        self.assertEqual(audit['status'], 'partial')
        self.assertTrue(audit['warnings'])

    def test_runtime_rejects_oversized_synthesis_instead_of_slicing(self):
        with tempfile.NamedTemporaryFile() as binary:
            settings = {**self.settings, 'visual_runtime_bin': binary.name}
            with self.assertRaises(ValueError):
                run_qwen_question('Сводка', 'я' * 10000, settings=settings, mode='synthesis')


if __name__ == '__main__':
    unittest.main()
