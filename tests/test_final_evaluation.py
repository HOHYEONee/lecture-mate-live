from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock, get_ident
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from audio_processing import AudioProcessor
from audio_processing.chunks import AudioBlock, SpeechSpan
from context_qa import ContextQAService
from context_qa.fakes import FakeEmbedder
from context_qa.llm import FakeLLM, ImagePart, LLMError, OpenAIClient, TextPart
from context_qa.store import QAPair
from core.session import SessionManager
from desktop_app.disabled import DisabledAudioProcessor
from final_evaluation import CAPTURE_SIZE
from final_evaluation.conditions import prepare
from final_evaluation.dataset import Dataset, QIDS, TYPES, Question
from final_evaluation.runner import EvaluationRun, rotation
from final_evaluation.snapshot import SnapshotJournal
from final_evaluation.storage import CONDITIONS, RunStore, read_run
from frame_processing import FrameProcessor
from frame_processing.pipeline import Observation
from interface_spec.contracts import CaptureRegion, FrameDecision, FrameRecord, FrameSource, FrameType, TranscriptSegment
from rag import HybridRAGIndex
from session_analyzer.analysis import analyze
from session_analyzer.reader import read_session
from session_analyzer.report import write_report


PROMPT_SETTINGS = {"prompt_style": {"time_style": "absolute", "plain_math": False}, "max_frames": 8,
                   "transcript_window_ms": 600_000, "launch_interval_s": .025}


def dataset():
    questions = tuple(Question(
        qid, TYPES[index % 6], "00:01", "SECRET_TRIGGER", f"gradient 질문 {qid}", index == 1,
        "SECRET_EXPECTED", (("SECRET_RUBRIC",) * 3,) * 4,
    ) for index, qid in enumerate(QIDS))
    return replace(Dataset.draft(), lecture_id="SECRET_LECTURE_ID", title="SECRET_TITLE", questions=questions).finalize()


class DatasetTests(unittest.TestCase):
    def test_draft_validation_and_round_trip(self):
        self.assertEqual(set(Dataset.draft().errors()), {"강의", *QIDS})
        ready = dataset()
        self.assertFalse(ready.errors())
        self.assertEqual(ready.finalize(), ready)
        payload = json.loads(json.dumps(ready.payload()))
        self.assertEqual(Dataset.from_payload(payload), ready)
        payload["questions"][0]["question"] = "modified"
        with self.assertRaises(ValueError):
            Dataset.from_payload(payload)
        clone = ready.clone()
        self.assertIsNone(clone.version)
        self.assertEqual(clone.parent_version, ready.version)
        self.assertNotEqual(clone.finalize().version, ready.version)
        self.assertIn("첫 문항의 연속 질문 지정", replace(ready.questions[0], follow_up=True).errors())
        question = replace(ready.questions[2], scoring_criteria=(("x", "x", "x"),) + (("", "", ""),) * 3)
        self.assertEqual(len(question.errors()), 3)

    def test_hovie_variants_mapping_and_restore(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            store = RunStore(directory)
            store.create(dataset(), {})
            store.save_hovie("Q06", "base_5s", "기본", 1, 2, 5, "", False)
            store.save_hovie("Q06", "additional_30s", "추가", 3, 4, 30, "", False)
            old = read_run(directory)["hovie"]
            store.save_hovie("Q06", "base_5s", "", None, None, 5, "연결 실패", True)
            found = read_run(directory)["hovie"]
            self.assertEqual({x["variant"] for x in found}, {"base_5s", "additional_30s"})
            self.assertEqual([x["answer_id"] for x in found], [x["answer_id"] for x in old])
            self.assertTrue(found[1]["record"]["failed"])
            self.assertIsNone(found[1]["record"]["usage"])
            with self.assertRaises(ValueError):
                store.save_hovie("Q01", "additional_30s", "x", 0, 1, 30, "", False)
            with self.assertRaises(ValueError):
                store.save_hovie("Q06", "base_5s", "x", 3, 1, 5, "", False)

    def test_rotation_is_balanced(self):
        self.assertEqual(rotation(0), CONDITIONS)
        self.assertEqual(rotation(1), ("recent_window", "a", "b", "c", "full"))
        for position in range(5):
            self.assertEqual(Counter(rotation(index)[position] for index in range(15)), dict.fromkeys(CONDITIONS, 3))


class SnapshotTests(unittest.TestCase):
    def test_cutoff_applies_even_if_freezing_and_running_are_late(self):
        now = 0
        def clock():
            return now * 1_000_000_000

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            journal = SnapshotJournal(clock=clock)
            ready = TranscriptSegment(folder.name, "ready", 500, 1000, "gradient eligible")
            late = TranscriptSegment(folder.name, "late", 1000, 1500, "gradient SECRET_LATE")
            future_audio = TranscriptSegment(folder.name, "future", 1400, 1600, "SECRET_FUTURE", 3000)
            live_rag = HybridRAGIndex(embedder=FakeEmbedder(), chunking_mode="duration", max_chunk_ms=1)
            live_rag.start(folder.name, ())
            now = 5
            ready_chunks = live_rag.index_transcript(ready)
            journal.publish((ready, future_audio, *ready_chunks))
            now = 7
            late_chunks = live_rag.index_transcript(late)
            journal.publish((late, *late_chunks))
            now = 8
            snap = journal.freeze(folder, 2_000_000_000, 0, 5_000_000_000)
            self.assertEqual(snap.transcripts, (ready,))
            self.assertEqual(snap.chunks, ready_chunks)
            frozen_rag = live_rag.frozen_search_index(snap.session_id, snap.chunks)
            self.assertIn("late", {item["id"] for item in journal.audit() if item["available_ns"] > snap.cutoff_ns})
            for name in CONDITIONS:
                prepared = prepare(name, snap, "Q01", "아까 gradient 설명은?", folder, PROMPT_SETTINGS,
                                   rag_search=frozen_rag)
                payload = json.dumps(prepared.record(folder), ensure_ascii=False)
                self.assertNotIn("SECRET_LATE", payload, name)
                self.assertNotIn("SECRET_FUTURE", payload, name)
                self.assertEqual(
                    {hit["chunk_id"] for search in prepared.searches for hit in search["hits"]},
                    {ready_chunks[0].chunk_id} if name in {"full", "b"} else set(),
                )
            next_snap = journal.freeze(folder, 3_000_000_000, 8_000_000_000, 8_000_000_000)
            self.assertIn(late, next_snap.transcripts)
            self.assertEqual(next_snap.chunks, ready_chunks + late_chunks)
            live_rag.stop()

    def test_frames_rag_and_history_are_scoped(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            journal = SnapshotJournal(clock=lambda: 200)
            for index in range(36):
                ms = 800_000 + index * 1000
                observation = Observation(np.zeros((16, 24, 3), np.uint8), ms, index, ms * 1_000_000, 50)
                self.assertTrue(journal.observe(folder, observation))
            self.assertEqual(len(list((folder / "raw_window").glob("*.jpg"))), 30)
            jpeg = folder / "frames" / "submit.jpg"
            jpeg.write_bytes(b"submit")
            submit = FrameRecord(folder.name, "submit", 50, 835_500, "frames/submit.jpg", FrameType.UNKNOWN,
                                 FrameSource.QUESTION_SUBMIT, None, FrameDecision.QUESTION_SNAPSHOT)
            past = TranscriptSegment(folder.name, "old1", 5000, 6000, "gradient descends")
            recent = TranscriptSegment(folder.name, "new", 800_000, 810_000, "RECENT_TRANSCRIPT")
            live_rag = HybridRAGIndex(embedder=FakeEmbedder(), chunking_mode="duration", max_chunk_ms=1)
            live_rag.start(folder.name, ())
            journal.publish((submit, past, recent, *live_rag.index_transcript(past)))
            snap = journal.freeze(folder, 835_500_000_000, 100, 200)
            rag_search = live_rag.frozen_search_index(snap.session_id, snap.chunks)
            live_rag.stop()
            self.assertEqual(snap.storage_metrics()["recent_window"]["stored_count"], 30)
            self.assertEqual(snap.storage_metrics()["recent_window"]["cumulative_write_count"], 36)
            history = (QAPair("opaque-past-answer", "prior question", "SECRET_HISTORY", 5, 835_500),)
            requests = {condition: prepare(condition, snap, "Q02", "아까 gradient 설명은?",
                                           folder, PROMPT_SETTINGS, history, rag_search)
                        for condition in CONDITIONS}
            a, b, c = [requests[key] for key in ("a", "b", "c")]
            self.assertEqual(a.prompt.request.parts, (TextPart("아까 gradient 설명은?"),))
            self.assertEqual(b.prompt.segment_ids, ("old1", "new"))
            self.assertEqual(b.prompt.frame_ids, ())
            self.assertEqual(c.prompt.segment_ids, ())
            self.assertEqual(c.prompt.frame_ids, requests["recent_window"].prompt.frame_ids)
            self.assertEqual(c.prompt.frame_ids[-1], "submit")
            self.assertEqual(len(c.prompt.frame_ids), 10)
            self.assertEqual(len(set(c.prompt.frame_ids)), 10)
            for prepared in (a, b, c):
                self.assertEqual(prepared.prompt.qa_ids, ())
                self.assertNotIn("SECRET_HISTORY", str(prepared.prompt.request))
            self.assertTrue(b.searches)
            self.assertFalse(c.searches)
            self.assertFalse(any(isinstance(p, ImagePart) for p in b.prompt.request.parts))
            for name in ("full", "recent_window"):
                self.assertEqual(requests[name].prompt.qa_ids, ("opaque-past-answer",))


class RetryLLM(FakeLLM):
    def __init__(self):
        super().__init__(text="실제 답변 <tag>1</tag>", chunk_size=3)
        self.lock = Lock()
        self.failures = 0
        self.full_active = Event()
        self.other_during_full = Event()
        self.first_full_attempt = True
        self.calls = []

    def stream(self, request):
        only = len(request.parts) == 1
        full = "대화 태그 규칙" in request.instructions
        with self.lock:
            self.calls.append(request)
            if only and self.failures < 3:
                self.failures += 1
                raise LLMError("rate_limited", "429", True, 0)
        if full and self.first_full_attempt:
            self.first_full_attempt = False
            self.full_active.set()
            self.other_during_full.wait(2)
        elif self.full_active.is_set():
            self.other_during_full.set()
        return super().stream(request)


class RunTests(unittest.TestCase):
    def test_audio_tail_is_clipped_and_transcribed_after_capture_stops(self):
        pending = Queue()
        pending.put(AudioBlock(np.ones(8000, dtype=np.float32), 100))
        read = Event()
        paused = Event()
        inferred = Event()

        def read_block():
            if pending.empty():
                paused.wait(.01)
                return None
            read.set()
            return pending.get()

        def transcribe(samples):
            inferred.wait(2)
            self.assertEqual(len(samples), 3200)
            return (SpeechSpan(0.0, 0.18, "audio before submission"),)

        source = Mock(read=read_block, has_pending=lambda: not pending.empty(), stop=paused.set)
        audio = AudioProcessor(source=source, transcriber=Mock(transcribe=transcribe))
        output = Queue()
        errors = []
        audio.start("audio", Mock(evaluation_audio_cutoff_ms=300), output, errors.append)
        try:
            self.assertTrue(read.wait(2))
            audio.request_collection_stop()
            audio.pause()
            self.assertTrue(paused.is_set())
            inferred.set()
            event = output.get(timeout=2)
            self.assertEqual(event.source_audio_end_ms, 300)
            self.assertEqual(event.text, "audio before submission")
        finally:
            inferred.set()
            audio.stop()
        self.assertFalse(errors)

    def test_real_collection_adapters_mock_hardware_and_full_question_lifecycle(self):
        with TemporaryDirectory() as tmp, patch("final_evaluation.runner.PREPROCESS_S", .12):
            resources = SessionManager(tmp).start_session()
            journal = SnapshotJournal()
            errors, events = [], []
            rag = HybridRAGIndex(embedder=FakeEmbedder(), chunking_mode="duration", max_chunk_ms=1)
            prepare_corpus = rag.frozen_search_index

            def record_corpus_ready(session_id, chunks):
                frozen = prepare_corpus(session_id, chunks)
                events.append(("corpus_ready", "", ""))
                return frozen

            rag.frozen_search_index = Mock(side_effect=record_corpus_ready)
            context = ContextQAService(on_context_available=journal.publish, rag=rag)
            width, height = CAPTURE_SIZE
            frame = FrameProcessor(
                backend=Mock(grab=lambda _: np.zeros((height, width, 3), np.uint8)),
                classifier_factory=lambda: Mock(classify=lambda _: FrameType.VISUAL, runtime_settings={}),
                interval_s=.06, on_observation=lambda observation: journal.observe(resources.session_dir, observation),
            )
            frame._backend.dynamic_dimensions = False
            audio = DisabledAudioProcessor()
            llm = RetryLLM()
            context.start(resources.session_id, str(resources.session_dir), resources.output_queue, lambda _: None, errors.append)
            frame.set_region(CaptureRegion(0, 0, *CAPTURE_SIZE))
            frame.start(resources.session_id, str(resources.session_dir), resources.clock, resources.output_queue, errors.append)
            audio.start(resources.session_id, resources.clock, resources.output_queue, errors.append)
            self.addCleanup(context.drain_and_stop)
            self.addCleanup(frame.stop)
            self.addCleanup(audio.stop)
            run = EvaluationRun(dataset(), resources, journal, frame, audio, llm, PROMPT_SETTINGS, rag,
                                lambda *event: events.append(event))

            sleep(.08)
            resources.output_queue.put(TranscriptSegment(resources.session_id, "early", 1, 3, "EARLY_TRANSCRIPT"))
            run.submit("00:01", "SECRET_NOTES")
            with self.assertRaises(RuntimeError):
                run.submit()
            first_time = resources.clock.now_ns()
            run.worker.join(8)
            self.assertFalse(run.worker.is_alive())
            self.assertEqual(resources.clock.now_ns(), first_time)
            self.assertEqual(run.phase, "failed", events)
            first_rag_search = run.batch.rag_search
            self.assertIsNotNone(first_rag_search)
            self.assertLess(events.index(("corpus_ready", "", "")),
                            next(i for i, event in enumerate(events) if event[0] == "context"))
            self.assertTrue(llm.other_during_full.is_set())
            with self.assertRaises(RuntimeError):
                run.retry("full")
            before_retry = len(llm.calls)
            run.retry("a")
            run.worker.join(8)
            self.assertEqual(len(llm.calls), before_retry + 1)
            self.assertEqual(run.phase, "follow_up")
            resources.output_queue.put(TranscriptSegment(resources.session_id, "late", 2, 4, "SECRET_LATE"))
            resources.output_queue.join()
            context.wait_rag_idle()
            run.submit()
            run.worker.join(8)
            self.assertEqual(run.phase, "collecting", events)
            self.assertIs(run.batch.rag_search, first_rag_search)
            self.assertEqual(rag.frozen_search_index.call_count, 1)
            result = read_run(resources.session_dir)
            q1, q2 = result["questions"]
            self.assertEqual(q1["snapshot_id"], q2["snapshot_id"])
            self.assertEqual(q2["metadata"]["preprocess_ms"], 0)
            self.assertEqual(q2["metadata"]["session_time_ns"], first_time)
            self.assertEqual(len({row["answer_id"] for row in result["conditions"]}), 10)
            self.assertTrue(all(row["status"] == "saved" for row in result["conditions"]))
            for req in llm.calls:
                self.assertNotIn("SECRET_", str(req))
            for row in result["conditions"]:
                self.assertTrue(row["result"]["result_saved_at"])
                self.assertIsNone(row["result"]["api_cost_usd"])
                self.assertIsNotNone(row["result"]["first_response_ms"])
            a_requests = [req for req in llm.calls if req.parts == (TextPart("gradient 질문 Q01"),)]
            self.assertEqual(len(a_requests), 4)
            self.assertTrue(all(req == a_requests[0] for req in a_requests))
            self.assertTrue(any(item["id"] == "late" and item["available_ns"] > q1["snapshot"]["cutoff_ns"]
                                for item in result["availability"]))
            self.assertFalse(errors)
            for index in range(2, 15):
                run.submit()
                run.worker.join(8)
                self.assertFalse(run.worker.is_alive())
                self.assertEqual(run.phase, "collecting" if index < 14 else "complete", events[-10:])
            frame.stop()
            audio.stop()
            context.drain_and_stop()
            run.finish("completed")
            final = read_run(resources.session_dir)
            self.assertEqual(sum(row["status"] == "saved" for row in final["conditions"]), 75)
            self.assertEqual(final["status"], "completed")
            report = write_report(analyze(read_session(resources.session_dir)), resources.session_dir, Path(tmp) / "reports")
            self.assertIn("final_evaluation.html", (report / "index.html").read_text(encoding="utf-8"))
            self.assertTrue(any((report / "evaluation_evidence").iterdir()))
            exported = json.loads((report / "final_evaluation.json").read_text(encoding="utf-8"))
            self.assertIn("late", {item["id"] for item in exported["questions"][0]["available_after_cutoff"]})

    def test_successful_answer_survives_a_failed_save_without_api_reexecution(self):
        with TemporaryDirectory() as tmp, patch("final_evaluation.runner.PREPROCESS_S", .08):
            resources = SessionManager(tmp).start_session()
            folder = resources.session_dir
            journal = SnapshotJournal()
            audio, frame = Mock(), Mock()
            llm = FakeLLM(text="stored answer")

            def capture():
                ms = resources.clock.now_ms()
                (folder / "frames" / "submit.jpg").write_bytes(b"synthetic JPEG")
                record = FrameRecord(folder.name, "submit", 1, ms, "frames/submit.jpg", FrameType.UNKNOWN,
                                     FrameSource.QUESTION_SUBMIT, None, FrameDecision.QUESTION_SNAPSHOT)
                journal.publish((record,))
                return record

            frame.capture_evaluation_submit = capture
            run = EvaluationRun(dataset(), resources, journal, frame, audio, llm, PROMPT_SETTINGS, None, Mock())
            original = run.store.save_result
            failed = False

            def lose_final_commit(answer_id, result, *, status):
                nonlocal failed
                if result["condition_id"] == "a" and status == "saved" and not failed:
                    failed = True
                    raise OSError("simulated final commit failure")
                return original(answer_id, result, status=status)

            with patch.object(run.store, "save_result", side_effect=lose_final_commit):
                with self.assertLogs("final_evaluation.runner", level="ERROR"):
                    run.submit()
                    run.worker.join(6)
                self.assertEqual(run.phase, "failed")
                restored = read_run(folder)
                a = next(row for row in restored["conditions"] if row["condition_id"] == "a")
                self.assertEqual(a["status"], "persisted")
                self.assertEqual(a["result"]["answer"], llm.text)
                run.retry("a")
                run.worker.join(6)
            self.assertEqual(len(llm.requests), 5)
            self.assertEqual(run.store.saved_count("Q01"), 5)

    def test_rate_limit_header_from_mock_responses(self):
        error = type("RateLimitError", (Exception,), {"status_code": 429,
                     "response": Mock(headers={"retry-after": "1.5"})})()
        endpoint = Mock(side_effect=error)
        client = OpenAIClient(client=Mock(responses=Mock(create=endpoint)))
        with self.assertRaises(LLMError) as cm:
            client.stream(Mock(parts=(), instructions="test"))
        self.assertTrue(cm.exception.transient)
        self.assertEqual(cm.exception.retry_after_s, 1.5)
        self.assertEqual(endpoint.call_count, 1)


class WindowTests(unittest.TestCase):
    def wait_for(self, app, predicate, description):
        from PySide6.QtTest import QTest

        for _ in range(800):
            app.processEvents()
            if predicate():
                return
            QTest.qWait(10)
        self.fail(description)

    def test_offscreen_draft_editing_and_physical_geometry(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPoint, QRect, QTimer
        from PySide6.QtWidgets import QApplication
        from desktop_app.region_selector import RegionSelector
        from final_evaluation.capture_region import (
            HEIGHT, WIDTH, FixedRegionCapture, border_rects, fixed_region, handle_rect, monitor_at,
        )
        from final_evaluation.window import EvaluationWindow

        native = (-2560, 0, 0, 1440)
        logical = QRect(-1707, 0, 1707, 960)
        point = RegionSelector._logical_to_physical(QPoint(-854, 480), logical, native, 1.5)
        self.assertLessEqual(abs(point.x() + 1280), 1)
        region = fixed_region(point.x(), point.y(), monitor_at(point.x(), point.y(), (native, (0, 0, 1920, 1080))))
        captured = QRect(region.left, region.top, region.width, region.height)
        self.assertEqual((captured.width(), captured.height()), (1120, 630))
        self.assertEqual(WIDTH * 9, HEIGHT * 16)
        self.assertLess(region.left, 0)
        self.assertTrue(all(not captured.intersects(QRect(*rect)) for rect in border_rects(region)))
        self.assertFalse(captured.intersects(QRect(*handle_rect(region, native))))
        backend = FixedRegionCapture()
        outline = SimpleNamespace(native_windows=[])
        with self.assertRaisesRegex(ValueError, "1120×630"):
            backend.lock(CaptureRegion(0, 0, 1280, 720), outline)
        backend.lock(region, outline)
        with self.assertRaisesRegex(RuntimeError, "변경할 수 없습니다"):
            backend.grab(replace(region, left=region.left + 1))
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(EvaluationWindow, "_prepare_models"):
            root = Path(tmp)
            window = EvaluationWindow(Path.cwd(), root, 1)
            window.resize(500, 700)
            window.show()
            app.processEvents()
            self.assertLessEqual(window.width(), 500)
            editor = window.editor
            editor.lecture[0].setText("L-001")
            self.assertFalse(editor.follow_up.isEnabled())
            editor.kind.setCurrentText(TYPES[0])
            editor.texts[1].setPlainText("Q01 질문")
            editor.next.click()
            self.assertTrue(editor.follow_up.isEnabled())
            editor.follow_up.setChecked(True)
            self.assertTrue(editor.flush())
            draft_id = editor.dataset.draft_id
            window.close()
            restored = EvaluationWindow(Path.cwd(), root, 1)
            self.assertEqual(restored.editor.dataset.questions[0].question, "Q01 질문")
            self.assertTrue(restored.editor.dataset.questions[1].follow_up)
            self.assertFalse(restored.start.isEnabled())
            editor = restored.editor
            editor.lecture[1].setText("강의 제목")
            for index, qid in enumerate(QIDS):
                editor.pick.setCurrentIndex(index)
                editor.kind.setCurrentText(TYPES[index % 6])
                editor.reference.setText("00:02")
                for field, text in zip(editor.texts, ("발화 직후", f"{qid} 질문", "모범답안")):
                    field.setPlainText(text)
                levels = range(1, 4) if editor.kind.currentText() == TYPES[2] else (0,)
                for level in levels:
                    for score, field in enumerate(editor.rubrics[level][1]):
                        field.setPlainText(f"{score}점 기준")
            self.assertEqual(editor.progress.value(), 15)
            self.assertTrue(editor.review_button.isEnabled())
            QTimer.singleShot(10, lambda: app.activeModalWidget().accept())
            editor.review_button.click()
            self.assertEqual(editor.dataset.version, editor.dataset.digest())
            self.assertFalse(editor.kind.isEnabled())
            self.assertTrue((root / "datasets" / f"{draft_id}.json").is_file())
            restored.close()

    def test_preload_retry_capture_restart_and_session_clock(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        from final_evaluation.capture_region import HEIGHT, WIDTH
        from final_evaluation.window import EvaluationWindow

        app = QApplication.instance() or QApplication([])
        entered, release = Event(), Event()
        threads = []

        def prepare_embedding():
            threads.append(get_ident())
            if len(threads) == 1:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test did not release model loading")
                raise OSError("embedding cache unreadable")

        def wait_for(predicate, description):
            self.wait_for(app, predicate, description)

        embedder = FakeEmbedder()
        embedder.prepare = Mock(side_effect=prepare_embedding)
        classifier = SimpleNamespace(prepare=Mock(), warm_up=Mock(), runtime_settings={},
                                     classify=lambda _image: FrameType.VISUAL)
        reranker = SimpleNamespace(prepare=Mock(), model_name="mock-reranker", score=Mock(return_value=[]))
        settings = {"capture_resolution": [WIDTH, HEIGHT], "capture_fps": 1, "launch_interval_s": .01}
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"CLUE_FAKE_LLM": "1", "CLUE_FRAME_CLASSIFIER": "cpu",
                                   "CLUE_ENABLE_AUDIO": "0", "CLUE_USE_KO_RERANKER": "1"}),
            patch("desktop_app.controller.find_spec", return_value=object()),
            patch("rag.embeddings.SentenceTransformerEmbedder", return_value=embedder),
            patch("rag.reranker.KoReranker", return_value=reranker),
            patch("frame_processing.experiments.heuristic.LayoutHeuristicClassifier", return_value=classifier),
            patch("final_evaluation.window.evaluation_environment", return_value=settings),
            patch("final_evaluation.capture_region.MSSCapture.grab", return_value=np.zeros((HEIGHT, WIDTH, 3), np.uint8)),
            patch("final_evaluation.window.monitor_bounds", return_value=((0, 0, 2400, 1200),)),
            patch("final_evaluation.window.cursor_position", return_value=(1700, 540)) as cursor,
        ):
            window = EvaluationWindow(Path.cwd(), Path(tmp), .01)
            try:
                window.show()
                wait_for(lambda: entered.is_set() and "프레임 분류 준비 완료" in window.model_detail.text(),
                         "Evaluation Mode did not report the model preload")
                self.assertNotEqual(threads[0], get_ident())
                self.assertTrue(window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
                self.assertIn("모델 준비 중", window.collection_status.text())
                self.assertIn("프레임 분류 준비 완료", window.model_detail.text())
                self.assertEqual(window.collection_time.text()[-8:], "00:00:00")
                self.assertIsNone(window.controller.session)
                window.editor._replace(dataset())
                window.tabs.setCurrentIndex(1)
                window.place.click()
                self.assertTrue(window.region_overlap)
                self.assertTrue(window.overlap_warning.isVisible())
                original = window.region
                window.outline.handle.pressed.emit()
                cursor.return_value = (2070, 565)
                window.outline.handle.dragged.emit()
                self.assertEqual(window.region, CaptureRegion(original.left + 370, original.top + 25, WIDTH, HEIGHT))
                self.assertFalse(window.region_overlap)
                self.assertFalse(window.start.isEnabled())
                window.confirm_region.click()
                self.assertFalse(window.outline.handle.isVisible())
                release.set()
                wait_for(lambda: window.model_status == "failed", "model failure was not surfaced")
                self.assertIn("embedding cache unreadable", window.model_detail.text())
                self.assertFalse(window.start.isEnabled())
                window.retry_models.click()
                wait_for(window.start.isEnabled, "successful retry did not enable capture")
                self.assertIn("RAG 임베딩 준비 완료", window.model_detail.text())
                self.assertIn("RAG 재정렬 준비 완료", window.model_detail.text())
                window.start.click()
                wait_for(lambda: window.run is not None, "the prepared controller did not start")
                first = window.run
                self.assertIs(window.session_clock, first.resources.clock)
                self.assertIs(first.journal, window.journal)
                self.assertFalse(window.place.isEnabled())
                self.assertFalse(window.outline.handle.isVisible())
                self.assertEqual(window.capture.region, window.region)
                wait_for(lambda: window.collection_time.text().endswith("00:00:01"), "capture time did not advance")
                window.send.click()
                self.assertIn("답변 평가 중", window.collection_status.text())
                frozen = first.batch.session_ns
                self.assertEqual(first.resources.clock.now_ns(), frozen)
                wait_for(lambda: first.phase == "follow_up", "no follow-up prompt")
                window._countdown()
                self.assertIn("연속 질문 대기 중", window.collection_status.text())
                self.assertEqual(window.collection_time.text()[-8:], "00:00:01")
                self.assertEqual(first.resources.clock.now_ns(), frozen)
                self.assertFalse(window.place.isEnabled())
                window.send.click()
                wait_for(lambda: first.phase == "collecting", "capture did not resume after follow-up")
                wait_for(lambda: window.collection_time.text().endswith("00:00:02"), "session clock was not resumed")
                window.stop.click()
                wait_for(lambda: window.run is None, "capture did not stop")
                self.assertIn("수집 종료", window.collection_status.text())
                final_time = first.resources.clock.now_ns()
                self.assertGreater(final_time, frozen)
                self.assertEqual(window.collection_time.text()[-8:], "00:00:02")
                recorded = read_run(first.resources.session_dir)
                self.assertEqual([row["metadata"]["session_time_ns"] for row in recorded["questions"]], [frozen] * 2)
                self.assertEqual(recorded["settings"]["capture_resolution"], [WIDTH, HEIGHT])
                self.assertEqual(recorded["settings"]["capture"]["interval_s"], 1.0)
                controller = window.controller
                self.assertEqual(first.resources.clock.now_ns(), final_time)
                cursor.return_value = (1700, 540)
                window.place.click()
                window.outline.handle.pressed.emit()
                cursor.return_value = (2070, 565)
                window.outline.handle.dragged.emit()
                window.start.click()
                wait_for(lambda: window.run is not None, "second session did not start")
                self.assertIs(window.controller, controller)
                self.assertIsNot(window.journal, first.journal)
                self.assertNotEqual(window.run.resources.session_id, first.resources.session_id)
                self.assertEqual(window.collection_time.text()[-8:], "00:00:00")
                classifier.prepare.assert_called_once_with()
                classifier.warm_up.assert_called_once_with(WIDTH, HEIGHT)
                self.assertEqual(embedder.prepare.call_count, 2)  # one failure, one successful load
                reranker.prepare.assert_called_once_with()
            finally:
                release.set()
                window.close()
                wait_for(lambda: not window.isVisible(), "window could not close")

    def test_close_during_model_preparation_does_not_block_the_window(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from final_evaluation.window import EvaluationWindow

        app = QApplication.instance() or QApplication([])
        entered, release = Event(), Event()

        def prepare_frame():
            entered.set()
            if not release.wait(5):
                raise RuntimeError("window close blocked while the model was preparing")

        classifier = SimpleNamespace(prepare=prepare_frame)
        embedder = FakeEmbedder()
        embedder.prepare = Mock()
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"CLUE_FAKE_LLM": "1", "CLUE_FRAME_CLASSIFIER": "cpu",
                                   "CLUE_ENABLE_AUDIO": "0", "CLUE_USE_KO_RERANKER": "0"}),
            patch("desktop_app.controller.find_spec", return_value=object()),
            patch("rag.embeddings.SentenceTransformerEmbedder", return_value=embedder),
            patch("frame_processing.experiments.heuristic.LayoutHeuristicClassifier", return_value=classifier),
            patch("final_evaluation.window.evaluation_environment", return_value={}),
        ):
            window = EvaluationWindow(Path.cwd(), Path(tmp), 1)
            try:
                window.show()
                self.wait_for(app, entered.is_set, "frame model did not begin preparing")
                window.close()
                self.assertTrue(window.isMinimized())
                self.assertTrue(window.close_pending)
                self.assertEqual(window.model_status, "preparing")
                self.assertIsNone(window.controller.session)
                release.set()
                self.wait_for(app, lambda: not window.isVisible(), "window did not close after cleanup")
                embedder.prepare.assert_not_called()
            finally:
                release.set()
                window.close()


if __name__ == "__main__":
    unittest.main()
