from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from context_qa import ContextQAService, ContextStore, FakeLLM, OpenAIClient, create_context_qa
from context_qa.llm import ImagePart, LLMRequest, TextPart
from context_qa.recent_window import MODE, select_recent_window
from context_qa.recent_window_store import RecentWindowStore, _write_jpeg
from core import SessionClock, SessionManager
from desktop_app.controller import production_controller
from frame_processing import FrameProcessor
from interface_spec.contracts import (
    AnswerCancelled, AnswerDelta, AnswerFailed, AnswerResult, CaptureRegion, FrameDecision,
    FrameRecord, FrameSource, QuestionRequest, SessionState, TranscriptSegment,
)
from interface_spec.recent_window import RecentWindowFrame
from session_analyzer.analysis import analyze
from session_analyzer.reader import read_session
from session_analyzer.report import write_report

SID = "recent"
REGION = CaptureRegion(0, 0, 48, 32)
END = 3_000_000


def question(qid="q", ms=END, **kwargs):
    return QuestionRequest(SID, qid, "아까 교수님이 설명한 그림이 뭐였지?", ms, ms, **kwargs)


def frame(index, ms, ns=None):
    return FrameRecord(SID, f"f{index}", index, ms, f"frames/f{index}.jpg",
                       None, FrameSource.PERIODIC, None,
                       FrameDecision.PERIODIC_SAVE, timestamp_ns=ns)


def capture(index, ms, ns=None):
    pixels = np.full((REGION.height, REGION.width, 3), index % 255, dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", pixels)
    return RecentWindowFrame(SID, f"f{index}", index, ms, f"frames/f{index}.jpg",
                             None, FrameSource.PERIODIC, None, FrameDecision.PERIODIC_SAVE,
                             timestamp_ns=ns, jpeg=encoded.tobytes())


def identical_image(region):
    return np.full((region.height, region.width, 3), 128, dtype=np.uint8)


class BaselineCaptureTests(unittest.TestCase):
    def test_default_one_fps_keeps_identical_frames_and_resumes(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            output, errors = Queue(), []
            classifier = Mock(side_effect=AssertionError("unexpected classifier"))
            with patch("frame_processing.processor.SSIMComparator", side_effect=AssertionError("SSIM")):
                processor = FrameProcessor(backend=SimpleNamespace(grab=identical_image),
                                           classifier_factory=classifier, store_every_frame=True)
            clock = SessionClock()
            processor.set_region(REGION)
            processor.start(SID, directory, clock, output, errors.append)
            try:
                first, second, third = [output.get(timeout=3) for _ in range(3)]
                intervals = [second.timestamp_ms - first.timestamp_ms, third.timestamp_ms - second.timestamp_ms]
                self.assertTrue(all(850 < elapsed < 1300 for elapsed in intervals), intervals)
                captures = [first, second, third]
                self.assertEqual(len({record.image_path for record in captures}), 3)
                self.assertEqual(len({record.jpeg for record in captures}), 1)
                self.assertEqual(list((folder / "frames").iterdir()), [])
                self.assertEqual(first.decision, FrameDecision.PERIODIC_SAVE)
                self.assertIsNone(first.group_id)
                self.assertIsNone(first.frame_type)
                with self.assertRaises(RuntimeError):
                    processor.capture_now(FrameSource.QUESTION_START)
                processor.pause()
                clock.pause()
                with self.assertRaises(Empty):
                    output.get(timeout=.08)
                processor.prepare_resume()
                clock.resume()
                processor.resume()
                resumed = output.get(timeout=2)
                self.assertEqual(resumed.capture_seq, third.capture_seq + 1)
                self.assertGreaterEqual(resumed.timestamp_ms, third.timestamp_ms)
            finally:
                processor.stop()
            self.assertEqual(errors, [])
            classifier.assert_not_called()

    def test_capture_failure_and_save_failure_are_reported_without_an_event(self):
        for stage in ("CAPTURE_FAILED", "SAVE_FAILED"):
            with self.subTest(stage=stage), TemporaryDirectory() as directory:
                backend = SimpleNamespace(grab=identical_image)
                if stage == "CAPTURE_FAILED":
                    backend.grab = Mock(side_effect=OSError("device"))
                output, errors = Queue(), Queue()
                processor = FrameProcessor(backend=backend, store_every_frame=True)
                processor.set_region(REGION)
                with patch("frame_processing.storage.JPEGFrameStore.encode", side_effect=OSError("encoder")):
                    processor.start(SID, directory, SessionClock(), output, errors.put)
                    try:
                        self.assertEqual(errors.get(timeout=2).code, stage)
                        self.assertFalse(processor.wait_for_periodic_delivery(.1))
                        self.assertTrue(output.empty())
                    finally:
                        processor.stop()


class BaselineRetentionTests(unittest.TestCase):
    def test_fifo_removes_images_and_rows_and_reports_actual_bytes(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            with RecentWindowStore(SID, folder) as store:
                for seq in range(1, 361):
                    self.assertTrue(store.add_event(capture(seq, seq * 1000)))
                    self.assertLessEqual(len(list((folder / "frames").glob("*.jpg"))), 30)
                self.assertEqual(store.count("frames"), 30)
                self.assertEqual(store.count("frame_history"), 30)
                self.assertFalse(store.add_event(capture(1, 1000)))  # Already evicted, replay is harmless.
                for seq in (1, 330):
                    self.assertIsNone(store.get_frame(f"f{seq}"))
                self.assertEqual([frame.capture_seq for frame in store.frame_history()], list(range(331, 361)))

            summary = analyze(read_session(folder))["summary"]
            expected_bytes = sum(path.stat().st_size for path in (folder / "frames").glob("*.jpg"))
            self.assertEqual(summary["periodic_captured_total"], 360)
            self.assertEqual(summary["periodic_evicted_total"], 330)
            self.assertEqual(summary["periodic_retained"], 30)
            self.assertEqual(summary["periodic_retained_bytes"], expected_bytes)
            self.assertEqual(summary["jpeg_bytes"], expected_bytes)
            self.assertEqual(summary["observed_range"]["start_ms"], 1000)
            self.assertEqual(summary["missing_images"], 0)

    def test_failed_write_restores_previous_fifo_and_retry_evicts_once(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            with RecentWindowStore(SID, folder) as store:
                store.add_events(capture(seq, seq * 1000) for seq in range(1, 31))

                def fail_new_capture(path, jpeg):
                    if path.name == "f31.jpg":
                        self.assertEqual(len(list((folder / "frames").glob("*.jpg"))), 29)
                        raise OSError("disk")
                    _write_jpeg(path, jpeg)

                with patch("context_qa.recent_window_store._write_jpeg", side_effect=fail_new_capture):
                    with self.assertRaisesRegex(OSError, "disk"):
                        store.add_event(capture(31, 31_000))
                self.assertEqual((folder / "frames" / "f1.jpg").read_bytes(), capture(1, 1000).jpeg)
                self.assertEqual([row.capture_seq for row in store.frame_history()], list(range(1, 31)))
                self.assertTrue(store.add_event(capture(31, 31_000)))
                self.assertFalse((folder / "frames" / "f1.jpg").exists())
                self.assertIsNone(store.get_frame("f1"))
                self.assertEqual(len(list((folder / "frames").glob("*.jpg"))), 30)
            summary = analyze(read_session(folder))["summary"]
            self.assertEqual((summary["periodic_captured_total"], summary["periodic_evicted_total"]), (31, 1))


class BaselineSelectionTests(unittest.TestCase):
    def setUp(self):
        self.store = ContextStore(SID, ":memory:")
        self.addCleanup(self.store.close)

    def test_window_limit_inclusive_endpoints_and_even_sampling(self):
        for i in reversed(range(33)):
            self.store.add_frame(frame(i, END - 31_000 + i * 1000))
        context = select_recent_window(question(), self.store)
        ids = [int(item.frame_id[1:]) for item in context.frames]
        self.assertEqual(ids, [1, 4, 8, 11, 14, 18, 21, 24, 28, 31])
        self.assertEqual(context.snapshots, ())

    def test_empty_and_small_windows_and_same_ms_future_frame(self):
        self.assertEqual(select_recent_window(question(), self.store).frames, ())
        exact_end = END * 1_000_000 + 200
        self.store.add_frame(frame(1, END - 30_000, exact_end - 30_000_000_000 - 1))
        self.store.add_frame(frame(2, END - 30_000, exact_end - 30_000_000_000))
        self.store.add_frame(frame(3, END, exact_end))
        self.store.add_frame(frame(4, END, exact_end + 1))
        context = select_recent_window(question(submitted_ns=exact_end), self.store)
        self.assertEqual([f.frame_id for f in context.frames], ["f2", "f3"])

    def test_irregular_capture_uses_time_distance_not_index(self):
        offsets = [0, 1, 2, 3, 4, 5, 7000, 9000, 11_000, 14_000, 17_000, 20_000, 23_000, 30_000]
        for i, offset in enumerate(offsets):
            self.store.add_frame(frame(i, END - 30_000 + offset))
        context = select_recent_window(question(), self.store)
        self.assertEqual([f.frame_id for f in context.frames],
                         ["f0", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13"])

    def test_all_finalized_transcripts_exclude_crossing_and_future_source_audio(self):
        parts = [
            TranscriptSegment(SID, "first", 10, 100, "처음 수업"),
            TranscriptSegment(SID, "later", END - 200, END, "제출까지 완료된 오디오", END),
            TranscriptSegment(SID, "crossing", END - 50, END + 50, "경계 걸침"),
            TranscriptSegment(SID, "future_audio", END - 80, END - 60, "나중 청크", END + 1),
            TranscriptSegment(SID, "future", END + 5, END + 80, "질문 이후"),
        ]
        self.store.add_events(reversed(parts))
        self.assertEqual(select_recent_window(question(), self.store).recent_transcripts, tuple(parts[:2]))

    def test_completed_qa_only_up_to_five_in_order_even_with_same_timestamp(self):
        self.assertEqual(select_recent_window(question(), self.store).qa_history, ())
        for i in range(8):
            q = question(f"q{i}", END - 1 if i < 6 else END)
            self.store.add_question(q)
            if i == 2:
                result = AnswerFailed(SID, q.question_id, "test", "failed", 1)
            elif i == 4:
                result = AnswerCancelled(SID, q.question_id, "partial", 1)
            else:
                result = AnswerResult(SID, q.question_id, "answer", i, (), (), 1, 1)
            self.store.add_answer(result)
            if i == 0:
                self.assertEqual(len(select_recent_window(question(), self.store).qa_history), 1)
        chosen = select_recent_window(question(), self.store).qa_history
        self.assertEqual([pair.question_id for pair in chosen], ["q1", "q3", "q5", "q6", "q7"])


class BaselineServiceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / SID
        (self.folder / "frames").mkdir(parents=True)
        self.events, self.errors, self.queue = [], [], Queue()

    def start(self, llm, **kwargs):
        service = create_context_qa(llm=llm, strategy=MODE, **kwargs)
        service.start(SID, str(self.folder), self.queue, self.events.append, self.errors.append)
        self.addCleanup(service.drain_and_stop)
        return service

    def ask(self, service, request=None):
        service.ask_async(request or question())
        self.assertTrue(service.wait_answer_saved(3))

    def test_baseline_streams_inputs_and_exports_metrics_without_rag_or_classifier(self):
        llm = FakeLLM()
        with patch("context_qa.service.classify", side_effect=AssertionError("classifier")), \
                patch("rag.HybridRAGIndex", side_effect=AssertionError("RAG")):
            service = self.start(llm)
            self.queue.put(capture(1, END - 1000))
            self.queue.put(TranscriptSegment(SID, "t1", 10, 50, "0초부터 들어오는 전사"))
            self.queue.put(TranscriptSegment("another", "other", 0, 50, "다른 세션"))
            service.store.add_question(question("history", END - 100))
            service.store.add_answer(AnswerResult(SID, "history", "a" * 500, 42, (), (), 1, 1))
            self.ask(service, QuestionRequest("another", "rejected", "x", 0, 1))
            self.ask(service)
        self.assertEqual(self.events[0].code, "session_mismatch")
        self.assertTrue(any(isinstance(event, AnswerDelta) for event in self.events))
        self.assertIsInstance(self.events[-1], AnswerResult)
        self.assertIsNone(self.events[-1].context_tag)
        self.assertEqual(self.events[-1].used_frame_ids, ("f1",))
        text = "\n".join(part.text for part in llm.requests[0].parts if isinstance(part, TextPart))
        self.assertIn("0초부터 들어오는 전사", text)
        self.assertIn("a" * 500, text)
        self.assertNotIn("현재 화면 확인 불가", text)
        self.assertNotIn("다른 세션", text)
        self.assertNotIn("제출 화면", llm.requests[0].instructions)
        self.assertEqual(service.store.count("chunk_embeddings"), 0)
        self.assertEqual(service.store.count("questions"), 2)
        self.assertEqual([error.code for error in self.errors], ["db_write_failed"])
        service.drain_and_stop()
        data = analyze(read_session(self.folder))
        self.assertEqual(data["summary"]["evaluation_strategy"], MODE)
        self.assertIsNone(data["summary"]["storage_reduction_pct"])
        self.assertEqual(data["summary"]["periodic_retained"], 1)
        self.assertEqual(data["summary"]["classification"], {})
        self.assertEqual(data["summary"]["snapshot_submit"], 0)
        self.assertEqual(data["summary"]["statuses"], {"completed": 2})
        report = write_report(data, self.folder, self.root / "analysis")
        exported = json.loads((report / "session_analysis.json").read_text(encoding="utf-8"))
        q = next(q for q in exported["questions"] if q["question_id"] == "q")
        self.assertEqual(q["used_frames"], [{"frame_id": "f1", "timestamp_ms": END - 1000, "timestamp_ns": None}])
        self.assertEqual(q["used_transcripts"], [{"segment_id": "t1", "start_ms": 10, "end_ms": 50}])
        self.assertEqual((q["image_count"], q["used_qa_ids"], q["strategy"]), (1, ["history"], MODE))
        self.assertTrue(0 <= q["first_response_latency_ms"] <= q["elapsed_ms"])
        self.assertIsNone(q["input_tokens"])
        self.assertIsNone(q["api_cost_usd"])
        self.assertIsNone(q["submit_capture_seq"])
        with (report / "response_analysis.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = {row["question_id"]: row for row in csv.DictReader(stream)}
        self.assertEqual((rows["q"]["session_id"], rows["q"]["status"], rows["q"]["input_tokens"]),
                         (SID, "completed", ""))

    def test_baseline_cannot_reopen_same_session_with_different_strategy(self):
        service = self.start(FakeLLM())
        service.drain_and_stop()
        other = ContextQAService(llm=FakeLLM())
        with self.assertRaisesRegex(ValueError, "cannot change evaluation strategy"):
            other.start(SID, str(self.folder), Queue(), self.events.append, self.errors.append)

    def test_pending_periodic_delivery_is_committed_before_selection(self):
        image = capture(1, END - 100)

        def deliver_pending(_timeout):
            self.queue.put(image)
            return True

        wait_for_capture = Mock(side_effect=deliver_pending)
        service = self.start(FakeLLM(), wait_for_capture=wait_for_capture)
        self.ask(service)
        wait_for_capture.assert_called_once()
        self.assertEqual(self.events[-1].used_frame_ids, ("f1",))

    def test_question_survives_rollover_before_selection_and_during_streaming(self):
        boundary, release_boundary, streaming, finish_stream = (Event() for _ in range(4))

        def wait_for_capture(timeout):
            boundary.set()
            return release_boundary.wait(timeout)

        llm = FakeLLM(hold=finish_stream)
        service = self.start(llm, wait_for_capture=wait_for_capture)
        service._on_answer_event = lambda event: (self.events.append(event), streaming.set())
        for seq in range(1, 31):
            self.queue.put(capture(seq, seq * 1000))
        self.queue.join()
        # f31 falls in the same millisecond as submission, but after its nanosecond cutoff.
        service.ask_async(question(ms=30_000, submitted_ns=30_000_000_100))
        try:
            self.assertTrue(boundary.wait(2))
            self.queue.put(capture(31, 30_000, 30_000_000_200))
            for seq in range(32, 62):
                self.queue.put(capture(seq, seq * 1000))
            self.queue.join()
            self.assertFalse((self.folder / "frames" / "f30.jpg").exists())
            release_boundary.set()
            self.assertTrue(streaming.wait(2))
            images = [part.path for part in llm.requests[0].parts if isinstance(part, ImagePart)]
            self.assertEqual(len(images), 10)
            self.assertEqual((images[0].name, images[-1].name), ("f1.jpg", "f30.jpg"))

            for seq in range(62, 92):
                self.queue.put(capture(seq, seq * 1000))
            self.queue.join()
            self.assertTrue(all(path.parent.name == "questions" and path.read_bytes() for path in images))
            self.assertEqual(len(list((self.folder / "frames").glob("*.jpg"))), 30)
            self.assertIsNone(service.store.get_frame("f1"))
            current = select_recent_window(question("later", ms=91_000), service.store)
            self.assertEqual((current.frames[0].frame_id, current.frames[-1].frame_id), ("f62", "f91"))
        finally:
            release_boundary.set()
            finish_stream.set()
        self.assertTrue(service.wait_answer_saved(2))
        self.assertIsInstance(self.events[-1], AnswerResult)
        service.drain_and_stop()
        data = analyze(read_session(self.folder))
        summary = data["summary"]
        self.assertEqual((summary["periodic_captured_total"], summary["periodic_evicted_total"]), (91, 61))
        self.assertEqual((summary["periodic_retained"], summary["jpeg_question_evidence_count"]), (30, 10))
        self.assertEqual(summary["jpeg_bytes"], summary["periodic_retained_bytes"] + summary["jpeg_question_evidence_bytes"])
        self.assertEqual(summary["missing_images"], 0)
        self.assertEqual(data["warnings"], [])
        report = write_report(data, self.folder, self.root / "analysis")
        exported = json.loads((report / "session_analysis.json").read_text(encoding="utf-8"))
        assets = {item["frame_id"]: item["asset"] for item in exported["frames"]}
        for frame_id in exported["questions"][0]["used_frame_ids"]:
            asset = report / assets[frame_id]
            self.assertIsNotNone(cv2.imdecode(np.fromfile(asset, dtype=np.uint8), cv2.IMREAD_COLOR))
        self.assertNotIn("f31", assets)

    def test_cancellation_preserves_partial_latency_and_does_not_enter_history(self):
        hold = Event()
        first_delta = Event()
        service = self.start(FakeLLM(hold=hold))
        service._on_answer_event = lambda event: (self.events.append(event), first_delta.set())
        service.ask_async(question())
        try:
            self.assertTrue(first_delta.wait(2))
            service.cancel_question("q")
        finally:
            hold.set()
        self.assertTrue(service.wait_answer_saved(2))
        record = service.store.answer_records()[0]
        self.assertEqual(record.status, "cancelled")
        self.assertTrue(record.answer)
        self.assertIsNotNone(record.first_response_latency_ms)
        self.assertFalse(service.store.recent_qa())

    def test_context_overflow_is_non_retryable_and_stores_failed_input(self):
        class ContextLengthError(Exception):
            status_code = 400
            code = "context_length_exceeded"

        create = Mock(side_effect=ContextLengthError("context capacity exceeded"))
        service = self.start(OpenAIClient(client=SimpleNamespace(responses=SimpleNamespace(create=create))))
        self.queue.put(TranscriptSegment(SID, "old", 1, 2, "전체 전사"))
        self.ask(service)
        record = service.store.answer_records()[0]
        self.assertEqual((record.status, record.error_code, record.used_segment_ids),
                         ("failed", "llm_context_limit", ("old",)))
        self.assertEqual(record.evaluation["error_message"], "입력이 모델의 맥락 한도를 초과했습니다.")
        self.assertEqual(len(record.evaluation["attempts"]), 1)
        self.assertEqual(create.call_count, 1)
        self.assertEqual(create.call_args.kwargs["truncation"], "disabled")

    def test_attempt_usage_and_cost_and_unknown_retry_usage(self):
        def response(kind, input_tokens, output_tokens, **details):
            usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                                    input_tokens_details=SimpleNamespace(**details))
            return SimpleNamespace(type=kind, response=SimpleNamespace(
                id=kind, model="gpt-6.2-sol", service_tier="default", usage=usage))

        def disconnected_with_usage():
            yield response("response.in_progress", 200, 0, cached_tokens=0, cache_write_tokens=0)
            raise ConnectionError("interrupted")

        completed = [
            SimpleNamespace(type="response.output_text.delta", delta="완료"),
            response("response.completed", 1000, 100, cached_tokens=100, cache_write_tokens=100),
        ]
        create = Mock(side_effect=[disconnected_with_usage(), iter(completed),
                                   ConnectionError("no usage"), iter(completed)])
        llm = OpenAIClient(model="gpt-6.2-sol", reasoning_effort="low", client=SimpleNamespace(
            base_url=SimpleNamespace(host="api.openai.com"), responses=SimpleNamespace(create=create)))
        service = self.start(llm)
        with patch("context_qa.service.RETRY_DELAY_S", 0):
            self.ask(service)
            self.ask(service, question("q2", END + 1))
        known, unknown = service.store.answer_records()
        self.assertEqual((known.input_tokens, known.output_tokens, known.retries), (1200, 100, 1))
        self.assertAlmostEqual(known.evaluation["api_cost_usd"], .00326)
        self.assertEqual(known.evaluation["llm"]["reasoning_effort"], "low")
        self.assertEqual([a["error_code"] for a in known.evaluation["attempts"]], ["llm_stream_error", None])
        self.assertIsNone(unknown.input_tokens)
        self.assertIsNone(unknown.evaluation["api_cost_usd"])
        self.assertEqual(unknown.evaluation["attempts"][1]["usage"]["input_tokens"], 1000)

    def test_premature_api_stream_end_is_reported_as_failure(self):
        client = OpenAIClient(client=SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: iter(()))))
        with self.assertRaisesRegex(Exception, "response.completed"):
            list(client.stream(LLMRequest("instructions", (TextPart("q"),))))


class LegacyRecentWindowDesktopTests(unittest.TestCase):
    def test_production_uses_full_snapshots_with_a_legacy_evaluation_setting(self):
        app = QApplication.instance() or QApplication([])

        def wait_until(predicate):
            until = time.monotonic() + 4
            while time.monotonic() < until:
                app.processEvents()
                if predicate():
                    return
                time.sleep(.01)
            self.fail("desktop event deadline expired")

        with TemporaryDirectory() as directory, patch.dict(os.environ, {
            "CLUE_FAKE_LLM": "1", "CLUE_ENABLE_AUDIO": "0", "CLUE_EVALUATION_MODE": MODE,
            "CLUE_FRAME_CLASSIFIER": "cpu",
        }), patch("desktop_app.controller.find_spec", return_value=None), \
                patch("frame_processing.capture.WindowsWindowCapture.grab", side_effect=identical_image):
            controller = production_controller()
            self.addCleanup(controller.shutdown)
            controller.session_manager = SessionManager(directory)
            events = []
            controller.answer_event_received.connect(events.append)
            sid = controller.start_session(REGION, "default")
            try:
                wait_until(lambda: controller.state == SessionState.RUNNING)
                wait_until(lambda: controller.context_qa.store.count("frames") > 0)
                os.environ["CLUE_EVALUATION_MODE"] = "unknown-legacy-setting"
                qid = controller.begin_question()
                controller.submit_question(qid, "화면을 설명해 줘")
                wait_until(lambda: any(isinstance(event, AnswerResult) for event in events))
                self.assertTrue(any(isinstance(event, AnswerDelta) for event in events))
                controller.pause_session()
                wait_until(lambda: controller.state == SessionState.PAUSED)
                controller.resume_session()
                wait_until(lambda: controller.state == SessionState.RUNNING)
            finally:
                controller.stop_session()
                wait_until(lambda: controller.state == SessionState.IDLE)
            report = analyze(read_session(Path(directory) / sid))
            self.assertEqual(report["summary"]["evaluation_strategy"], "full")
            self.assertEqual(report["summary"]["runtime_settings"]["capture"]["interval_s"], 1.0)
            self.assertEqual(report["summary"]["runtime_settings"]["capture_regions"][0]["width"], REGION.width)
            self.assertEqual(report["summary"]["runtime_settings"]["audio"]["enabled"], False)
            self.assertEqual(report["summary"]["snapshot_start"], 1)
            self.assertEqual(report["summary"]["snapshot_submit"], 1)
            self.assertEqual(report["questions"][0]["status"], "completed")
