"""Contract and lifecycle checks for the initial desktop integration."""

from __future__ import annotations

import logging
import tempfile
import unittest
from inspect import signature
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Timer
from unittest.mock import Mock, patch
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QEventLoop, QPoint, QRect, QSettings, QTimer, Qt
from PySide6.QtGui import QContextMenuEvent, QPixmap, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QPushButton

from audio_processing import AudioProcessor
from audio_processing.chunks import AudioBlock, SpeechSpan
from context_qa import ContextQAService, FakeLLM, FakeRAG
from context_qa.llm import TextPart
from core import SessionManager
from desktop_app.adapters import (
    MockAudioProcessor,
    MockContextQA,
    MockFrameProcessor,
    enqueue_event,
    protocol_adapters,
)
from desktop_app.controller import DesktopController, _ModeModules
from desktop_app.controller import default_controller
from desktop_app.main import PrivateLogFormatter, load_project_environment
from desktop_app.main_window import ConversationView, MainWindow
from desktop_app.region_selector import RegionSelector
from desktop_app.api_key_dialog import ApiKeyDialog
from desktop_app.styles import ClueDialog
from desktop_app.tutorial import TutorialDialog
from desktop_app.window_selector import WindowSelectionDialog
from frame_processing import FrameProcessor
from frame_processing.capture import WindowMinimizedError
from frame_processing.experiments.heuristic import LayoutHeuristicClassifier
from frame_processing.synthetic import SyntheticCapture
from interface_spec.contracts import (
    AnswerCancelled,
    AnswerDelta,
    AnswerFailed,
    AnswerResult,
    AudioProcessorAPI,
    CaptureRegion,
    ContextQAAPI,
    FrameProcessorAPI,
    SessionState,
)


class DesktopControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def make_controller(self, frame=None, audio=None, context=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        frame = frame or MockFrameProcessor()
        audio = audio or MockAudioProcessor()
        context = context or MockContextQA()
        controller = DesktopController(
            frame,
            audio,
            context,
            SessionManager(Path(directory.name) / "sessions"),
        )
        self.addCleanup(controller.deleteLater)
        return controller, frame, audio, context

    def wait_operation(self, controller: DesktopController, operation: str) -> None:
        loop = QEventLoop()
        poll = QTimer()
        poll.setInterval(5)
        poll.timeout.connect(
            lambda: loop.quit()
            if controller._pending_operation != operation
            else None
        )
        poll.start()
        QTimer.singleShot(3000, loop.quit)
        if controller._pending_operation == operation:
            loop.exec()
        poll.stop()
        self.assertIsNone(controller._pending_operation)

    def test_minimized_window_keeps_audio_and_qa_running_in_the_same_session(self) -> None:
        minimized = Event()

        class WindowCapture(SyntheticCapture):
            def grab(self, region):
                if minimized.is_set():
                    raise WindowMinimizedError("minimized")
                return super().grab(region)

        blocks = Queue()

        def read_audio():
            try:
                return blocks.get(timeout=.01)
            except Empty:
                return None

        source = Mock()
        source.read.side_effect = read_audio
        source.has_pending.side_effect = lambda: not blocks.empty()
        transcriber = Mock(model_name="test-whisper", actual_device="cpu", actual_compute_type="int8", language="ko", device_index=0)
        transcriber.transcribe.return_value = (SpeechSpan(0.0, .04, "minimized lecture audio"),)
        audio = AudioProcessor(source=source, transcriber=transcriber, period_seconds=.05,
                               overlap_seconds=0, boundary_holdback_ms=0)
        frame = FrameProcessor(backend=WindowCapture(), classifier_factory=LayoutHeuristicClassifier,
                               interval_s=.04)
        llm = FakeLLM(text="Transcript-based answer.")
        rag = FakeRAG()
        context = ContextQAService(llm=llm, rag=rag, poll_timeout_s=.02)
        controller, *_ = self.make_controller(frame=frame, audio=audio, context=context)
        controller.audio_enabled = True
        window = MainWindow(controller)
        window.show()
        self.addCleanup(window.close)
        self.addCleanup(controller.shutdown)
        statuses = []
        controller.frame_capture_status_changed.connect(statuses.append)

        def wait_for(predicate):
            for _ in range(150):
                if predicate():
                    return
                QTest.qWait(20)
            self.assertTrue(predicate(), "timed out waiting for capture or Q&A")

        controller.start_session(CaptureRegion(0, 0, 160, 120), "default")
        self.wait_operation(controller, "start")
        session = controller.session
        wait_for(lambda: context.store.count("frames") > 0)
        minimized.set()
        wait_for(lambda: statuses == ["CAPTURE_WAITING"])
        self.assertEqual(window.collection_label.text(), "선택한 창이 최소화되어 화면 수집을 일시 대기 중입니다.")
        elapsed = session.clock.now_ms()
        blocks.put(AudioBlock([0.1] * 800, elapsed))
        wait_for(lambda: bool(context.store.transcripts_between(
            None, session.clock.now_ms(), cutoff_source_audio=True,
        )))
        self.assertTrue(transcriber.transcribe.called)
        source.stop.assert_not_called()

        def ask(text):
            window.question_input.setPlainText(text)
            QTest.keyClick(window.question_input, Qt.Key.Key_Return)
            wait_for(lambda: window._awaiting_question_id is None)
            return "\n".join(part.text for part in llm.requests[-1].parts if isinstance(part, TextPart))

        prompt = ask("What is on the screen now?")
        self.assertIn("현재 화면 확인 불가", prompt)
        self.assertIn("minimized lecture audio", prompt)
        self.assertFalse(context.last_selection.snapshots)
        self.assertEqual(controller.state, SessionState.RUNNING)
        self.assertGreater(session.clock.now_ms(), elapsed)

        minimized.clear()
        wait_for(lambda: statuses == ["CAPTURE_WAITING", "CAPTURE_RESUMED"])
        self.assertEqual(window.collection_label.text(), "화면·시스템 오디오 수집 중")
        self.assertNotIn("현재 화면 확인 불가", ask("What is shown after restoring?"))
        self.assertEqual(len(context.last_selection.snapshots), 2)
        self.assertIs(controller.session, session)
        self.assertIs(context.rag, rag)
        self.assertEqual(rag.calls.count("start"), 1)
        self.assertNotIn("새로운 캡처 세션", window.conversation.toPlainText())
        self.assertNotIn("CAPTURE_FAILED", window.conversation.toPlainText())
        self.assertFalse(audio.errors)
        controller.stop_session()
        self.wait_operation(controller, "stop")

    def test_mock_adapters_match_protocol_method_names_and_parameter_order(self) -> None:
        frame, audio, context = protocol_adapters()
        for instance, protocol in (
            (frame, FrameProcessorAPI),
            (audio, AudioProcessorAPI),
            (context, ContextQAAPI),
        ):
            for name in protocol.__dict__:
                if name.startswith("_"):
                    continue
                expected = getattr(protocol, name, None)
                actual = getattr(type(instance), name, None)
                if callable(expected):
                    self.assertTrue(callable(actual), name)
                    self.assertEqual(
                        list(signature(expected).parameters),
                        list(signature(actual).parameters),
                        name,
                    )
                    self.assertEqual(
                        signature(expected).return_annotation,
                        signature(actual).return_annotation,
                        f"{name} return type",
                    )

    def test_controller_matches_app_controller_protocol(self) -> None:
        controller = default_controller()
        self.addCleanup(controller.deleteLater)
        from interface_spec.contracts import AppControllerAPI

        for name, expected in AppControllerAPI.__dict__.items():
            if name.startswith("_") or not callable(expected):
                continue
            actual = getattr(type(controller), name)
            self.assertEqual(list(signature(expected).parameters), list(signature(actual).parameters))
            self.assertEqual(signature(expected).return_annotation, signature(actual).return_annotation)

    def test_automatic_audio_prepares_cpu_after_gpu_failure_and_reuses_it(self) -> None:
        controller, *_ = self.make_controller()
        gpu = Mock()
        gpu.prepare_model.side_effect = RuntimeError("GPU unavailable")
        cpu = Mock()
        options = Mock(return_value=iter(((gpu, "GPU"), (cpu, "CPU"))))
        controller._automatic_audio_options = options
        controller._prepare_automatic_audio()
        controller._preopen_audio()
        region = CaptureRegion(0, 0, 640, 480)
        for _ in range(2):
            controller.start_session(region, "default")
            self.wait_operation(controller, "start")
            self.assertEqual(controller.state, SessionState.RUNNING)
            self.assertIs(controller.audio_processor, cpu)
            controller.stop_session()
            self.wait_operation(controller, "stop")
            self.assertEqual(controller.state, SessionState.IDLE)

        controller.shutdown()
        options.assert_called_once_with()
        gpu.start.assert_not_called()
        cpu.prepare_model.assert_called_once_with()
        self.assertEqual(cpu.start.call_count, 2)
        self.assertEqual(cpu.preopen_device.call_count, 3)
        cpu.close_preopened_device.assert_called_once_with()

    def test_session_start_propagates_one_shared_resource_set(self) -> None:
        controller, frame, audio, context = self.make_controller()
        session_id = controller.start_session(CaptureRegion(10, 20, 800, 600), "dev-1")
        self.wait_operation(controller, "start")
        session = controller.session
        self.assertEqual(controller.state, SessionState.RUNNING)
        self.assertEqual(session_id, session.session_id)
        self.assertEqual(frame.session_id, audio.session_id)
        self.assertEqual(frame.session_id, context.session_id)
        self.assertEqual(frame.session_dir, str(session.session_dir))
        self.assertEqual(context.session_dir, str(session.session_dir))
        self.assertIs(frame.clock, session.clock)
        self.assertIs(audio.clock, session.clock)
        self.assertIs(frame.output_queue, session.output_queue)
        self.assertIs(audio.output_queue, session.output_queue)
        self.assertIs(context.input_queue, session.output_queue)
        with self.assertRaises(RuntimeError):
            controller.start_session(CaptureRegion(0, 0, 10, 10), "dev-1")

    def test_pause_resume_and_stop_follow_contract_state_order(self) -> None:
        controller, _frame, _audio, context = self.make_controller()
        controller.start_session(CaptureRegion(0, 0, 10, 10), "default")
        self.wait_operation(controller, "start")
        before_pause = controller.session.clock.now_ms()
        controller.pause_session()
        self.assertEqual(controller.state, SessionState.PAUSING)
        self.wait_operation(controller, "pause")
        self.assertEqual(controller.state, SessionState.PAUSED)
        frozen = controller.session.clock.now_ms()
        self.assertGreaterEqual(frozen, before_pause)
        controller.resume_session()
        self.wait_operation(controller, "resume")
        self.assertEqual(controller.state, SessionState.RUNNING)
        controller.stop_session()
        self.wait_operation(controller, "stop")
        self.assertEqual(controller.state, SessionState.IDLE)
        self.assertIsNone(controller.session_manager.active_session)
        self.assertFalse(context.running)

    def test_context_drain_finishes_before_session_reference_is_released(self) -> None:
        order: list[str] = []

        class TrackingManager(SessionManager):
            def finish_session(self, session_id: str) -> None:
                order.append("finish_session")
                super().finish_session(session_id)

        class TrackingContext(MockContextQA):
            def drain_and_stop(self) -> None:
                order.append("drain_and_stop")
                super().drain_and_stop()

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        context = TrackingContext()
        controller = DesktopController(
            MockFrameProcessor(),
            MockAudioProcessor(),
            context,
            TrackingManager(Path(directory.name) / "sessions"),
        )
        self.addCleanup(controller.deleteLater)
        controller.start_session(CaptureRegion(0, 0, 10, 10), "default")
        self.wait_operation(controller, "start")
        controller.stop_session()
        self.wait_operation(controller, "stop")
        self.assertEqual(order, ["drain_and_stop", "finish_session"])

    def test_stop_queued_during_pause_wins_final_state(self) -> None:
        class DelayedPauseFrame(MockFrameProcessor):
            def pause(self) -> None:
                Event().wait(0.05)
                super().pause()

        controller, _frame, _audio, _context = self.make_controller(frame=DelayedPauseFrame())
        controller.start_session(CaptureRegion(0, 0, 10, 10), "default")
        self.wait_operation(controller, "start")
        controller.pause_session()
        controller.stop_session()
        self.assertEqual(controller.state, SessionState.STOPPING)
        loop = QEventLoop()
        controller.state_changed.connect(
            lambda state: loop.quit() if state == SessionState.IDLE else None
        )
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
        self.assertEqual(controller.state, SessionState.IDLE)

    def test_start_queued_once_and_uses_latest_region_after_model_preparation(self) -> None:
        controller, frame, _, _ = self.make_controller()
        ready = Event()
        controller._model_status = "pending"
        frame.capture_settings = {"store_every_frame": True}
        frame.prepare_model = Mock()
        frame.release_model = Mock()
        controller._mode_modules = _ModeModules(
            frame, controller.context_qa, (("test", lambda: ready.wait(3)),),
        )
        first = CaptureRegion(0, 0, 10, 10)
        latest = CaptureRegion(0, 0, 20, 20)
        controller.request_start(first, "default")
        controller.request_start(first, "default")
        controller.set_capture_region(latest)
        self.assertTrue(controller.start_requested)
        self.assertIsNone(controller.session_manager.active_session)

        loop = QEventLoop()
        controller.state_changed.connect(
            lambda state: loop.quit() if state == SessionState.RUNNING else None
        )
        ready.set()
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
        self.assertEqual(controller.state, SessionState.RUNNING)
        self.assertEqual(frame.region, latest)
        self.assertFalse(controller.start_requested)
        controller.stop_session()
        self.wait_operation(controller, "stop")

    def test_shutdown_waits_for_model_preparation_and_discards_queued_start(self) -> None:
        controller, frame, _, _ = self.make_controller()
        entered, release = Event(), Event()

        def prepare():
            entered.set()
            release.wait(3)

        controller._model_status = "pending"
        frame.capture_settings = {"store_every_frame": True}
        frame.prepare_model = Mock()
        frame.release_model = Mock()
        controller._mode_modules = _ModeModules(
            frame, controller.context_qa, (("test", prepare),),
        )
        controller.request_start(CaptureRegion(0, 0, 10, 10), "default")
        self.assertTrue(entered.wait(3))
        timer = Timer(0.05, release.set)
        timer.start()
        try:
            controller.shutdown()
        finally:
            timer.join()
        self.app.processEvents()
        self.assertTrue(release.is_set())
        self.assertFalse(frame.running)
        self.assertIsNone(controller.session_manager.active_session)

    def test_partial_initialization_failure_rolls_back_started_modules(self) -> None:
        class FailingAudio(MockAudioProcessor):
            def start(self, session_id, clock, output_queue, on_error) -> None:
                raise RuntimeError("audio initialization failed")

        controller, frame, _audio, context = self.make_controller(audio=FailingAudio())
        failed = []
        controller.error_raised.connect(failed.append)
        controller.start_session(CaptureRegion(0, 0, 10, 10), "default")
        loop = QEventLoop()
        controller.error_raised.connect(lambda _message: loop.quit())
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
        self.assertEqual(controller.state, SessionState.ERROR)
        self.assertIsNone(controller.session)
        self.assertIsNone(controller.session_manager.active_session)
        self.assertFalse(frame.running)
        self.assertFalse(context.running)
        self.assertTrue(any("audio initialization failed" in item for item in failed))

    def test_queued_stop_completes_after_pause_failure(self) -> None:
        class FailingPauseFrame(MockFrameProcessor):
            def pause(self) -> None:
                Event().wait(0.03)
                raise RuntimeError("pause failed")

        controller, _frame, _audio, _context = self.make_controller(frame=FailingPauseFrame())
        controller.start_session(CaptureRegion(0, 0, 10, 10), "default")
        self.wait_operation(controller, "start")
        controller.pause_session()
        controller.stop_session()
        loop = QEventLoop()
        timer = QTimer()
        timer.setInterval(5)
        timer.timeout.connect(
            lambda: loop.quit() if controller.state == SessionState.IDLE else None
        )
        timer.start()
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
        timer.stop()
        self.assertEqual(controller.state, SessionState.IDLE)
        self.assertIsNone(controller.session_manager.active_session)

    def test_gui_event_loop_keeps_processing_while_start_is_blocked(self) -> None:
        entered = Event()

        class SlowFrame(MockFrameProcessor):
            def start(self, session_id, session_dir, clock, output_queue, on_error) -> None:
                entered.set()
                Event().wait(0.1)
                super().start(session_id, session_dir, clock, output_queue, on_error)

        controller, *_ = self.make_controller(frame=SlowFrame())
        timer_fired = []
        controller.start_session(CaptureRegion(0, 0, 10, 10), "default")
        QTimer.singleShot(10, lambda: timer_fired.append(True))
        self.wait_operation(controller, "start")
        self.assertTrue(entered.is_set())
        self.assertTrue(timer_fired)

    def test_window_controls_and_question_error_state(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        QTest.qWait(20)
        self.assertFalse(window.start_button.isEnabled())
        window._region_selected(CaptureRegion(0, 0, 640, 480))
        self.assertTrue(window.start_button.isEnabled())

        QTest.mouseClick(window.start_button, Qt.MouseButton.LeftButton)
        self.wait_operation(controller, "start")
        self.assertEqual(window.state_label.text(), "RUNNING")
        self.assertTrue(window.pause_button.isEnabled())

        QTest.mouseClick(window.pause_button, Qt.MouseButton.LeftButton)
        self.wait_operation(controller, "pause")
        self.assertEqual(window.state_label.text(), "PAUSED")
        QTest.mouseClick(window.resume_button, Qt.MouseButton.LeftButton)
        self.wait_operation(controller, "resume")

        QTest.keyClicks(window.question_input, "Explain this slide")
        self.assertIsNotNone(window._draft_id)
        QTest.mouseClick(window.send_button, Qt.MouseButton.LeftButton)
        QTest.qWait(40)
        self.assertIsNone(window._awaiting_question_id)
        self.assertIn("AI answers are unavailable", window.conversation.toPlainText())
        self.assertTrue(window.question_input.isEnabled())

        QTest.mouseClick(window.stop_button, Qt.MouseButton.LeftButton)
        self.wait_operation(controller, "stop")
        self.assertEqual(window.state_label.text(), "IDLE")
        self.assertIsNone(window._region)
        self.assertFalse(window.start_button.isEnabled())
        self.assertEqual(window.region_label.text(), "선택된 영역 없음")
        self.assertIn("Explain this slide", window.conversation.toPlainText())
        self.assertIn("AI answers are unavailable", window.conversation.toPlainText())
        self.assertEqual(window.elapsed_label.text(), "00:00:00")

    def test_window_picker_preserves_handles_and_cancel_keeps_active_target(self) -> None:
        controller, *_ = self.make_controller()
        controller.window_capture_backend = Mock()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        self.addCleanup(controller.shutdown)
        window.show()
        candidates = [(101, "Lecture"), (202, "Lecture"), (303, "Long title " * 30)]

        def select_second_window():
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, WindowSelectionDialog):
                QTest.keyClick(dialog.window_list, Qt.Key.Key_Down)
                QTest.keyClick(dialog.window_list, Qt.Key.Key_Return)
                if dialog.isVisible():
                    dialog.reject()

        with patch("frame_processing.capture.WindowsWindowCapture.list_windows", return_value=candidates) as list_windows:
            QTimer.singleShot(0, select_second_window)
            QTest.mouseClick(window.window_button, Qt.MouseButton.LeftButton)
            controller.window_capture_backend.select.assert_called_once_with(202)
            self.assertEqual(window._capture_window, (202, "Lecture"))
            self.assertEqual(window.region_label.text(), "창: Lecture")

            QTest.mouseClick(window.start_button, Qt.MouseButton.LeftButton)
            self.wait_operation(controller, "start")
            original_session = controller.session
            window._choose_window()
            self.assertEqual(list_windows.call_count, 1)
            controller.pause_session()
            self.wait_operation(controller, "pause")

            def cancel_picker():
                dialog = self.app.activeModalWidget()
                if isinstance(dialog, WindowSelectionDialog):
                    QTest.keyClick(dialog, Qt.Key.Key_Escape)

            QTimer.singleShot(0, cancel_picker)
            QTest.mouseClick(window.window_button, Qt.MouseButton.LeftButton)
            controller.window_capture_backend.select.assert_called_once_with(202)
            self.assertEqual(window._capture_window, (202, "Lecture"))
            self.assertIs(controller.session, original_session)
            controller.stop_session()
            self.wait_operation(controller, "stop")

    def test_region_selector_maps_logical_points_to_native_monitor_pixels(self) -> None:
        logical_geometry = QRect(0, 0, 1920, 1080)
        native_bounds = (0, 0, 3840, 2160)
        mapped = RegionSelector._logical_to_physical(
            QPoint(960, 540), logical_geometry, native_bounds, 1.0
        )
        self.assertEqual(mapped, QPoint(1920, 1080))

        fallback_mapped = RegionSelector._logical_to_physical(
            QPoint(960, 540), logical_geometry, None, 2.0
        )
        self.assertEqual(fallback_mapped, QPoint(1920, 1080))

    def test_project_environment_loader_reads_env_without_overriding_process_values(self) -> None:
        variable = "CLUE_TEST_DOTENV_VALUE"
        previous = os.environ.pop(variable, None)
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                Path(temp_dir, ".env").write_text(f"{variable}=from-file\n", encoding="utf-8")
                load_project_environment(Path(temp_dir))
                self.assertEqual(os.environ.get(variable), "from-file")
                os.environ[variable] = "from-process"
                load_project_environment(Path(temp_dir))
                self.assertEqual(os.environ.get(variable), "from-process")
        finally:
            os.environ.pop(variable, None)
            if previous is not None:
                os.environ[variable] = previous

    def test_window_renders_streamed_answer_deltas(self) -> None:
        class StreamingContext(MockContextQA):
            def ask_async(self, request) -> None:
                self.requests.append(request)

        controller, _frame, _audio, context = self.make_controller(context=StreamingContext())
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        window._region_selected(CaptureRegion(0, 0, 640, 480))
        controller.start_session(CaptureRegion(0, 0, 640, 480), "default")
        self.wait_operation(controller, "start")
        QTest.keyClicks(window.question_input, "What is shown?")
        question_id = window._draft_id
        QTest.mouseClick(window.send_button, Qt.MouseButton.LeftButton)
        request = context.requests[0]
        context.on_answer_event(
            AnswerDelta(request.session_id, question_id, 0, "This slide shows ")
        )
        context.on_answer_event(
            AnswerDelta(request.session_id, question_id, 1, "a cache hierarchy.")
        )
        context.on_answer_event(
            AnswerResult(
                request.session_id,
                question_id,
                "This slide shows a cache hierarchy and a TLB.",
                None,
                (),
                (),
                20,
                50,
            )
        )
        QTest.qWait(40)
        transcript = window.conversation.toPlainText()
        self.assertEqual(transcript.count("This slide shows a cache hierarchy and a TLB."), 1)
        self.assertNotIn("hierarchy.", transcript)
        self.assertIsNone(window._awaiting_question_id)
        controller.stop_session()
        self.wait_operation(controller, "stop")

    def test_cancelled_stream_cannot_modify_the_next_answer(self) -> None:
        class StreamingContext(MockContextQA):
            def ask_async(self, request) -> None:
                self.requests.append(request)

        controller, _, _, context = self.make_controller(context=StreamingContext())
        window = MainWindow(controller)
        self.addCleanup(window.close)
        controller.start_session(CaptureRegion(0, 0, 10, 10), "default")
        self.wait_operation(controller, "start")
        window.question_input.setPlainText("First")
        window._submit_question()
        first = context.requests[-1]
        window._cancel_answer()
        self.assertEqual(context.cancelled_questions, [first.question_id])
        controller._on_answer_event(AnswerCancelled(first.session_id, first.question_id, "", 1))

        window.question_input.setPlainText("Second")
        window._submit_question()
        second = context.requests[-1]
        controller._on_answer_event(AnswerDelta(first.session_id, first.question_id, 1, "stale"))
        controller._on_answer_event(AnswerDelta(second.session_id, second.question_id, 0, "fresh"))
        self.assertEqual(window._answer_text, "fresh")
        self.assertNotIn("stale", window.conversation.source_markdown)
        controller.stop_session()
        self.wait_operation(controller, "stop")

    def test_file_log_formatter_keeps_traceback_and_redacts_secrets(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-value-abcdefgh"}):
            try:
                raise ValueError("credential test-value-abcdefgh Bearer auth-value")
            except ValueError:
                import sys
                record = logging.LogRecord(
                    "clue", logging.ERROR, __file__, 1, "failure", (), sys.exc_info()
                )
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-value-abcdefgh"}):
            text = PrivateLogFormatter().format(record)
        self.assertIn("Traceback", text)
        self.assertIn("ValueError", text)
        self.assertNotIn("test-value-abcdefgh", text)
        self.assertNotIn("auth-value", text)

    def test_tutorial_completion_and_navigation_persist_across_windows(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "tutorial.ini")

            def local_settings(*_args):
                return QSettings(path, QSettings.Format.IniFormat)

            def guide(dialog):
                self.assertEqual(dialog.progress.maximum(), 6)
                self.assertFalse(dialog.previous.isEnabled())
                self.assertEqual(dialog.progress.value(), 1)
                size = dialog.size()
                dialog.next.click()
                self.assertEqual(dialog.progress.value(), 2)
                dialog.previous.click()
                self.assertEqual(dialog.progress.value(), 1)
                for step in range(2, 7):
                    dialog.next.click()
                    self.assertEqual(dialog.progress.value(), step)
                    self.assertEqual(dialog.step_label.text(), f"STEP {step} / 6")
                    self.assertEqual(dialog.size(), size)
                self.assertEqual(dialog.next.text(), "시작하기")
                dialog.next.click()
                return dialog.result()

            run_guide = Mock(side_effect=guide)
            with (
                patch("desktop_app.main_window.QSettings", side_effect=local_settings),
                patch.object(TutorialDialog, "exec", lambda dialog: run_guide(dialog)),
            ):
                QTimer.singleShot(0, lambda: window.findChild(
                    ClueDialog, "firstRunTutorialPrompt"
                ).findChild(QPushButton, "clueDialogPrimary").click())
                window.show_first_run_tutorial()
                self.assertEqual(local_settings().value("tutorial/version", 0, int), 2)
                second_window = MainWindow(controller)
                self.addCleanup(second_window.close)
                second_window.show_first_run_tutorial()
                run_guide.assert_called_once()

    def test_first_run_tutorial_can_be_declined(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        with patch("desktop_app.main_window.QSettings") as settings_factory:
            settings = settings_factory.return_value
            settings.value.return_value = 0

            def decline_prompt():
                window.findChild(ClueDialog, "firstRunTutorialPrompt").findChild(QPushButton, "skipTutorial").click()

            QTimer.singleShot(0, decline_prompt)
            window.show_first_run_tutorial()
            settings.setValue.assert_called_once_with("tutorial/version", 2)

    def test_tutorial_can_be_skipped_and_reopened_from_info_button(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        run_guide = Mock(side_effect=lambda guide: guide.skip.click())
        with (
            patch("desktop_app.main_window.QSettings") as settings_factory,
            patch.object(TutorialDialog, "exec", lambda dialog: run_guide(dialog)),
        ):
            settings = settings_factory.return_value
            settings.value.return_value = 0
            QTimer.singleShot(0, lambda: window.findChild(
                ClueDialog, "firstRunTutorialPrompt"
            ).findChild(QPushButton, "clueDialogPrimary").click())
            window.show_first_run_tutorial()
            settings.setValue.assert_called_once_with("tutorial/version", 2)
            settings.value.return_value = 2
            window.show_first_run_tutorial()
            run_guide.assert_called_once()
            self.app.processEvents()

            button = window.info_button
            self.assertEqual(button.toolTip(), "API 키 설정 및 사용 안내")
            self.assertFalse(button.icon().isNull())
            self.assertEqual(button.iconSize(), window.mode_button.iconSize())
            with (
                patch.object(QMessageBox, "exec") as extra_prompt,
                patch.object(ApiKeyDialog, "exec", return_value=ApiKeyDialog.SHOW_GUIDE),
            ):
                for count, show in enumerate((window.showNormal, window.showFullScreen, window._toggle_chat_only), 2):
                    show()
                    self.app.processEvents()
                    self.assertTrue(button.isVisible())
                    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                    self.assertEqual(run_guide.call_count, count)
                extra_prompt.assert_not_called()

    def test_gui_api_key_entry_is_masked_and_preserves_other_settings(self) -> None:
        from PySide6.QtWidgets import QLineEdit

        controller = default_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        self.addCleanup(controller.shutdown)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            path = Path(folder) / ".env"
            path.write_text("CLUE_MODEL=example\n", encoding="utf-8")
            shown_dialogs = []

            def enter_key(key):
                dialog = self.app.activeModalWidget()
                shown_dialogs.append((dialog.isVisible(), dialog.key_input.isHidden(), dialog.key_input.echoMode()))
                if dialog.key_input.isHidden():
                    dialog.change_button.click()
                dialog.key_input.setText(key)
                dialog.save_button.click()

            with patch("desktop_app.settings.PROJECT_ENV_FILE", path):
                for show, key in ((window.showNormal, "first-test-key"),
                                  (window.showFullScreen, "second-test-key")):
                    show()
                    self.app.processEvents()
                    QTimer.singleShot(0, lambda: enter_key(key))
                    window.info_button.click()
            self.assertEqual(shown_dialogs, [
                (True, False, QLineEdit.EchoMode.Password),
                (True, True, QLineEdit.EchoMode.Password),
            ])
            self.assertEqual(os.environ["OPENAI_API_KEY"], "second-test-key")
            self.assertIn("CLUE_MODEL=example", path.read_text(encoding="utf-8"))
            self.assertNotIn("second-test-key", window.conversation.toPlainText())

    def test_first_run_key_step_only_appears_when_key_is_needed(self) -> None:
        controller, *_ = self.make_controller()
        controller.uses_real_qa = True
        window = MainWindow(controller)
        self.addCleanup(window.close)

        def save_key(dialog):
            self.assertIs(dialog.parentWidget(), window)
            self.assertFalse(window.findChild(TutorialDialog).isVisible())
            dialog.key_input.setText("한글")
            dialog.save_button.click()
            self.assertFalse(dialog.error.isHidden())
            dialog.key_input.setText("tutorial-fixture")
            dialog.save_button.click()
            return dialog.result()

        def run_guide(dialog):
            self.assertEqual(dialog.progress.value(), 1)
            dialog.next.click()
            self.assertEqual(dialog.result(), TutorialDialog.REQUEST_API_KEY)
            return dialog.result()

        def resume_guide(dialog):
            self.assertEqual(dialog.progress.value(), 2)
            self.assertEqual(dialog.progress.maximum(), 6)
            return dialog.result()

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            guide_sessions = iter((run_guide, resume_guide))
            with (
                patch("desktop_app.settings.PROJECT_ENV_FILE", Path(folder) / ".env"),
                patch.object(TutorialDialog, "exec", lambda dialog: next(guide_sessions)(dialog)),
                patch.object(ApiKeyDialog, "exec", save_key),
            ):
                window._show_tutorial(first_run=True)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "tutorial-fixture")
            self.assertIn("tutorial-fixture", (Path(folder) / ".env").read_text(encoding="utf-8"))

            def check_saved_dialog(dialog):
                self.assertTrue(dialog.key_input.isHidden())
                self.assertEqual(dialog.key_input.text(), "")
                return dialog.result()

            with patch.object(ApiKeyDialog, "exec", check_saved_dialog):
                window._show_info()

            def check_guide(dialog):
                self.assertEqual(dialog.progress.maximum(), 6)
                return dialog.result()

            with patch.object(TutorialDialog, "exec", check_guide), patch.object(ApiKeyDialog, "exec") as popup:
                window._show_tutorial(first_run=True)
                popup.assert_not_called()

    def test_gear_shows_window_status_instead_of_api_key_settings(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.showFullScreen()

        def inspect_status(dialog):
            self.assertEqual(dialog.objectName(), "windowStatusDialog")
            rows = [label.text() for label in dialog.findChildren(QLabel)]
            self.assertTrue(any("전체 화면" in row for row in rows))
            self.assertTrue(any("캡처 대상" in row for row in rows))
            self.assertEqual(dialog.size(), TutorialDialog(window).size())
            return dialog.result()

        with patch.object(ClueDialog, "exec", inspect_status):
            window._show_window_status()

    def test_missing_key_keeps_capture_running_without_opening_key_dialog(self) -> None:
        controller, _, _, context = self.make_controller()
        controller.uses_real_qa = True
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            window = MainWindow(controller)
            window.show()
            self.addCleanup(window.close)
            self.assertTrue(window.api_key_notice.isVisible())
            self.assertTrue(window.api_key_action.isEnabled())
            controller.start_session(CaptureRegion(0, 0, 640, 480), "default")
            self.wait_operation(controller, "start")
            window.question_input.setPlainText("What is shown?")
            with patch.object(ApiKeyDialog, "exec") as dialog:
                QTest.keyClick(window.question_input, Qt.Key.Key_Return)
            dialog.assert_not_called()
            self.assertIn("API 키 설정", window.conversation.toPlainText())
            self.assertEqual(window.question_input.toPlainText(), "What is shown?")
            self.assertEqual(controller.state, SessionState.RUNNING)
            self.assertEqual(context.requests, [])
            self.assertIsNone(window._draft_id)
            controller.stop_session()
            self.wait_operation(controller, "stop")

    def test_auth_error_keeps_the_session_and_restores_question_for_retry(self) -> None:
        class KeyCheckingContext(MockContextQA):
            def ask_async(self, request):
                self.requests.append(request)
                if os.environ.get("OPENAI_API_KEY") == "replacement-fixture":
                    result = AnswerResult(request.session_id, request.question_id, "Retry succeeded.", None, (), (), 10, 20)
                else:
                    result = AnswerFailed(request.session_id, request.question_id, "llm_auth_failed",
                                          "OpenAI 인증에 실패했습니다.", 10)
                self.on_answer_event(result)

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"OPENAI_API_KEY": "invalid-fixture"}):
            controller, _, _, context = self.make_controller(context=KeyCheckingContext())
            controller.uses_real_qa = True
            window = MainWindow(controller)
            window.show()
            self.addCleanup(window.close)
            controller.start_session(CaptureRegion(0, 0, 640, 480), "default")
            self.wait_operation(controller, "start")
            session_id = controller.session.session_id
            try:
                self.assertFalse(window.api_key_notice.isVisible())
                question = "What is shown?"
                window.question_input.setPlainText(question)
                window.send_button.click()
                self.app.processEvents()
                self.assertTrue(window.api_key_notice.isVisible())
                self.assertIn("인증", window.api_key_message.text())
                self.assertEqual(window.question_input.toPlainText(), question)
                self.assertEqual(controller.state, SessionState.RUNNING)
                self.assertEqual(controller.session.session_id, session_id)
                self.assertIsNone(window._draft_id)
                def save_replacement(dialog):
                    dialog.key_input.setText("replacement-fixture")
                    dialog.save_button.click()
                    return dialog.result()

                with (
                    patch("desktop_app.settings.PROJECT_ENV_FILE", Path(folder) / ".env"),
                    patch.object(ApiKeyDialog, "exec", save_replacement),
                ):
                    window.api_key_action.click()
                self.assertFalse(window.api_key_notice.isVisible())
                self.assertEqual(len(context.requests), 1)
                window.send_button.click()
                self.app.processEvents()
                self.assertEqual([request.text for request in context.requests], [question, question])
                self.assertIn("Retry succeeded.", window.conversation.toPlainText())
            finally:
                controller.stop_session()
                self.wait_operation(controller, "stop")
                controller.shutdown()

    def test_user_bubbles_fit_content_and_reflow_with_the_viewport(self) -> None:
        view = ConversationView()
        self.addCleanup(view.close)
        view.resize(650, 480)
        view.setHtml(MainWindow._render_conversation(
            "**YOU:** 음 지금은 무슨 상황이야?\n\n**CLUE:** Short question\n\n"
            "**YOU:** " + "A longer question that can wrap. " * 12 + "\n\n**CLUE:** An answer."
        ))
        view.show()
        self.app.processEvents()

        (short_block, short), (long_block, long) = view._user_bubbles
        answer = short_block.next().begin()
        while not answer.atEnd() and "Short question" not in answer.fragment().text():
            answer += 1
        self.assertFalse(answer.atEnd())
        self.assertEqual(short.editor.font().pixelSize() + 1, answer.fragment().charFormat().font().pixelSize())
        self.assertEqual(short.editor.font().weight(), answer.fragment().charFormat().font().weight())
        self.assertEqual(short.editor.document().begin().layout().lineCount(), 1)
        self.assertLess(short.width(), long.width())
        self.assertEqual(short.geometry().right(), long.geometry().right())
        wide_width, wide_height = long.width(), long.height()

        view.resize(360, 480)
        QTest.qWait(20)
        self.assertLess(long.width(), wide_width)
        self.assertGreater(long.height(), wide_height)
        self.assertAlmostEqual(long.width() / view.viewport().width(), 0.83, places=2)
        self.assertLess(long.geometry().bottom(), view.cursorRect(QTextCursor(long_block.next())).top())
        self.assertEqual(short.editor.document().begin().layout().lineCount(), 1)

        narrow_width = long.width()
        view.showFullScreen()
        QTest.qWait(20)
        self.assertGreater(long.width(), narrow_width)
        self.assertAlmostEqual(long.width() / view.viewport().width(), 0.83, places=2)

    def test_user_bubble_drag_selection_copies_without_moving_chat(self) -> None:
        view = ConversationView()
        self.addCleanup(view.close)
        view.resize(480, 300)
        view.setHtml(MainWindow._render_conversation(
            "**YOU:** Select this question\n\n**CLUE:** " + "A long answer.\n\n" * 40
        ))
        view.show()
        self.app.processEvents()
        _, bubble = view._user_bubbles[0]
        editor = bubble.editor
        viewport = editor.viewport()
        before = bubble.geometry(), view.verticalScrollBar().value()
        start = QPoint(1, viewport.height() // 2)
        end = QPoint(viewport.width() - 1, start.y())
        QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(viewport, end)
        QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=end)
        self.assertEqual(editor.textCursor().selectedText(), "Select this question")

        QTest.keyClick(editor, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(self.app.clipboard().text(), editor.textCursor().selectedText())
        self.app.clipboard().clear()

        def copy_from_menu():
            menu = self.app.activePopupWidget()
            if menu is not None:
                copy = next((action for action in menu.actions()
                             if action.text().replace("&", "").partition("\t")[0] == "Copy"), None)
                if copy is not None:
                    copy.trigger()
                menu.close()

        QTimer.singleShot(0, copy_from_menu)
        self.app.sendEvent(viewport, QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, end, viewport.mapToGlobal(end)
        ))
        self.app.processEvents()
        self.assertEqual(self.app.clipboard().text(), editor.textCursor().selectedText())
        self.assertEqual((bubble.geometry(), view.verticalScrollBar().value()), before)

    def test_chat_gap_matches_in_both_directions_after_resize(self) -> None:
        view = ConversationView()
        self.addCleanup(view.close)
        view.resize(500, 480)
        view.show()
        view.setHtml(MainWindow._render_conversation(
            "**YOU:** First question\n\n**CLUE:** First answer\n\nAnother paragraph.\n\n"
            "**YOU:** " + "A question with several words. " * 12 + "\n\n**CLUE:** Final answer."
        ))
        for width in (500, 340):
            view.resize(width, 480)
            QTest.qWait(60)
            block, bubble = view._user_bubbles[1]
            previous = QTextCursor(block.previous())
            previous.movePosition(QTextCursor.MoveOperation.EndOfBlock)
            incoming = bubble.y() - view.cursorRect(previous).bottom() - 1
            outgoing = view.cursorRect(QTextCursor(block.next())).top() - bubble.geometry().bottom() - 1
            self.assertGreaterEqual(incoming, 18)
            self.assertAlmostEqual(incoming, outgoing, delta=1)

    def test_chat_history_survives_stop_and_marks_only_new_sessions(self) -> None:
        controller, _, _, context = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        self.addCleanup(controller.shutdown)
        window.show()
        region = CaptureRegion(0, 0, 640, 480)
        window._region_selected(region)
        QTest.mouseClick(window.start_button, Qt.MouseButton.LeftButton)
        self.wait_operation(controller, "start")
        first_id = controller.session.session_id
        window.question_input.setPlainText("First capture question")
        with patch.object(context, "ask_async", side_effect=context.requests.append):
            QTest.keyClick(window.question_input, Qt.Key.Key_Return)
        context.on_answer_event(AnswerResult(
            first_id, context.requests[-1].question_id, "First capture answer", None, (), (), 20, 50
        ))
        QTest.qWait(40)
        self.assertIn("First capture answer", window.conversation.toPlainText())
        self.assertNotIn("새로운 캡처 세션", window.conversation.toPlainText())
        controller.pause_session()
        self.wait_operation(controller, "pause")
        controller.resume_session()
        self.wait_operation(controller, "resume")
        self.assertNotIn("새로운 캡처 세션", window.conversation.toPlainText())
        controller.stop_session()
        self.wait_operation(controller, "stop")
        self.assertIn("First capture question", window.conversation.toPlainText())
        self.assertIn("First capture answer", window.conversation.toPlainText())

        window.showFullScreen()
        window._region_selected(region)
        QTest.mouseClick(window.start_button, Qt.MouseButton.LeftButton)
        self.wait_operation(controller, "start")
        second_id = controller.session.session_id
        self.assertNotEqual(first_id, second_id)
        window.question_input.setPlainText("Second capture question")
        with patch.object(context, "ask_async", side_effect=context.requests.append):
            QTest.keyClick(window.question_input, Qt.Key.Key_Return)
        request = context.requests[-1]
        self.assertEqual(request.session_id, second_id)
        self.assertEqual(request.text, "Second capture question")
        self.assertEqual(window._awaiting_question_id, request.question_id)
        window._handle_answer_event(AnswerDelta(first_id, request.question_id, 0, "stale answer"))
        chat = window.conversation.toPlainText()
        self.assertEqual(chat.count("새로운 캡처 세션"), 1)
        self.assertRegex(chat, r"새로운 캡처 세션 · \d{2}:\d{2}")
        self.assertLess(chat.index("First capture question"), chat.index("새로운 캡처 세션"))
        self.assertLess(chat.index("새로운 캡처 세션"), chat.index("Second capture question"))
        self.assertNotIn("stale answer", chat)
        window._handle_answer_event(AnswerDelta(second_id, request.question_id, 0, "Partial second answer"))
        controller.stop_session()
        self.wait_operation(controller, "stop")
        self.assertIn("Partial second answer", window.conversation.toPlainText())

    def test_long_question_grows_scrolls_and_sends_without_losing_text(self) -> None:
        controller, _, _, context = self.make_controller()
        window = MainWindow(controller)

        def close_window():
            controller.shutdown()
            window.close()
            window.deleteLater()
            self.app.sendPostedEvents(window, QEvent.Type.DeferredDelete)

        self.addCleanup(close_window)
        window.show()
        controller.start_session(CaptureRegion(0, 0, 640, 480), "default")
        self.wait_operation(controller, "start")
        editor = window.question_input
        editor.setFocus()
        initial_height = editor.height()
        prefix = "Go " + "Unbroken" * 35
        suffix = "Unbroken" * 180
        message = prefix + suffix
        editor.insertPlainText(prefix)
        QTest.qWait(20)
        self.assertGreater(editor.height(), initial_height)
        editor.insertPlainText(suffix)
        QTest.qWait(20)
        self.assertEqual(editor.height(), editor.MAX_HEIGHT)
        self.assertGreater(editor.verticalScrollBar().maximum(), 0)
        self.assertEqual(editor.horizontalScrollBar().maximum(), 0)
        self.assertTrue(editor.viewport().rect().contains(editor.cursorRect().center()))
        self.assertGreater(editor.document().begin().layout().lineAt(0).textLength(), len("Go "))

        window.showFullScreen()
        QTest.qWait(20)
        self.assertTrue(editor.viewport().rect().contains(editor.cursorRect().center()))
        window.showNormal()
        window.resize(950, 650)
        QTest.qWait(20)
        self.assertTrue(editor.viewport().rect().contains(editor.cursorRect().center()))
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QTest.qWait(30)
        self.assertEqual(context.requests[-1].text, message)
        self.assertEqual(editor.toPlainText(), "")
        self.assertEqual(editor.height(), initial_height)
        _, bubble = window.conversation._user_bubbles[0]
        self.assertEqual(bubble.editor.toPlainText(), message)
        text_layout = bubble.editor.document().begin().layout()
        self.assertGreater(text_layout.lineCount(), 1)
        first_line, second_line = text_layout.lineAt(0), text_layout.lineAt(1)
        self.assertGreater(first_line.textLength(), len("Go "))
        self.assertGreater(second_line.y() - first_line.y(), first_line.height())
        self.assertEqual(bubble.editor.verticalScrollBar().maximum(), 0)
        self.assertEqual(bubble.editor.horizontalScrollBar().maximum(), 0)
        self.assertEqual(window.conversation.horizontalScrollBar().maximum(), 0)
        end = QTextCursor(bubble.editor.document())
        end.movePosition(QTextCursor.MoveOperation.End)
        self.assertTrue(bubble.editor.viewport().rect().contains(bubble.editor.cursorRect(end).center()))
        controller.stop_session()
        self.wait_operation(controller, "stop")

    def test_splitter_drags_with_a_preview_and_restores_the_previous_ratio(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        QTest.qWait(30)
        splitter = window.splitter
        splitter.setSizes([560, 500])
        window._frame_pixmap = QPixmap(1800, 1000)
        window._frame_pixmap.fill(Qt.GlobalColor.gray)
        window.preview.set_frame(window._frame_pixmap)
        window.region_label.setText("A long window title " * 30)
        QTest.qWait(20)
        initial_width = splitter.sizes()[0]
        handle = splitter.handle(1)
        center = handle.rect().center()
        origin = handle.mapToGlobal(center)
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=center)
        QTest.mouseMove(handle, handle.mapFromGlobal(origin - QPoint(100, 0)), delay=10)
        first_width = splitter.sizes()[0]
        QTest.mouseMove(handle, handle.mapFromGlobal(origin - QPoint(200, 0)), delay=10)
        second_width = splitter.sizes()[0]
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        self.assertLess(first_width, initial_width - 50)
        self.assertLess(second_width, first_width - 50)
        self.assertTrue(window.preview.contentsRect().contains(window.preview.frame_rect()))

        for show in (window.showNormal, window.showFullScreen):
            show()
            QTest.qWait(30)
            sizes = splitter.sizes()
            expected_ratio = sizes[0] / sum(sizes)
            window._toggle_chat_only()
            self.assertFalse(window.left_panel.isVisible())
            window._toggle_chat_only()
            QTest.qWait(30)
            restored = splitter.sizes()
            self.assertAlmostEqual(restored[0] / sum(restored), expected_ratio, delta=.01)

    def test_chat_scroll_tracks_new_activity_only_when_appropriate(self) -> None:
        controller, _, _, context = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        self.addCleanup(controller.shutdown)
        window.show()
        region = CaptureRegion(0, 0, 640, 480)
        window._region_selected(region)
        controller.start_session(region, "default")
        self.wait_operation(controller, "start")
        history = "".join(
            f"\n\n**YOU:** Question {i}\n\n**CLUE:** Answer {i}. " + "More text. " * 25
            for i in range(20)
        )
        window._append_text(history)
        QTest.qWait(50)
        view = window.conversation
        scroll = view.verticalScrollBar()
        self.assertGreater(scroll.maximum(), 0)
        scroll.setValue(scroll.maximum() // 3)
        reading_position = scroll.value()

        controller.pause_session()
        self.wait_operation(controller, "pause")
        self.assertEqual(scroll.value(), reading_position)
        controller.resume_session()
        self.wait_operation(controller, "resume")
        self.assertEqual(scroll.value(), reading_position)
        controller.stop_session()
        self.wait_operation(controller, "stop")
        window._region_selected(region)
        window._show_runtime_notice("Capture status")
        QTest.qWait(50)
        self.assertEqual(scroll.value(), reading_position)

        anchor = view.cursorForPosition(QPoint(0, 0))
        anchor_y = view.cursorRect(anchor).top()
        window._toggle_chat_only()
        QTest.qWait(50)
        self.assertLess(abs(view.cursorRect(anchor).top() - anchor_y), 35)
        window._toggle_chat_only()
        QTest.qWait(50)
        self.assertLess(abs(view.cursorRect(anchor).top() - anchor_y), 35)
        window.showFullScreen()
        QTest.qWait(50)
        self.assertLess(abs(view.cursorRect(anchor).top() - anchor_y), 35)
        window.showNormal()
        QTest.qWait(50)
        self.assertLess(abs(view.cursorRect(anchor).top() - anchor_y), 35)

        controller.start_session(region, "default")
        self.wait_operation(controller, "start")
        QTest.qWait(50)
        self.assertIn("새로운 캡처 세션", view.toPlainText())
        self.assertEqual(scroll.value(), scroll.maximum())

        scroll.setValue(scroll.maximum() // 3)
        window.question_input.setPlainText("A new question")
        with patch.object(context, "ask_async", side_effect=context.requests.append):
            QTest.keyClick(window.question_input, Qt.Key.Key_Return)
        QTest.qWait(50)
        self.assertEqual(scroll.value(), scroll.maximum())
        request = context.requests[-1]
        delta = "Streaming answer text. " * 80
        scroll.setValue(scroll.maximum() // 3)
        reading_position = scroll.value()
        window._handle_answer_event(AnswerDelta(request.session_id, request.question_id, 0, delta))
        QTest.qWait(100)
        self.assertEqual(scroll.value(), reading_position)
        scroll.setValue(scroll.maximum())
        window._handle_answer_event(AnswerResult(
            request.session_id, request.question_id, delta * 2, None, (), (), 20, 50
        ))
        QTest.qWait(50)
        self.assertEqual(scroll.value(), scroll.maximum())
        controller.stop_session()
        self.wait_operation(controller, "stop")

    def test_window_renders_markdown_and_normalizes_escaped_math(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)

        window._append_text(r"\*\*굵은 글씨\*\* 와 \\(R\\), \\(R\_{ij}\\)&#x20;")
        rendered = window.conversation.toPlainText()
        self.assertIn("굵은 글씨", rendered)
        self.assertNotIn("**", rendered)
        self.assertIn("R", rendered)
        self.assertIn("R_{ij}", rendered)

    def test_drag_selector_emits_capture_region(self) -> None:
        selector = RegionSelector()
        self.addCleanup(selector.close)
        selected = []
        selector.region_selected.connect(selected.append)
        selector.show()
        QTest.qWait(20)
        start = QPoint(20, 30)
        end = QPoint(220, 130)
        expected_start = selector.mapToGlobal(start)
        QTest.mousePress(selector, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(selector, end, delay=10)
        QTest.mouseRelease(selector, Qt.MouseButton.LeftButton, pos=end)
        QTest.qWait(20)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].left, expected_start.x())
        self.assertEqual(selected[0].top, expected_start.y())
        self.assertGreater(selected[0].width, 0)
        self.assertGreater(selected[0].height, 0)

    def test_window_hides_during_area_selection_and_returns_on_cancel(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        QTest.qWait(10)
        window._choose_region()
        selector = window._selector
        self.assertIsNotNone(selector)
        self.assertFalse(window.isVisible())
        self.assertTrue(selector.isVisible())
        QTest.keyClick(selector, Qt.Key.Key_Escape)
        QTest.qWait(20)
        self.assertTrue(window.isVisible())
        self.assertIsNone(window._selector)
        self.assertEqual(window.collection_label.text(), "영역 선택 취소됨")

    def test_stop_requests_cancellation_of_active_question(self) -> None:
        class PendingContext(MockContextQA):
            def ask_async(self, request) -> None:
                self.requests.append(request)

        controller, _frame, _audio, context = self.make_controller(context=PendingContext())
        controller.start_session(CaptureRegion(0, 0, 640, 480), "default")
        self.wait_operation(controller, "start")
        question_id = controller.begin_question()
        controller.submit_question(question_id, "Question that is still running")
        controller.stop_session()
        self.wait_operation(controller, "stop")
        self.assertEqual(context.cancelled_questions, [question_id])

    def test_bounded_queue_reports_full_to_caller_without_dropping_silently(self) -> None:
        from queue import Queue
        from interface_spec.contracts import FrameDecision, FrameRecord, FrameSource, FrameType

        queue = Queue(maxsize=1)
        event = FrameRecord(
            "s", "f", 1, 1, "frames/f.jpg", FrameType.UNKNOWN,
            FrameSource.PERIODIC, "g", FrameDecision.NEW_GROUP,
        )
        self.assertTrue(enqueue_event(queue, event))
        self.assertFalse(enqueue_event(queue, event))
        self.assertEqual(queue.qsize(), 1)


if __name__ == "__main__":
    unittest.main()
