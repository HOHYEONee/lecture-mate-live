"""Contract and lifecycle checks for the initial desktop integration."""

from __future__ import annotations

import logging
import tempfile
import unittest
from inspect import signature
from pathlib import Path
from threading import Event, Timer
from unittest.mock import Mock, patch
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QPoint, QRect, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from core import SessionManager
from desktop_app.adapters import (
    MockAudioProcessor,
    MockContextQA,
    MockFrameProcessor,
    enqueue_event,
    protocol_adapters,
)
from desktop_app.controller import DesktopController
from desktop_app.controller import default_controller
from desktop_app.main import PrivateLogFormatter, load_project_environment
from desktop_app.main_window import MainWindow
from desktop_app.region_selector import RegionSelector
from interface_spec.contracts import (
    AnswerCancelled,
    AnswerDelta,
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
        controller._model_preparers = (controller._prepare_automatic_audio,)
        controller._preopen_audio = controller._reopen_automatic_audio
        controller._close_preopened_audio = controller._close_automatic_audio

        controller._prepare_models()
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
        controller._model_preparers = (lambda: ready.wait(3),)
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
        controller._model_preparers = (prepare,)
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
        self.assertEqual(window.conversation.toPlainText(), "")
        self.assertEqual(window.elapsed_label.text(), "00:00:00")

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
        window.question_input.setText("First")
        window._submit_question()
        first = context.requests[-1]
        window._cancel_answer()
        self.assertEqual(context.cancelled_questions, [first.question_id])
        controller._on_answer_event(AnswerCancelled(first.session_id, first.question_id, "", 1))

        window.question_input.setText("Second")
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

    def test_tutorial_navigation_highlight_and_first_run_preference(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        with patch("desktop_app.main_window.QSettings") as settings_factory:
            settings = settings_factory.return_value
            settings.value.return_value = 1

            def accept_prompt():
                window.findChild(QMessageBox, "firstRunTutorialPrompt").defaultButton().click()

            QTimer.singleShot(0, accept_prompt)
            window.show_first_run_tutorial()
            settings.setValue.assert_called_once_with("tutorial/version", 2)
            panel = window._tutorial_panel
            buttons = {button.text(): button for button in panel.findChildren(QPushButton)}
            self.assertIs(window._tutorial_target, window.region_button_top)
            buttons["다음"].click()
            self.assertIs(window._tutorial_target, window.session_button)
            window.resize(1000, 650)
            buttons["이전"].click()
            self.assertIs(window._tutorial_target, window.region_button_top)
            buttons["건너뛰기"].click()
            self.assertIsNone(window._tutorial_target)
            settings.value.return_value = 2
            window.show_first_run_tutorial()
            self.assertIsNone(window._tutorial_panel)
            window._show_tutorial()
            self.assertIsNotNone(window._tutorial_panel)

    def test_first_run_tutorial_can_be_declined(self) -> None:
        controller, *_ = self.make_controller()
        window = MainWindow(controller)
        self.addCleanup(window.close)
        window.show()
        with patch("desktop_app.main_window.QSettings") as settings_factory:
            settings = settings_factory.return_value
            settings.value.return_value = 0

            def decline_prompt():
                window.findChild(QMessageBox, "firstRunTutorialPrompt").escapeButton().click()

            QTimer.singleShot(0, decline_prompt)
            window.show_first_run_tutorial()
            self.assertIsNone(window._tutorial_panel)
            settings.setValue.assert_called_once_with("tutorial/version", 2)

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
