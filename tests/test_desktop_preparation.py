from pathlib import Path
import os
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox

from core import SessionManager
from desktop_app.controller import production_controller
from desktop_app.main_window import MainWindow
from frame_processing.capture import WindowsWindowCapture
from frame_processing.synthetic import SyntheticCapture
from interface_spec.contracts import AnswerResult, CaptureRegion, FrameType, SessionState
from session_analyzer.analysis import analyze
from session_analyzer.reader import read_session


REGION = CaptureRegion(0, 0, 160, 120)
ENVIRONMENT = {
    "CLUE_EVALUATION_MODE": "recent_window",
    "CLUE_ENABLE_AUDIO": "1",
    "CLUE_ASR_DEVICE": "cpu",
    "CLUE_FAKE_LLM": "1",
    "CLUE_FRAME_CLASSIFIER": "cpu",
    "CLUE_USE_KO_RERANKER": "0",
}


class DesktopPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, predicate, message):
        for _ in range(300):
            self.app.processEvents()
            if predicate():
                return
            QTest.qWait(10)
        self.fail(message)

    def test_legacy_mode_setting_starts_full_and_reuses_prepared_whisper(self):
        entered, release = Event(), Event()
        model_threads = []

        def prepare():
            model_threads.append(get_ident())
            entered.set()
            if not release.wait(4):
                raise RuntimeError("test did not release model loading")

        transcriber = SimpleNamespace(
            prepare=Mock(side_effect=prepare), model_name="test-whisper",
            actual_device="cpu", actual_compute_type="int8",
        )
        stopped = Event()

        def read():
            stopped.wait(.01)

        source = SimpleNamespace(
            prepare=Mock(), start=Mock(side_effect=lambda _clock: stopped.clear()),
            stop=stopped.set, close=stopped.set, has_pending=lambda: False,
            read=read,
        )
        class SourceFactory:
            def __new__(cls):
                return source

        with (
            TemporaryDirectory() as temp,
            patch.dict(os.environ, ENVIRONMENT, clear=True),
            patch("desktop_app.controller.find_spec", return_value=None) as embedding_lookup,
            patch("desktop_app.runtime.local_whisper_model", return_value=Path("test-model")),
            patch("audio_processing.backends.FasterWhisperTranscriber", return_value=transcriber),
            patch("audio_processing.processor.WasapiLoopbackSource", SourceFactory),
            patch.object(WindowsWindowCapture, "grab", side_effect=SyntheticCapture().grab),
        ):
            controller = production_controller()
            controller.session_manager = SessionManager(temp)
            window = MainWindow(controller)
            window.show()
            answers = []
            controller.answer_event_received.connect(answers.append)
            try:
                controller.prepare_models()
                self.wait_for(entered.is_set, "Whisper was not preloaded")
                self.assertNotEqual(model_threads[0], get_ident())
                self.assertEqual(window.model_status_label.text(), "모델 준비 중…")
                embedding_lookup.assert_called_once_with("sentence_transformers")
                source.prepare.assert_not_called()
                window._region_selected(REGION)
                window.start_button.click()
                self.assertIsNone(controller.session)
                self.assertTrue(controller.start_requested)
                self.assertFalse(any(
                    combo.accessibleName() == "평가 모드" for combo in window.findChildren(QComboBox)
                ))
                release.set()
                self.wait_for(lambda: controller.state == SessionState.RUNNING, "Full did not start")
                self.assertEqual(controller.model_status, "ready")
                first_session = controller.session
                source.prepare.assert_called_once_with("default")
                self._ask_and_stop(controller, answers)
                self.assertEqual(controller.frame_processor.capture_settings["store_every_frame"], False)
                self.assertEqual(first_session.output_queue.unfinished_tasks, 0)
                transcriber.prepare.assert_called_once_with()
                window._region_selected(REGION)
                window.start_button.click()
                self.wait_for(lambda: controller.state == SessionState.RUNNING, "Full did not start")
                second_session = controller.session
                self._ask_and_stop(controller, answers)
                transcriber.prepare.assert_called_once_with()
                self.assertEqual(source.start.call_count, 2)

                for session in (first_session, second_session):
                    summary = analyze(read_session(session.session_dir))["summary"]
                    self.assertEqual(summary["evaluation_strategy"], "full")
                    self.assertEqual(summary["snapshot_start"], 1)
                    self.assertEqual(summary["snapshot_submit"], 1)
                    self.assertEqual(summary["question_count"], 1)
            finally:
                release.set()
                if controller.state in {SessionState.RUNNING, SessionState.ERROR}:
                    controller.stop_session()
                    self.wait_for(lambda: controller.state == SessionState.IDLE, "cleanup did not stop")
                window.close()
                controller.shutdown()

    def _ask_and_stop(self, controller, answers):
        answers.clear()
        question_id = controller.begin_question()
        controller.submit_question(question_id, "설명해 주세요.")
        self.wait_for(lambda: any(isinstance(event, AnswerResult) for event in answers), "no answer")
        controller.stop_session()
        self.wait_for(lambda: controller.state == SessionState.IDLE, "capture did not stop")

    def test_model_preparation_coalesces_requests_and_preloads_rag(self):
        frame_entered, release = Event(), Event()
        app_thread = get_ident()

        def prepare_frame():
            frame_entered.set()
            if not release.wait(4):
                raise RuntimeError("test did not release classifier loading")

        classify = SimpleNamespace(prepare=Mock(side_effect=prepare_frame),
                                   classify=Mock(return_value=FrameType.TEXT))
        worker_threads = []
        embedder = SimpleNamespace(prepare=Mock(side_effect=lambda: worker_threads.append(get_ident())),
                                   model_name="fake-embedding")
        reranker = SimpleNamespace(prepare=Mock(side_effect=lambda: worker_threads.append(get_ident())))
        with (
            patch.dict(os.environ, {**ENVIRONMENT, "CLUE_ENABLE_AUDIO": "0",
                                   "CLUE_USE_KO_RERANKER": "1"}, clear=True),
            patch("desktop_app.controller.find_spec", return_value=object()),
            patch("rag.embeddings.SentenceTransformerEmbedder", return_value=embedder),
            patch("rag.reranker.KoReranker", return_value=reranker),
            patch("frame_processing.experiments.heuristic.LayoutHeuristicClassifier",
                  return_value=classify) as classifier_factory,
        ):
            controller = production_controller()
            self.addCleanup(controller.shutdown)
            controller.prepare_models()
            try:
                self.wait_for(frame_entered.is_set, "Full did not load classifier")
                controller.prepare_models()
                embedder.prepare.assert_not_called()
                reranker.prepare.assert_not_called()
            finally:
                release.set()
            self.wait_for(lambda: controller.model_status == "ready", "Full did not prepare")
            controller.prepare_models()
            classifier_factory.assert_called_once()
            self.assertIsNone(controller.session)
            embedder.prepare.assert_called_once_with()
            reranker.prepare.assert_called_once_with()
            self.assertEqual(len(worker_threads), 2)
            self.assertTrue(all(worker != app_thread for worker in worker_threads))
            classify.classify.assert_not_called()

    def test_service_gpu_audio_failure_blocks_capture_without_loading_cpu(self):
        gpu = Mock()
        gpu.prepare_model.side_effect = OSError("device unavailable")
        cpu = Mock()
        options = Mock(return_value=iter(((gpu, "GPU"), (cpu, "CPU"))))
        with (
            patch.dict(os.environ, {**ENVIRONMENT, "CLUE_ASR_DEVICE": "auto"}, clear=True),
            patch("desktop_app.runtime.automatic_audio_options", options),
        ):
            controller = production_controller()
            controller.prepare_models()
            self.addCleanup(controller.shutdown)
            self.wait_for(lambda: controller.model_status == "failed", "GPU failure was not surfaced")
            self.assertIsNone(controller.session)
        gpu.prepare_model.assert_called_once()
        cpu.prepare_model.assert_not_called()
        gpu.start.assert_not_called()
        cpu.start.assert_not_called()
        self.assertIsNone(controller._prepared_audio)
        self.assertFalse(options.call_args.kwargs["allow_cpu"])
