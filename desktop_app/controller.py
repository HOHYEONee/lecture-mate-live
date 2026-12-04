"""Application controller implementing the shared AppControllerAPI."""

from __future__ import annotations

import logging
from time import perf_counter
from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from PySide6.QtCore import QObject, QThreadPool, Qt, Signal, Slot

from core import SessionManager, SessionResources
from interface_spec.contracts import (
    AnswerEvent,
    AnswerCancelled,
    AnswerFailed,
    AnswerResult,
    AppControllerAPI,
    AudioProcessorAPI,
    CaptureRegion,
    ContextQAAPI,
    ErrorCallback,
    FrameProcessorAPI,
    FrameRecord,
    FrameSource,
    ModuleError,
    ModuleName,
    QuestionRequest,
    SessionState,
)

from .workers import FunctionWorker

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _QuestionDraft:
    question_id: str
    input_started_ms: int
    input_frame: FrameRecord


class DesktopController(QObject):
    """Coordinates core resources and module protocols without owning storage."""

    state_changed = Signal(object)
    busy_changed = Signal(bool)
    model_status_changed = Signal(str)
    error_raised = Signal(str)
    operation_completed = Signal(str)
    answer_event_received = Signal(object)
    _module_answer_received = Signal(object)
    _module_error_received = Signal(object)

    def __init__(
        self,
        frame_processor: FrameProcessorAPI,
        audio_processor: AudioProcessorAPI,
        context_qa: ContextQAAPI,
        session_manager: SessionManager | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.session_manager = session_manager or SessionManager()
        self.frame_processor = frame_processor
        self.audio_processor = audio_processor
        self.context_qa = context_qa
        self._session: SessionResources | None = None
        self._state = SessionState.IDLE
        self._region: CaptureRegion | None = None
        self._audio_device_id: str | None = None
        self._pending_operation: str | None = None
        self._workers: dict[str, FunctionWorker] = {}
        self._started_modules: list[str] = []
        self._question_drafts: dict[str, _QuestionDraft] = {}
        self._active_question_id: str | None = None
        self._model_preparers: tuple[Callable[[], None], ...] = ()
        self._prepare_frame: Callable[[CaptureRegion], None] | None = None
        self._preopen_audio: Callable[[], None] | None = None
        self._close_preopened_audio: Callable[[], None] | None = None
        self._model_status = "ready"
        self._start_requested_at: float | None = None
        self._closing = False
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._pool.setExpiryTimeout(-1)
        self._module_error_received.connect(
            self._on_module_error, Qt.ConnectionType.QueuedConnection
        )
        self._module_answer_received.connect(
            self._on_answer_event, Qt.ConnectionType.QueuedConnection
        )

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def session(self) -> SessionResources | None:
        return self._session

    def _set_state(self, state: SessionState) -> None:
        if state != self._state:
            self._state = state
            self.state_changed.emit(state)

    def _module_error_callback(self) -> ErrorCallback:
        return self._module_error_received.emit

    def _schedule(
        self,
        operation: str,
        function: Callable[[], object],
        *,
        queue_after_current: bool = False,
    ) -> None:
        if self._pending_operation is not None and not queue_after_current:
            raise RuntimeError(f"operation already in progress: {self._pending_operation}")
        worker = FunctionWorker(operation, function)
        self._pending_operation = operation
        self._workers[operation] = worker
        worker.signals.completed.connect(
            self._on_operation_completed, Qt.ConnectionType.QueuedConnection
        )
        worker.signals.failed.connect(
            self._on_operation_failed, Qt.ConnectionType.QueuedConnection
        )
        self.busy_changed.emit(True)
        self._pool.start(worker)

    @property
    def start_requested(self) -> bool:
        return self._start_requested_at is not None

    def prepare_models(self, *, shown_at: float | None = None) -> None:
        if self._closing or self._model_status not in ("pending", "failed"):
            return
        self._set_model_status("preparing")
        worker = FunctionWorker("prepare_models", lambda: self._prepare_models(shown_at))
        self._workers["prepare_models"] = worker
        worker.signals.completed.connect(self._models_prepared, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(self._model_preparation_failed, Qt.ConnectionType.QueuedConnection)
        self._pool.start(worker)

    def _prepare_models(self, shown_at: float | None = None) -> None:
        started = perf_counter()
        for name, prepare in zip(("frame", "whisper"), self._model_preparers):
            stage_started = perf_counter()
            log.info("model %s preparation started", name)
            prepare()
            finished = perf_counter()
            log.info("model %s preparation_ms=%.1f", name, (finished - stage_started) * 1000)
            if shown_at is not None:
                log.info("model %s window_to_ready_ms=%.1f", name, (finished - shown_at) * 1000)
        log.info("model preparation_total_ms=%.1f", (perf_counter() - started) * 1000)
        if self._preopen_audio is not None:
            self._preopen_audio()

    def _set_model_status(self, status: str) -> None:
        self._model_status = status
        self.model_status_changed.emit(status)

    def request_start(self, region: CaptureRegion, audio_device_id: str) -> None:
        if self._closing or self._state != SessionState.IDLE or self._pending_operation is not None:
            raise RuntimeError("session can only start while idle")
        if self._model_status == "ready":
            self.start_session(region, audio_device_id)
        elif not self.start_requested:
            self._region, self._audio_device_id = region, audio_device_id
            self._start_requested_at = perf_counter()
            self.prepare_models()
            self.model_status_changed.emit(self._model_status)

    @Slot(str, object)
    def _models_prepared(self, operation: str, _result: object) -> None:
        self._workers.pop(operation, None)
        requested_at = self._start_requested_at
        self._start_requested_at = None
        self._set_model_status("ready")
        if self._closing or requested_at is None or self._region is None:
            return
        log.info("recording wait_for_models_ms=%.1f", (perf_counter() - requested_at) * 1000)
        try:
            self._start_session(self._region, self._audio_device_id or "default", requested_at)
        except Exception as exc:
            log.exception("Queued recording could not start")
            self.error_raised.emit(str(exc))

    @Slot(str, str)
    def _model_preparation_failed(self, operation: str, message: str) -> None:
        self._workers.pop(operation, None)
        self._start_requested_at = None
        self._set_model_status("failed")
        self.error_raised.emit(message)

    @Slot()
    def shutdown(self) -> None:
        self._closing = True
        self._start_requested_at = None
        self._pool.start(FunctionWorker("shutdown", self._shutdown_resources))
        self._pool.waitForDone()

    def _shutdown_resources(self) -> None:
        session = self.session_manager.active_session
        if session is not None:
            try:
                self._rollback_start(session)
            except Exception:
                log.exception("Recording cleanup failed during application exit")
        if self._close_preopened_audio is not None:
            try:
                self._close_preopened_audio()
            except Exception:
                log.exception("Preopened audio cleanup failed during application exit")

    def start_session(self, region: CaptureRegion, audio_device_id: str) -> str:
        return self._start_session(region, audio_device_id, perf_counter())

    def _start_session(self, region: CaptureRegion, audio_device_id: str, requested_at: float) -> str:
        if self._closing or self._state != SessionState.IDLE or self._pending_operation is not None:
            raise RuntimeError("session can only start while idle")
        log.info("recording requested perf_s=%.6f", requested_at)
        self._region = region
        self._audio_device_id = audio_device_id
        session = self.session_manager.start_session(start_paused=self._prepare_frame is not None)
        self._session = session
        log.info("recording session=%s request_to_session_ms=%.1f", session.session_id,
                 (perf_counter() - requested_at) * 1000)
        self._started_modules = []

        def start_modules() -> None:
            callback = self._module_error_callback()
            stage_started = perf_counter()
            try:
                if self._prepare_frame is not None:
                    self._prepare_frame(region)
                    if self._model_status != "ready":
                        self._prepare_models()
                    log.info("recording model_check_ms=%.1f", (perf_counter() - stage_started) * 1000)
                stage_started = perf_counter()
                self.frame_processor.set_region(region)
                self.audio_processor.set_device(audio_device_id)
                # Start the event consumer before producers to avoid queue buildup.
                self._started_modules.append("context")
                self.context_qa.start(
                    session.session_id,
                    str(session.session_dir),
                    session.output_queue,
                    self._module_answer_received.emit,
                    callback,
                )
                log.info("recording context_start_ms=%.1f", (perf_counter() - stage_started) * 1000)
                stage_started = perf_counter()
                self._started_modules.append("frame")
                session.clock.resume()
                self.frame_processor.start(
                    session.session_id,
                    str(session.session_dir),
                    session.clock,
                    session.output_queue,
                    callback,
                )
                log.info("recording frame_start_ms=%.1f", (perf_counter() - stage_started) * 1000)
                stage_started = perf_counter()
                self._started_modules.append("audio")
                self.audio_processor.start(
                    session.session_id, session.clock, session.output_queue, callback
                )
                log.info("recording audio_start_ms=%.1f request_to_capture_workers_ms=%.1f",
                         (perf_counter() - stage_started) * 1000, (perf_counter() - requested_at) * 1000)
            except Exception:
                self._rollback_start(session)
                raise

        self._schedule("start", start_modules)
        return session.session_id

    def _rollback_start(self, session: SessionResources) -> None:
        errors: list[str] = []
        for name, module in (
            ("audio", self.audio_processor),
            ("frame", self.frame_processor),
        ):
            if name in self._started_modules:
                try:
                    module.stop()
                except Exception as exc:
                    errors.append(f"{name} stop: {exc}")
        if "context" in self._started_modules:
            try:
                self.context_qa.drain_and_stop()
            except Exception as exc:
                errors.append(f"context drain: {exc}")
        if not errors:
            self.session_manager.finish_session(session.session_id)
            self._session = None
            self._started_modules.clear()
        else:
            raise RuntimeError("start rollback failed: " + "; ".join(errors))

    def set_capture_region(self, region: CaptureRegion) -> None:
        self._region = region
        if self._state in (SessionState.RUNNING, SessionState.PAUSED):
            self.frame_processor.set_region(region)

    def clear_capture_region(self) -> None:
        if self._state != SessionState.IDLE:
            raise RuntimeError("capture region can only be cleared while idle")
        self._region = None

    def pause_session(self) -> None:
        if self._state != SessionState.RUNNING or self._session is None:
            raise RuntimeError("only a running session can be paused")
        session = self._session
        self._set_state(SessionState.PAUSING)

        def pause_modules() -> None:
            self.frame_processor.pause()
            self.audio_processor.pause()
            session.clock.pause()

        self._schedule("pause", pause_modules)

    def resume_session(self) -> None:
        if self._state != SessionState.PAUSED or self._session is None:
            raise RuntimeError("only a paused session can be resumed")
        session = self._session

        def resume_modules() -> None:
            self.frame_processor.prepare_resume()
            self.audio_processor.prepare_resume()
            session.clock.resume()
            self.frame_processor.resume()
            self.audio_processor.resume()

        self._schedule("resume", resume_modules)

    def stop_session(self) -> None:
        if self._state not in (
            SessionState.RUNNING,
            SessionState.PAUSING,
            SessionState.PAUSED,
            SessionState.ERROR,
        ):
            raise RuntimeError("session cannot stop in its current state")
        self._set_state(SessionState.STOPPING)
        session = self._session
        question_to_cancel = self._active_question_id
        if session is None:
            self._set_state(SessionState.IDLE)
            return

        def stop_and_drain() -> None:
            if question_to_cancel is not None:
                try:
                    self.context_qa.cancel_question(question_to_cancel)
                except Exception as exc:
                    self._module_error_received.emit(
                        ModuleError(
                            session_id=session.session_id,
                            module=ModuleName.CONTEXT_QA,
                            code="question_cancel_failed",
                            message=str(exc),
                            recoverable=True,
                            question_id=question_to_cancel,
                        )
                    )
            errors: list[str] = []
            for module in (self.frame_processor, self.audio_processor):
                try:
                    module.stop()
                except Exception as exc:
                    errors.append(str(exc))
            if errors:
                raise RuntimeError("capture shutdown failed: " + "; ".join(errors))
            self.context_qa.drain_and_stop()
            self.session_manager.finish_session(session.session_id)
            log.info("recording session=%s stopped", session.session_id)
            if self._preopen_audio is not None and not self._closing:
                self._preopen_audio()

        self._schedule("stop", stop_and_drain, queue_after_current=True)

    def begin_question(self) -> str:
        if self._state != SessionState.RUNNING or self._session is None:
            raise RuntimeError("questions require a running session")
        if self._active_question_id is not None:
            raise RuntimeError("a question is already active")
        question_id = uuid4().hex
        input_started_ms = self._session.clock.now_ms()
        frame = self.frame_processor.capture_now(FrameSource.QUESTION_START)
        draft = _QuestionDraft(question_id, input_started_ms, frame)
        self._question_drafts[question_id] = draft
        self._active_question_id = question_id
        return question_id

    def discard_question_draft(self, question_id: str) -> None:
        self._question_drafts.pop(question_id, None)
        if self._active_question_id == question_id:
            self._active_question_id = None

    def submit_question(self, question_id: str, text: str) -> None:
        draft = self._question_drafts.get(question_id)
        if draft is None or self._session is None or not text.strip():
            raise RuntimeError("question draft is missing or text is empty")
        if self._state != SessionState.RUNNING:
            raise RuntimeError("questions require a running session")
        if self._active_question_id != question_id:
            raise RuntimeError("question is not the active draft")
        submit_frame = self.frame_processor.capture_now(FrameSource.QUESTION_SUBMIT)
        request = QuestionRequest(
            session_id=self._session.session_id,
            question_id=question_id,
            text=text,
            input_started_ms=draft.input_started_ms,
            submitted_ms=self._session.clock.now_ms(),
            input_frame=draft.input_frame,
            submit_frame=submit_frame,
        )
        self._question_drafts.pop(question_id, None)
        self.context_qa.ask_async(request)

    def cancel_question(self, question_id: str) -> None:
        self.context_qa.cancel_question(question_id)

    @Slot(str, object)
    def _on_operation_completed(self, operation: str, _result: object) -> None:
        self._workers.pop(operation, None)
        if self._pending_operation == operation:
            self._pending_operation = None
            self.busy_changed.emit(False)
        if operation == "start" and self._state == SessionState.IDLE:
            self._set_state(SessionState.RUNNING)
        elif operation == "pause" and self._state == SessionState.PAUSING:
            self._set_state(SessionState.PAUSED)
        elif operation == "resume" and self._state == SessionState.PAUSED:
            self._set_state(SessionState.RUNNING)
        elif operation == "stop" and self._state in (
            SessionState.STOPPING,
            SessionState.ERROR,
        ):
            self._session = None
            self._started_modules.clear()
            self._question_drafts.clear()
            self._active_question_id = None
            self._set_state(SessionState.IDLE)
        self.operation_completed.emit(operation)

    @Slot(str, str)
    def _on_operation_failed(self, operation: str, message: str) -> None:
        self._workers.pop(operation, None)
        is_current = self._pending_operation == operation
        if is_current:
            self._pending_operation = None
            self.busy_changed.emit(False)
        self.error_raised.emit(f"{operation}: {message}")
        # A stop queued behind a failed pause/resume remains authoritative.
        if is_current:
            self._set_state(SessionState.ERROR)

    @Slot(object)
    def _on_module_error(self, error: ModuleError) -> None:
        log.warning("module=%s code=%s recoverable=%s", error.module.value, error.code, error.recoverable)
        self.error_raised.emit(f"{error.module.value} [{error.code}]: {error.message}")

    @Slot(object)
    def _on_answer_event(self, event: AnswerEvent) -> None:
        if isinstance(event, (AnswerResult, AnswerCancelled, AnswerFailed)):
            if event.question_id == self._active_question_id:
                self._active_question_id = None
        self.answer_event_received.emit(event)


def default_controller(parent: QObject | None = None) -> DesktopController:
    """Build the lifecycle-only controller used by tests and UI previews."""
    from .adapters import protocol_adapters

    frame, audio, context = protocol_adapters()
    return DesktopController(frame, audio, context, parent=parent)


def production_controller(parent: QObject | None = None) -> DesktopController:
    """Compose the implemented modules while keeping heavy models lazy and CPU-safe."""
    import os

    from context_qa import create_context_qa
    from frame_processing import FrameProcessor
    from frame_processing.capture import WindowsWindowCapture
    from .disabled import DisabledAudioProcessor

    classifier_mode = os.environ.get("CLUE_FRAME_CLASSIFIER", "cpu").strip().lower()
    capture_backend = WindowsWindowCapture()
    if classifier_mode == "cpu":
        # This existing component is an experimental, lower-accuracy offline fallback.
        from frame_processing.experiments.heuristic import LayoutHeuristicClassifier

        frame = FrameProcessor(classifier_factory=LayoutHeuristicClassifier, backend=capture_backend)
    elif classifier_mode == "gpu":
        frame = FrameProcessor(backend=capture_backend)
    else:
        raise ValueError("CLUE_FRAME_CLASSIFIER must be 'cpu' or 'gpu'")

    audio_enabled = os.environ.get("CLUE_ENABLE_AUDIO", "0").strip().lower() in {"1", "true", "yes"}
    if audio_enabled:
        from audio_processing import AudioProcessor
        from audio_processing.backends import FasterWhisperTranscriber

        audio_device = os.environ.get("CLUE_ASR_DEVICE", "cpu").strip().lower()
        if audio_device not in {"cpu", "cuda", "auto"}:
            raise ValueError("CLUE_ASR_DEVICE must be 'cpu', 'cuda', or 'auto'")
        transcriber = FasterWhisperTranscriber(
            model=os.environ.get("CLUE_ASR_MODEL", "large-v3-turbo"),
            device=audio_device,
        )
        audio = AudioProcessor(transcriber=transcriber)
    else:
        audio = DisabledAudioProcessor()

    reranker = None
    if os.environ.get("CLUE_USE_KO_RERANKER", "0").strip().lower() in {"1", "true", "yes"}:
        from rag.reranker import KoReranker

        reranker = KoReranker(device=os.environ.get("CLUE_RERANKER_DEVICE", "cpu"))
    fake_llm = os.environ.get("CLUE_FAKE_LLM", "1").strip().lower() not in {"0", "false", "no"}
    context = create_context_qa(fake_llm=fake_llm, rag="hybrid", reranker=reranker)
    controller = DesktopController(frame, audio, context, parent=parent)
    controller._model_preparers = (frame.prepare_model, audio.prepare_model) if audio_enabled else (frame.prepare_model,)
    controller._prepare_frame = frame.prepare_model
    if audio_enabled:
        controller._preopen_audio = audio.preopen_device
        controller._close_preopened_audio = audio.close_preopened_device
    controller._model_status = "pending"
    controller.window_capture_backend = capture_backend
    controller.audio_enabled = audio_enabled
    return controller
