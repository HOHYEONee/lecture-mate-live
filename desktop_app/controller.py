"""Application controller implementing the shared AppControllerAPI."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.util import find_spec
from itertools import chain
import logging
import os
from time import perf_counter
from typing import TYPE_CHECKING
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

if TYPE_CHECKING:
    from audio_processing import AudioProcessor


log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _QuestionDraft:
    question_id: str
    input_started_ms: int
    input_frame: FrameRecord | None


class DesktopController(QObject):
    """Coordinates core resources and module protocols without owning storage."""

    state_changed = Signal(object)
    busy_changed = Signal(bool)
    model_status_changed = Signal(str)
    error_raised = Signal(str)
    runtime_notice = Signal(str)
    frame_capture_status_changed = Signal(str)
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
        self._automatic_audio_options: Callable[[], Iterator[tuple[AudioProcessor, str]]] | None = None
        self.startup_notices: tuple[str, ...] = ()
        self.uses_real_qa = False
        self._pending_operation: str | None = None
        self._workers: dict[str, FunctionWorker] = {}
        self._started_modules: list[str] = []
        self._question_drafts: dict[str, _QuestionDraft] = {}
        self._active_question_id: str | None = None
        self._prepared_audio: tuple[AudioProcessor, str] | None = None
        self._remaining_audio_options: Iterator[tuple[AudioProcessor, str]] | None = None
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

    @property
    def needs_openai_api_key(self) -> bool:
        return self.uses_real_qa and not os.environ.get("OPENAI_API_KEY", "").strip()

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

    def _prepare_automatic_audio(self) -> None:
        if self._prepared_audio is None:
            self._remaining_audio_options = self._automatic_audio_options()
            for processor, description in self._remaining_audio_options:
                try:
                    processor.prepare_model()
                except Exception as exc:
                    log.warning("%s model preparation failed: %s", description, exc)
                    self.runtime_notice.emit(f"{description} 모델 준비 실패 · {exc}")
                    continue
                self._prepared_audio = processor, description
                break

    def _reopen_automatic_audio(self) -> None:
        if self._prepared_audio is not None:
            self._prepared_audio[0].preopen_device()

    def _close_automatic_audio(self) -> None:
        if self._prepared_audio is not None:
            self._prepared_audio[0].close_preopened_device()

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
                if self._automatic_audio_options is None:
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
                self._start_audio(session, audio_device_id, callback)
                log.info("recording audio_start_ms=%.1f request_to_capture_workers_ms=%.1f",
                         (perf_counter() - stage_started) * 1000, (perf_counter() - requested_at) * 1000)
            except Exception:
                self._rollback_start(session)
                raise

        self._schedule("start", start_modules)
        return session.session_id

    def _start_audio(self, session: SessionResources, device_id: str, callback: ErrorCallback) -> None:
        args = (session.session_id, session.clock, session.output_queue, callback)
        if self._automatic_audio_options is None:
            self.audio_processor.start(*args)
            return

        from .disabled import DisabledAudioProcessor

        prepared = self._prepared_audio
        options = self._remaining_audio_options
        self._prepared_audio = None
        self._remaining_audio_options = None
        if options is None:
            options = self._automatic_audio_options()

        for processor, description in chain(() if prepared is None else (prepared,), options):
            self.audio_processor = processor
            processor.set_device(device_id)
            try:
                processor.start(*args)
            except Exception as exc:
                processor.stop()
                if any(error.code == "AUDIO_CLOSE_FAILED" for error in processor.errors):
                    raise
                log.warning("%s 시작 실패: %s", description, exc)
                self.runtime_notice.emit(f"{description} 시작 실패 · {exc}")
                if processor.start_failure_stage == "capture":
                    break
            else:
                self._prepared_audio = processor, description
                self._remaining_audio_options = options
                self.runtime_notice.emit(description)
                return

        self.audio_processor = DisabledAudioProcessor()
        self.audio_processor.set_device(device_id)
        self.audio_processor.start(*args)
        self.runtime_notice.emit("음성 입력을 사용할 수 없어 화면 기반 질의응답으로 진행합니다.")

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
        if error.module == ModuleName.FRAME:
            if error.code in {"CAPTURE_WAITING", "CAPTURE_RESUMED"}:
                if self._session is not None and error.session_id == self._session.session_id:
                    self.frame_capture_status_changed.emit(error.code)
                return
            if (error.code == "CAPTURE_FAILED" and self._session is not None
                    and error.session_id == self._session.session_id):
                self.frame_capture_status_changed.emit(error.code)
        log.warning("module=%s code=%s recoverable=%s", error.module.value, error.code, error.recoverable)
        self.error_raised.emit(f"{error.module.value} [{error.code}]: {error.message}")
        if error.code == "ASR_BACKLOG":
            self.runtime_notice.emit("전사 속도가 수집을 따라가지 못해 음성 수집이 중단됐습니다. 화면 기반 질의응답은 계속 가능합니다.")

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
    """Compose the implemented modules while keeping heavy models lazy."""
    from context_qa import create_context_qa
    from frame_processing import FrameProcessor
    from frame_processing.capture import WindowsWindowCapture
    from .disabled import DisabledAudioProcessor
    from .runtime import AutoFrameClassifier, CPU_WHISPER, GPU_WHISPER, automatic_audio_options

    classifier_mode = os.environ.get("CLUE_FRAME_CLASSIFIER", "auto").strip().lower()
    capture_backend = WindowsWindowCapture()
    if classifier_mode == "cpu":
        from frame_processing.experiments.heuristic import LayoutHeuristicClassifier

        classifier_factory = LayoutHeuristicClassifier
    elif classifier_mode in {"auto", "gpu"}:
        def classifier_factory():
            return AutoFrameClassifier(controller.runtime_notice.emit, require_gpu=classifier_mode == "gpu")
    else:
        raise ValueError("CLUE_FRAME_CLASSIFIER must be 'auto', 'cpu', or 'gpu'")
    frame = FrameProcessor(classifier_factory=classifier_factory, backend=capture_backend)

    audio_enabled = os.environ.get("CLUE_ENABLE_AUDIO", "1").strip().lower() in {"1", "true", "yes"}
    audio_device = os.environ.get("CLUE_ASR_DEVICE", "auto").strip().lower()
    audio_model = os.environ.get("CLUE_ASR_MODEL") or (CPU_WHISPER if audio_device == "cpu" else GPU_WHISPER)
    if audio_enabled and audio_device not in {"cpu", "cuda", "auto"}:
        raise ValueError("CLUE_ASR_DEVICE must be 'cpu', 'cuda', or 'auto'")
    if audio_enabled and audio_device != "auto":
        from audio_processing import AudioProcessor
        from audio_processing.backends import FasterWhisperTranscriber
        from .runtime import local_whisper_model

        try:
            model = str(local_whisper_model(audio_model))
        except FileNotFoundError:
            model = audio_model
        transcriber = FasterWhisperTranscriber(
            model=model, device=audio_device, project_cuda_only=True,
        )
        audio = AudioProcessor(transcriber=transcriber)
    else:
        audio = DisabledAudioProcessor()

    reranker = None
    if os.environ.get("CLUE_USE_KO_RERANKER", "0").strip().lower() in {"1", "true", "yes"}:
        from rag.reranker import KoReranker

        reranker = KoReranker(device=os.environ.get("CLUE_RERANKER_DEVICE", "cpu"))
    key_configured = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    fake_llm = os.environ.get("CLUE_FAKE_LLM", "0").strip().lower() in {"1", "true", "yes"}
    embedder = None
    if find_spec("sentence_transformers") is not None:
        from rag.embeddings import DEFAULT_EMBEDDING_REVISION, SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(local_files_only=True, revision=DEFAULT_EMBEDDING_REVISION)
    context = create_context_qa(fake_llm=fake_llm, rag="hybrid", reranker=reranker, embedder=embedder)
    controller = DesktopController(frame, audio, context, parent=parent)
    controller._model_preparers = (frame.prepare_model,)
    controller._prepare_frame = frame.prepare_model
    controller._model_status = "pending"
    controller.uses_real_qa = not fake_llm
    if audio_enabled and audio_device == "auto":
        controller._automatic_audio_options = lambda: automatic_audio_options(
            audio_model, controller.runtime_notice.emit,
        )
        controller._model_preparers += (controller._prepare_automatic_audio,)
        controller._preopen_audio = controller._reopen_automatic_audio
        controller._close_preopened_audio = controller._close_automatic_audio
    elif audio_enabled:
        controller._model_preparers += (audio.prepare_model,)
        controller._preopen_audio = audio.preopen_device
        controller._close_preopened_audio = audio.close_preopened_device
    if fake_llm:
        controller.startup_notices = ("개발용 테스트 답변 모드입니다.",)
    elif not key_configured:
        controller.startup_notices = ("실제 질의응답을 사용하려면 로컬 .env에 OPENAI_API_KEY를 설정하세요.",)
    if not audio_enabled:
        controller.startup_notices += ("음성 수집이 꺼져 있습니다. 화면 기반 질의응답을 사용할 수 있습니다.",)
    controller.window_capture_backend = capture_backend
    controller.audio_enabled = audio_enabled
    return controller
