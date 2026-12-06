"""Application controller implementing the shared AppControllerAPI."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from importlib.util import find_spec
import logging
import os
from typing import TYPE_CHECKING
from uuid import uuid4

from PySide6.QtCore import QObject, QThreadPool, Qt, Signal, Slot

from core import SessionManager, SessionResources
from context_qa.recent_window import MODE as RECENT_WINDOW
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
    from frame_processing import FrameProcessor


log = logging.getLogger(__name__)
EVALUATION_MODES = {"full": "CLUE Full", RECENT_WINDOW: "Recent-window"}


@dataclass(eq=False)
class _ModeModules:
    frame: FrameProcessor
    context: ContextQAAPI
    rag_models: tuple[tuple[str, Callable[[], None]], ...] = ()
    prepared: bool = False


@dataclass(frozen=True, slots=True)
class _QuestionDraft:
    question_id: str
    input_started_ms: int
    input_frame: FrameRecord | None


class DesktopController(QObject):
    """Coordinates core resources and module protocols without owning storage."""

    state_changed = Signal(object)
    busy_changed = Signal(bool)
    error_raised = Signal(str)
    runtime_notice = Signal(str)
    operation_completed = Signal(str)
    evaluation_mode_changed = Signal(str)
    model_status_changed = Signal(str)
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
        *,
        evaluation_mode: str = "full",
    ) -> None:
        super().__init__(parent)
        self.session_manager = session_manager or SessionManager()
        self.frame_processor = frame_processor
        self.audio_processor = audio_processor
        self.context_qa = context_qa
        self._evaluation_mode = evaluation_mode
        self._mode_factory: Callable[[str], _ModeModules] | None = None
        self._mode_modules: _ModeModules | None = None
        self._preparing_modules: _ModeModules | None = None
        self._model_status = "ready"
        self._closing = False
        self._session: SessionResources | None = None
        self._state = SessionState.IDLE
        self._region: CaptureRegion | None = None
        self._audio_device_id: str | None = None
        self._automatic_audio_options: Callable[[], Iterator[tuple[AudioProcessor, str]]] | None = None
        self._prepared_audio: tuple[AudioProcessor, str] | None = None
        self._audio_model_checked = False
        self.startup_notices: tuple[str, ...] = ()
        self.uses_real_qa = False
        self._pending_operation: str | None = None
        self._workers: dict[str, FunctionWorker] = {}
        self._started_modules: list[str] = []
        self._question_drafts: dict[str, _QuestionDraft] = {}
        self._active_question_id: str | None = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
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
    def evaluation_mode(self) -> str:
        return self._evaluation_mode

    @property
    def can_select_evaluation_mode(self) -> bool:
        return (not self._closing and self._mode_factory is not None
                and self._state == SessionState.IDLE and self._pending_operation is None)

    @property
    def supports_evaluation_modes(self) -> bool:
        return self._mode_factory is not None

    @property
    def model_status(self) -> str:
        return self._model_status

    def set_evaluation_mode(self, mode: str) -> None:
        if mode not in EVALUATION_MODES:
            raise ValueError(f"unknown evaluation mode: {mode}")
        if not self.can_select_evaluation_mode:
            raise RuntimeError("녹화가 끝난 뒤 평가 모드를 변경할 수 있습니다.")
        if self._evaluation_mode != mode:
            self._apply_mode(mode, self._mode_factory(mode))
        self.prepare_models()

    def _apply_mode(self, mode: str, modules: _ModeModules) -> None:
        self._evaluation_mode = mode
        self._mode_modules = modules
        self.frame_processor, self.context_qa = modules.frame, modules.context
        self.evaluation_mode_changed.emit(mode)
        self._set_model_status("preparing" if self._preparing_modules is not None else "pending")

    def _set_model_status(self, status: str) -> None:
        if self._model_status != status:
            self._model_status = status
            self.model_status_changed.emit(status)

    @Slot()
    def prepare_models(self) -> None:
        modules = self._mode_modules
        if (self._closing or modules is None or self._preparing_modules is not None or modules.prepared
                or self._state != SessionState.IDLE or self._pending_operation is not None):
            return
        self._preparing_modules = modules
        worker = FunctionWorker("prepare_models", lambda: self._prepare_mode_models(modules))
        self._workers["prepare_models"] = worker
        worker.signals.completed.connect(self._on_models_prepared, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(self._on_model_preparation_failed, Qt.ConnectionType.QueuedConnection)
        self._set_model_status("preparing")
        self._pool.start(worker)

    def _prepare_mode_models(self, modules: _ModeModules) -> None:
        if self._closing or modules.prepared or modules is not self._mode_modules:
            return
        modules.frame.prepare_model()
        if self._closing or modules is not self._mode_modules:
            return
        self._prepare_audio_model()
        for name, prepare in modules.rag_models:
            if self._closing or modules is not self._mode_modules:
                return
            try:
                prepare()
            except Exception as exc:
                log.warning("%s model preparation failed: %s", name, exc)
                self.runtime_notice.emit(f"{name} 모델 준비 실패 · {exc}")
        modules.prepared = True

    def finish_background_work(self) -> None:
        self._closing = True
        self._pool.waitForDone()

    @Slot(str, object)
    def _on_models_prepared(self, _operation: str, _result: object) -> None:
        self._finish_model_preparation()

    @Slot(str, str)
    def _on_model_preparation_failed(self, _operation: str, message: str) -> None:
        self._finish_model_preparation(message)

    def _finish_model_preparation(self, error: str | None = None) -> None:
        modules = self._preparing_modules
        self._preparing_modules = None
        self._workers.pop("prepare_models", None)
        if modules is not self._mode_modules:
            self.prepare_models()
        elif modules.prepared:
            self._set_model_status("ready")
        elif error is not None:
            self._set_model_status("failed")
            self.error_raised.emit(f"모델 준비 실패: {error}")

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

    def start_session(self, region: CaptureRegion, audio_device_id: str) -> str:
        if self._state != SessionState.IDLE or self._pending_operation is not None:
            raise RuntimeError("session can only start while idle")
        self._region = region
        self._audio_device_id = audio_device_id
        modules = self._mode_modules
        session = (self.session_manager.start_session(start_paused=True) if modules is not None
                   else self.session_manager.start_session())
        self._session = session
        self._started_modules = []

        def start_modules() -> None:
            callback = self._module_error_callback()
            try:
                if modules is not None:
                    self._prepare_mode_models(modules)
                    if self._closing:
                        self._rollback_start(session)
                        return
                    modules.frame.prepare_model(region)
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
                if modules is not None:
                    session.clock.resume()
                self._started_modules.append("frame")
                self.frame_processor.start(
                    session.session_id,
                    str(session.session_dir),
                    session.clock,
                    session.output_queue,
                    callback,
                )
                self._started_modules.append("audio")
                self._start_audio(session, audio_device_id, callback)
                record_settings = getattr(self.context_qa, "record_capture_settings", None)
                if record_settings is not None:
                    audio = getattr(self.audio_processor, "capture_settings", None)
                    record_settings(
                        capture=getattr(self.frame_processor, "capture_settings", None),
                        capture_regions=[{"at_ms": 0, **asdict(region)}],
                        audio=audio or {"enabled": False, "device_id": audio_device_id},
                    )
                log.info("CLUE session %s evaluation strategy: %s", session.session_id, self._evaluation_mode)
                self.runtime_notice.emit(f"평가 전략 · {EVALUATION_MODES[self._evaluation_mode]}")
            except Exception:
                self._rollback_start(session)
                raise

        self._schedule("start", start_modules)
        if modules is not None and not modules.prepared:
            self._set_model_status("preparing")
        return session.session_id

    def _prepare_audio_model(self) -> None:
        if self._audio_model_checked:
            return
        if self._automatic_audio_options is None:
            prepare = getattr(self.audio_processor, "prepare_model", None)
            if prepare is not None:
                self.runtime_notice.emit("Whisper 가중치를 준비하는 중입니다.")
                prepare()
            self._audio_model_checked = True
            return

        for processor, description in self._automatic_audio_options():
            try:
                processor.prepare_model()
            except Exception as exc:
                log.warning("%s 모델 준비 실패: %s", description, exc)
                self.runtime_notice.emit(f"{description} 모델 준비 실패 · {exc}")
            else:
                self._prepared_audio = processor, description
                self.runtime_notice.emit(description)
                break
        self._audio_model_checked = True

    def _start_audio(self, session: SessionResources, device_id: str, callback: ErrorCallback) -> None:
        args = (session.session_id, session.clock, session.output_queue, callback)
        if self._automatic_audio_options is None:
            self.audio_processor.start(*args)
            return

        from .disabled import DisabledAudioProcessor

        if self._prepared_audio is not None:
            processor, description = self._prepared_audio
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
            else:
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
        if self._state in (SessionState.RUNNING, SessionState.PAUSED):
            self.frame_processor.set_region(region)
            record_settings = getattr(self.context_qa, "record_capture_settings", None)
            if record_settings is not None and self._session is not None:
                record_settings(capture_region_change={"at_ms": self._session.clock.now_ms(), **asdict(region)})
        self._region = region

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

        self._schedule("stop", stop_and_drain, queue_after_current=True)

    def begin_question(self) -> str:
        if self._state != SessionState.RUNNING or self._session is None:
            raise RuntimeError("questions require a running session")
        if self._active_question_id is not None:
            raise RuntimeError("a question is already active")
        question_id = uuid4().hex
        input_started_ms = self._session.clock.now_ms()
        frame = None
        if self._evaluation_mode != RECENT_WINDOW:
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
        recent_window = self._evaluation_mode == RECENT_WINDOW
        boundary = self.context_qa.recent_window_submission() if recent_window else nullcontext()
        with boundary:
            submitted_ns = None
            submit_frame = None
            if recent_window:
                submitted_ns = self._session.clock.now_ns()
                submitted_ms = submitted_ns // 1_000_000
            else:
                submit_frame = self.frame_processor.capture_now(FrameSource.QUESTION_SUBMIT)
                submitted_ms = self._session.clock.now_ms()
            request = QuestionRequest(
                session_id=self._session.session_id,
                question_id=question_id,
                text=text,
                input_started_ms=draft.input_started_ms,
                submitted_ms=submitted_ms,
                input_frame=draft.input_frame,
                submit_frame=submit_frame,
                submitted_ns=submitted_ns,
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
            self._set_model_status("ready")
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
            if operation == "start" and self._mode_modules is not None and not self._mode_modules.prepared:
                self._set_model_status("failed")
            self._set_state(SessionState.ERROR)

    @Slot(object)
    def _on_module_error(self, error: ModuleError) -> None:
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
    """Compose session modules and defer model loading until the window is shown."""
    from context_qa import create_context_qa
    from frame_processing import FrameProcessor
    from frame_processing.capture import WindowsWindowCapture
    from .disabled import DisabledAudioProcessor
    from .runtime import AutoFrameClassifier, CPU_WHISPER, GPU_WHISPER, automatic_audio_options

    evaluation_mode = os.environ.get("CLUE_EVALUATION_MODE", "full").strip().lower()
    if evaluation_mode not in EVALUATION_MODES:
        raise ValueError("CLUE_EVALUATION_MODE must be 'full' or 'recent_window'")
    classifier_mode = os.environ.get("CLUE_FRAME_CLASSIFIER", "auto").strip().lower()
    capture_backend = WindowsWindowCapture()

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

    key_configured = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    fake_llm = os.environ.get("CLUE_FAKE_LLM", "0").strip().lower() in {"1", "true", "yes"}
    use_reranker = os.environ.get("CLUE_USE_KO_RERANKER", "0").strip().lower() in {"1", "true", "yes"}
    reranker_device = os.environ.get("CLUE_RERANKER_DEVICE", "cpu")

    def make_mode(mode: str) -> _ModeModules:
        recent_window = mode == RECENT_WINDOW
        classifier_factory = None
        if not recent_window:
            if classifier_mode == "cpu":
                from frame_processing.experiments.heuristic import LayoutHeuristicClassifier

                classifier_factory = LayoutHeuristicClassifier
            elif classifier_mode in {"auto", "gpu"}:
                def classifier_factory():
                    return AutoFrameClassifier(
                        controller.runtime_notice.emit, require_gpu=classifier_mode == "gpu",
                    )
            else:
                raise ValueError("CLUE_FRAME_CLASSIFIER must be 'auto', 'cpu', or 'gpu'")

        frame = FrameProcessor(classifier_factory=classifier_factory, backend=capture_backend,
                               store_every_frame=recent_window)
        embedder, reranker = None, None
        rag_models = []
        if not recent_window and find_spec("sentence_transformers") is not None:
            from rag.embeddings import DEFAULT_EMBEDDING_REVISION, SentenceTransformerEmbedder

            embedder = SentenceTransformerEmbedder(local_files_only=True, revision=DEFAULT_EMBEDDING_REVISION)
            rag_models.append(("RAG 임베딩", embedder.prepare))
        if not recent_window and use_reranker:
            from rag.reranker import KoReranker

            reranker = KoReranker(device=reranker_device)
            rag_models.append(("RAG 재정렬", reranker.prepare))
        context = create_context_qa(
            fake_llm=fake_llm, rag="none" if recent_window else "hybrid", strategy=mode,
            reranker=reranker, embedder=embedder,
            wait_for_capture=frame.wait_for_periodic_delivery if recent_window else None,
        )
        return _ModeModules(frame, context, tuple(rag_models))

    modules = make_mode(evaluation_mode)
    controller = DesktopController(modules.frame, audio, modules.context, parent=parent, evaluation_mode=evaluation_mode)
    controller._mode_factory = make_mode
    controller._apply_mode(evaluation_mode, modules)
    controller.uses_real_qa = not fake_llm
    if audio_enabled and audio_device == "auto":
        controller._automatic_audio_options = lambda: automatic_audio_options(
            audio_model, controller.runtime_notice.emit,
        )
    if fake_llm:
        controller.startup_notices = ("개발용 테스트 답변 모드입니다.",)
    elif not key_configured:
        controller.startup_notices = ("실제 질의응답을 사용하려면 설정에서 OpenAI API 키를 입력하세요.",)
    if not audio_enabled:
        controller.startup_notices += ("음성 수집이 꺼져 있습니다. 화면 기반 질의응답을 사용할 수 있습니다.",)
    controller.window_capture_backend = capture_backend
    controller.audio_enabled = audio_enabled
    return controller
