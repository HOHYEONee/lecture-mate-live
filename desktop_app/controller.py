"""Application controller implementing the shared AppControllerAPI."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from importlib.util import find_spec
from itertools import chain
import logging
import os
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

from PySide6.QtCore import QObject, Qt, Signal, Slot

from core import SessionManager, SessionResources
from context_qa.llm import openai_api_key_error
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
    prepared_stages: set[str] = field(default_factory=set)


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
    model_stage_changed = Signal(str, str)
    error_raised = Signal(str)
    module_error = Signal(object)
    runtime_notice = Signal(str)
    frame_capture_status_changed = Signal(str)
    operation_completed = Signal(str)
    evaluation_mode_changed = Signal(str)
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
        model_region: CaptureRegion | None = None,
        require_local_rag: bool = False,
    ) -> None:
        super().__init__(parent)
        self.session_manager = session_manager or SessionManager()
        self.frame_processor = frame_processor
        self.audio_processor = audio_processor
        self.audio_enabled = True
        self.context_qa = context_qa
        self._evaluation_mode = evaluation_mode
        self._mode_factory: Callable[[str], _ModeModules] | None = None
        self._mode_modules: _ModeModules | None = None
        self._preparing_modules: _ModeModules | None = None
        self._cancel_model_preparation = False
        self._model_status = "ready"
        self._model_region = model_region
        self._require_local_rag = require_local_rag
        self._closing = False
        self._session: SessionResources | None = None
        self._state = SessionState.IDLE
        self._region: CaptureRegion | None = None
        self._audio_device_id: str | None = None
        self._automatic_audio_options: Callable[[], Iterator[tuple[AudioProcessor, str]]] | None = None
        self._prepared_audio: tuple[AudioProcessor, str] | None = None
        self._audio_model_checked = False
        self._require_gpu_audio = False
        self._shown_at: float | None = None
        self._fatal_runtime_error: str | None = None
        self.startup_notices: tuple[str, ...] = ()
        self.uses_real_qa = False
        self._pending_operation: str | None = None
        self._workers: dict[str, FunctionWorker] = {}
        self._started_modules: list[str] = []
        self._question_drafts: dict[str, _QuestionDraft] = {}
        self._active_question_id: str | None = None
        self._start_requested_at: float | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clue-control")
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
                and self._state == SessionState.IDLE and self._pending_operation is None
                and not self.start_requested and not self._fatal_runtime_error)

    @property
    def supports_evaluation_modes(self) -> bool:
        return self._mode_factory is not None

    @property
    def model_status(self) -> str:
        return self._model_status

    @property
    def model_stages(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self._preparation_stages(self._mode_modules)) if self._mode_modules else ()

    @property
    def can_retry_models(self) -> bool:
        return not self._closing and not self._fatal_runtime_error and self._state == SessionState.IDLE

    def set_evaluation_mode(self, mode: str) -> None:
        if mode not in EVALUATION_MODES:
            raise ValueError(f"unknown evaluation mode: {mode}")
        if not self.can_select_evaluation_mode:
            raise RuntimeError("녹화가 끝난 뒤 평가 모드를 변경할 수 있습니다.")
        if self._evaluation_mode != mode:
            self._apply_mode(mode, self._mode_factory(mode))
        self.prepare_models()

    def _apply_mode(self, mode: str, modules: _ModeModules) -> None:
        previous = self._mode_modules
        self._evaluation_mode = mode
        self._mode_modules = modules
        self.frame_processor, self.context_qa = modules.frame, modules.context
        if previous is not None:
            self._pool.submit(self._release_frame, previous)
        self.evaluation_mode_changed.emit(mode)
        self._set_model_status("preparing" if self._preparing_modules is not None else "pending")

    @staticmethod
    def _release_frame(modules: _ModeModules) -> None:
        try:
            modules.frame.release_model()
        except Exception:
            log.exception("Frame model cleanup failed")

    def _set_model_status(self, status: str) -> None:
        if self._model_status != status:
            self._model_status = status
            self.model_status_changed.emit(status)

    def prepare_models(self, *, shown_at: float | None = None) -> None:
        if shown_at is not None:
            self._shown_at = shown_at
        modules = self._mode_modules
        if (self._closing or self._fatal_runtime_error or modules is None
                or self._preparing_modules is not None or modules.prepared
                or self._state != SessionState.IDLE or self._pending_operation is not None):
            return
        self._preparing_modules = modules
        self._cancel_model_preparation = False
        worker = FunctionWorker("prepare_models", lambda: self._prepare_mode_models(modules))
        self._workers["prepare_models"] = worker
        worker.signals.completed.connect(self._on_models_prepared, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(self._on_model_preparation_failed, Qt.ConnectionType.QueuedConnection)
        self._set_model_status("preparing")
        self._pool.submit(worker.run)

    def cancel_model_preparation(self) -> bool:
        """Skip subsequent preparation stages after the current one returns."""
        if self._preparing_modules is None:
            return False
        self._cancel_model_preparation = True
        return True

    def _preparation_stages(self, modules: _ModeModules) -> list[tuple[str, Callable[[], None]]]:
        stages = list(modules.rag_models)
        if not modules.frame.capture_settings["store_every_frame"]:
            stages.insert(0, ("frame", lambda: modules.frame.prepare_model(self._model_region)))
        if self.audio_enabled:
            stages.insert(1, ("whisper", self._prepare_automatic_audio))
        if modules.frame.capture_settings["store_every_frame"] and self._require_gpu_audio:
            from .runtime import require_nvidia_gpu

            stages.insert(0, ("NVIDIA", require_nvidia_gpu))
        if self._require_local_rag and not any(name == "RAG 임베딩" for name, _ in stages):
            def missing_rag() -> None:
                raise RuntimeError("로컬 RAG 임베딩을 사용할 수 없습니다. 런처에서 평가용 설치 상태를 확인하세요.")

            stages.append(("RAG 임베딩", missing_rag))
        return stages

    def _prepare_mode_models(self, modules: _ModeModules) -> None:
        if modules.prepared:
            return
        started = perf_counter()
        for name, prepare in self._preparation_stages(modules):
            if self._closing or self._cancel_model_preparation or modules is not self._mode_modules:
                return
            if name in modules.prepared_stages:
                continue
            stage_started = perf_counter()
            log.info("model %s preparation started", name)
            self.model_stage_changed.emit(name, "preparing")
            try:
                prepare()
            except Exception:
                self.model_stage_changed.emit(name, "failed")
                raise
            modules.prepared_stages.add(name)
            self.model_stage_changed.emit(name, "ready")
            finished = perf_counter()
            log.info("model %s preparation_ms=%.1f", name, (finished - stage_started) * 1000)
            if self._shown_at is not None:
                log.info("model %s window_to_ready_ms=%.1f", name, (finished - self._shown_at) * 1000)
        if not self._closing and not self._cancel_model_preparation and modules is self._mode_modules:
            self._preopen_audio()
            modules.prepared = True
            log.info("model preparation_total_ms=%.1f", (perf_counter() - started) * 1000)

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
        if self._closing:
            return
        if self._cancel_model_preparation:
            self._set_model_status("pending")
            return
        if modules is not self._mode_modules:
            self.prepare_models()
            return
        requested_at = self._start_requested_at
        self._start_requested_at = None
        if error is not None:
            if modules.frame.gpu_failed:
                self._fatal_runtime_error = "프레임 GPU 상태를 복구할 수 없습니다. CLUE를 다시 시작하세요."
            self._set_model_status("failed")
            self.error_raised.emit(f"모델 준비 실패: {error}")
        elif modules.prepared:
            self._set_model_status("ready")
            if requested_at is not None:
                log.info("recording wait_for_models_ms=%.1f", (perf_counter() - requested_at) * 1000)
                self._start_session(self._region, self._audio_device_id or "default", requested_at)

    @property
    def openai_api_key_issue(self) -> str:
        error = openai_api_key_error(os.environ.get("OPENAI_API_KEY", "")) if self.uses_real_qa else None
        return str(error) if error is not None else ""

    @property
    def needs_openai_api_key(self) -> bool:
        return bool(self.openai_api_key_issue)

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
        self._pool.submit(worker.run)

    @property
    def start_requested(self) -> bool:
        return self._start_requested_at is not None

    def request_start(self, region: CaptureRegion, audio_device_id: str) -> None:
        if self._closing or self._state != SessionState.IDLE or self._pending_operation is not None:
            raise RuntimeError("session can only start while idle")
        if self._fatal_runtime_error:
            raise RuntimeError(self._fatal_runtime_error)
        if self._model_status == "ready":
            self.start_session(region, audio_device_id)
        elif not self.start_requested:
            self._region, self._audio_device_id = region, audio_device_id
            self._start_requested_at = perf_counter()
            self.prepare_models()
            self.model_status_changed.emit(self._model_status)

    @Slot()
    def shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._start_requested_at = None
        self._pool.submit(self._shutdown_resources)
        self._pool.shutdown(wait=True)

    def _shutdown_resources(self) -> None:
        session = self.session_manager.active_session
        if session is not None:
            try:
                self._rollback_start(session)
            except Exception:
                log.exception("Recording cleanup failed during application exit")
        try:
            audio = self._prepared_audio[0] if self._prepared_audio else self.audio_processor
            release = getattr(type(audio), "release_model", None)
            if release is not None:
                release(audio)
            else:
                close = getattr(audio, "close_preopened_device", None)
                if close is not None:
                    close()
        except Exception:
            log.exception("Audio model cleanup failed")
        finally:
            if self._mode_modules is not None:
                self._release_frame(self._mode_modules)

    def start_session(self, region: CaptureRegion, audio_device_id: str) -> str:
        return self._start_session(region, audio_device_id, perf_counter())

    def _start_session(self, region: CaptureRegion, audio_device_id: str, requested_at: float) -> str:
        if self._closing or self._state != SessionState.IDLE or self._pending_operation is not None:
            raise RuntimeError("session can only start while idle")
        if self._fatal_runtime_error:
            raise RuntimeError(self._fatal_runtime_error)
        log.info("recording requested perf_s=%.6f", requested_at)
        self._region = region
        self._audio_device_id = audio_device_id
        modules = self._mode_modules
        session = (self.session_manager.start_session(start_paused=True) if modules is not None
                   else self.session_manager.start_session())
        self._session = session
        log.info("recording session=%s request_to_session_ms=%.1f", session.session_id,
                 (perf_counter() - requested_at) * 1000)
        self._started_modules = []

        def start_modules() -> None:
            callback = self._module_error_callback()
            stage_started = perf_counter()
            try:
                if modules is not None:
                    self._prepare_mode_models(modules)
                    if self._closing:
                        self._rollback_start(session)
                        return
                    if (self._model_region is None or
                            (region.width, region.height) != (self._model_region.width, self._model_region.height)):
                        modules.frame.prepare_model(region)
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

    def _prepare_automatic_audio(self) -> None:
        if self._audio_model_checked:
            return
        if self._automatic_audio_options is None:
            prepare = getattr(self.audio_processor, "prepare_model", None)
            if prepare is not None:
                prepare()
        else:
            for processor, description in self._automatic_audio_options():
                try:
                    processor.prepare_model()
                except Exception as exc:
                    if self._require_gpu_audio:
                        raise RuntimeError(f"{description} 모델 초기화 실패: {exc}") from exc
                    self.runtime_notice.emit(f"{description} 모델 준비 실패 · {exc}")
                else:
                    self._prepared_audio = processor, description
                    self.runtime_notice.emit(description)
                    break
            if self._require_gpu_audio and self._prepared_audio is None:
                raise RuntimeError("Whisper GPU를 준비하지 못했습니다. NVIDIA 드라이버와 설치 상태를 확인하세요.")
        self._audio_model_checked = True

    def _preopen_audio(self) -> None:
        audio = self._prepared_audio[0] if self._prepared_audio else self.audio_processor
        preopen = getattr(audio, "preopen_device", None)
        if preopen is not None:
            preopen()

    def _start_audio(self, session: SessionResources, device_id: str, callback: ErrorCallback) -> None:
        if self._automatic_audio_options is not None:
            if self._prepared_audio is None:
                self._prepare_automatic_audio()
            if self._prepared_audio is not None:
                self.audio_processor, description = self._prepared_audio
                self.audio_processor.set_device(device_id)
                self.runtime_notice.emit(description)
        self.audio_processor.start(session.session_id, session.clock, session.output_queue, callback)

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
            log.info("recording session=%s stopped", session.session_id)
            if not self._closing:
                self._preopen_audio()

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
            if operation == "start" and getattr(self.frame_processor, "gpu_failed", False) is True:
                self._fatal_runtime_error = "프레임 GPU 상태를 복구할 수 없습니다. CLUE를 다시 시작하세요."
                self._set_model_status("failed")
            if operation == "start" and self._mode_modules is not None and not self._mode_modules.prepared:
                self._set_model_status("failed")
            self._set_state(SessionState.ERROR)

    @Slot(object)
    def _on_module_error(self, error: ModuleError) -> None:
        self.module_error.emit(error)
        if error.module == ModuleName.FRAME:
            if error.code in {"CAPTURE_WAITING", "CAPTURE_RESUMED"}:
                if self._session is not None and error.session_id == self._session.session_id:
                    self.frame_capture_status_changed.emit(error.code)
                return
            if (error.code == "CAPTURE_FAILED" and self._session is not None
                    and error.session_id == self._session.session_id):
                self.frame_capture_status_changed.emit(error.code)
        active = self._session is not None and error.session_id == self._session.session_id
        gpu_frame_failed = error.module == ModuleName.FRAME and getattr(self.frame_processor, "gpu_failed", False) is True
        gpu_audio_failed = (error.module == ModuleName.AUDIO and self._require_gpu_audio
                            and error.code == "AUDIO_TRANSCRIBE_FAILED")
        if active and (gpu_frame_failed or gpu_audio_failed):
            self._fatal_runtime_error = "GPU 추론에 실패했습니다. 수집을 종료하고 CLUE를 다시 시작하세요."
            self._set_model_status("failed")
            if self._pending_operation is None and self._state in (SessionState.RUNNING, SessionState.PAUSED):
                self._set_state(SessionState.ERROR)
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


def production_controller(parent: QObject | None = None, *,
                          evaluation_mode: str | None = None,
                          session_manager: SessionManager | None = None,
                          on_observation=None, on_context_available=None,
                          capture_backend=None, model_region: CaptureRegion | None = None,
                          require_local_rag: bool = False) -> DesktopController:
    """Compose session modules and defer model loading until the window is shown."""
    from context_qa import create_context_qa
    from frame_processing import FrameProcessor
    from frame_processing.capture import WindowsWindowCapture
    from .disabled import DisabledAudioProcessor
    from .runtime import AutoFrameClassifier, CPU_WHISPER, GPU_WHISPER, automatic_audio_options

    evaluation_mode = evaluation_mode or os.environ.get("CLUE_EVALUATION_MODE", "full").strip().lower()
    if evaluation_mode not in EVALUATION_MODES:
        raise ValueError("CLUE_EVALUATION_MODE must be 'full' or 'recent_window'")
    classifier_mode = os.environ.get("CLUE_FRAME_CLASSIFIER", "auto").strip().lower()
    if capture_backend is None:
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
                        controller.runtime_notice.emit, require_gpu=True,
                    )
            else:
                raise ValueError("CLUE_FRAME_CLASSIFIER must be 'auto', 'cpu', or 'gpu'")

        frame = FrameProcessor(classifier_factory=classifier_factory, backend=capture_backend,
                               store_every_frame=recent_window, on_observation=on_observation)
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
            on_context_available=on_context_available,
        )
        return _ModeModules(frame, context, tuple(rag_models))

    modules = make_mode(evaluation_mode)
    controller = DesktopController(modules.frame, audio, modules.context, session_manager,
                                   parent=parent, evaluation_mode=evaluation_mode,
                                   model_region=model_region, require_local_rag=require_local_rag)
    controller._mode_factory = make_mode
    controller._apply_mode(evaluation_mode, modules)
    controller.uses_real_qa = not fake_llm
    controller._require_gpu_audio = audio_enabled and audio_device in {"auto", "cuda"}
    if audio_enabled and audio_device == "auto":
        controller._automatic_audio_options = lambda: automatic_audio_options(
            audio_model, controller.runtime_notice.emit, allow_cpu=False,
        )
    if fake_llm:
        controller.startup_notices = ("개발용 테스트 답변 모드입니다.",)
    elif not key_configured:
        controller.startup_notices = ("실제 질의응답을 사용하려면 도구 모음의 API 키 설정을 열어 주세요.",)
    if not audio_enabled:
        controller.startup_notices += ("음성 수집이 꺼져 있습니다. 화면 기반 질의응답을 사용할 수 있습니다.",)
    controller.window_capture_backend = capture_backend
    controller.audio_enabled = audio_enabled
    return controller
