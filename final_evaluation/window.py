"""Separate desktop workflow for the final CLUE evaluation protocol."""

from dataclasses import asdict
from hashlib import sha256
import logging
import os
from pathlib import Path
import platform
import subprocess
from time import monotonic_ns

from PySide6.QtCore import QThreadPool, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)

from context_qa.evaluation import model_settings
from context_qa.llm import FakeLLM, OpenAIClient, env_flag
from core.session import SessionManager
from desktop_app.controller import production_controller
from desktop_app.runtime import hardware_inventory
from desktop_app.settings import save_openai_api_key
from desktop_app.workers import FunctionWorker
from interface_spec.contracts import CaptureRegion, SessionState

from .capture_region import (
    HEIGHT, SIZE_LABEL, WIDTH, CaptureOutline, FixedRegionCapture, cursor_position, fixed_region,
    monitor_at, monitor_bounds, overlaps_window,
)
from .dataset_ui import DatasetEditor
from .results_ui import ResultsTab
from .runner import MAX_AUTOMATIC_RETRIES, PREPROCESS_S, EvaluationRun
from .snapshot import SnapshotJournal
from .storage import CONDITIONS, CONTEXT_COMPARISON, LABELS, SYSTEM_COMPARISON

log = logging.getLogger(__name__)

MODEL_NAMES = {"frame": "프레임 분류", "whisper": "STT · Whisper"}
MODEL_STATES = {"pending": "대기", "preparing": "준비 중", "ready": "준비 완료", "failed": "실패"}
COLLECTION_STATES = {
    "models": ("◌", "모델 준비 중", "#815400"),
    "environment": ("◌", "수집 환경 확인 중", "#815400"),
    "ready": ("✓", "수집 준비 완료", "#16734b"),
    "starting": ("◌", "수집 시작 중", "#1856a0"),
    "collecting": ("●", "수집 중", "#16734b"),
    "answer": ("Ⅱ", "일시정지 — 답변 평가 중", "#815400"),
    "follow_up": ("Ⅱ", "일시정지 — 연속 질문 대기 중", "#815400"),
    "stopping": ("◌", "수집 종료 처리 중", "#1856a0"),
    "ended": ("■", "수집 종료", "#495466"),
    "error": ("!", "오류 발생", "#b01921"),
}


def scroll_page(content: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(content)
    return scroll


def evaluation_environment(root: Path, interval: float) -> dict:
    opts = {"cwd": root, "capture_output": True, "text": True, "timeout": 5}
    revision = dirty = None
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], check=True, **opts)
        revision = git.stdout.strip()
        git = subprocess.run(["git", "status", "--porcelain"], check=True, **opts)
        dirty = bool(git.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    digest = sha256()
    for package in ("final_evaluation", "core", "frame_processing", "audio_processing",
                    "context_qa", "rag", "desktop_app", "interface_spec"):
        for path in sorted((root / package).rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return {
        "code_revision": revision, "code_worktree_dirty": dirty, "source_sha256": digest.hexdigest(),
        "os": platform.platform(), "cpu": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "hardware": hardware_inventory(), "python": platform.python_version(),
        "launch_interval_s": interval, "preprocess_s": PREPROCESS_S, "automatic_retries": MAX_AUTOMATIC_RETRIES,
        "playback_speed": 1.0, "capture_resolution": [WIDTH, HEIGHT], "capture_fps": 1,
        "experiments": {"context_comparison": CONTEXT_COMPARISON, "comparative_performance": SYSTEM_COMPARISON},
    }


class EvaluationWindow(QMainWindow):
    evaluation_event = Signal(str, str, str)

    def __init__(self, root: Path, data_root: Path, interval: float) -> None:
        super().__init__()
        self.root, self.interval = root, interval
        self.sessions = data_root / "sessions"
        self.region = self.drag_origin = None
        self.editing_region = self.region_overlap = False
        self.outline = CaptureOutline()
        self.outline.handle.pressed.connect(self._begin_drag)
        self.outline.handle.dragged.connect(self._drag_region)
        self.capture = FixedRegionCapture()
        self.controller = self.journal = self.run = self.llm = None
        self.session_clock = None
        self.last_status = None
        self.model_status = "pending"
        self.model_error = ""
        self.model_stages = {}
        self.starting = self.stopping = self.close_pending = False
        self.expected_stop = "interrupted"
        self.stop_reason = None
        self.states = {}
        self.environment = None
        self.environment_worker = None
        self.environment_error = ""
        self.fake = env_flag("CLUE_FAKE_LLM")
        self.evaluation_event.connect(self._event, Qt.ConnectionType.QueuedConnection)
        self.setWindowTitle("CLUE 최종 평가 · Evaluation Mode" + (" · 테스트 API" if self.fake else ""))
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.resize(890, 730)
        body = QWidget()
        layout = QVBoxLayout(body)
        state_bar = QHBoxLayout()
        self.collection_status = QLabel()
        self.collection_status.setWordWrap(True)
        self.collection_time = QLabel()
        self.collection_time.setToolTip("CLUE가 수집한 누적 시간입니다. 강의 플레이어 재생 시각과 별개입니다.")
        state_bar.addWidget(self.collection_status)
        state_bar.addStretch()
        state_bar.addWidget(self.collection_time)
        layout.addLayout(state_bar)
        model_bar = QHBoxLayout()
        self.model_detail = QLabel()
        self.model_detail.setWordWrap(True)
        self.model_detail.setTextFormat(Qt.TextFormat.PlainText)
        self.retry_models = QPushButton("모델 준비 재시도")
        self.retry_models.clicked.connect(self._prepare_models)
        model_bar.addWidget(self.model_detail, 1)
        model_bar.addWidget(self.retry_models)
        layout.addLayout(model_bar)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.setCentralWidget(body)
        self.editor = DatasetEditor(data_root / "current_dataset.json")
        self.editor.changed.connect(self._buttons)
        self.tabs.addTab(scroll_page(self.editor), "데이터셋")
        self.tabs.addTab(self._run_tab(), "평가 실행")
        self.results = ResultsTab(self.sessions)
        self.result_tab = scroll_page(self.results)
        self.tabs.addTab(self.result_tab, "저장 결과 · Hovie")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.ticker = QTimer(self, interval=100)
        self.ticker.timeout.connect(self._countdown)
        self.ticker.start()
        self._show_model_stages()
        self._buttons()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if self.model_status == "pending":
            QTimer.singleShot(0, self, self._prepare_models)

    def _run_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        instruction = QLabel("강의를 1.0배속으로 설정하고 화면을 빨간 영역에 맞추세요. 평가 창은 영역 밖에 두세요. "
                             "실행 조건에 도달하면 플레이어에서 직접 일시정지한 뒤 질문을 전송하세요.")
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        actions = QHBoxLayout()
        self.place = QPushButton(f"{SIZE_LABEL} 영역 배치")
        self.confirm_region = QPushButton("배치 확정")
        self.start = QPushButton("수집 시작")
        self.stop = QPushButton("세션 종료")
        self.key = QPushButton("OpenAI API 키 설정")
        for widget, callback in (
            (self.place, self._pick_region), (self.confirm_region, self._confirm_region),
            (self.start, self._start_capture),
            (self.stop, self._user_stop), (self.key, self._api_key),
        ):
            widget.clicked.connect(callback)
            actions.addWidget(widget)
        layout.addLayout(actions)
        self.status = QLabel("데이터셋을 검토·확정하고 캡처 영역을 배치하세요.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.overlap_warning = QLabel("평가 창이 캡처 영역과 겹칩니다. 평가 창 또는 빨간 영역을 옮겨 주세요.")
        self.overlap_warning.setWordWrap(True)
        self.overlap_warning.setStyleSheet("color: #b01921; font-weight: bold")
        self.overlap_warning.hide()
        layout.addWidget(self.overlap_warning)
        self.progress = QProgressBar()
        self.progress.setRange(0, 15)
        self.progress.setFormat("저장한 문항 %v / %m")
        layout.addWidget(self.progress)
        self.question_view = QPlainTextEdit()
        self.question_view.setReadOnly(True)
        self.question_view.setPlaceholderText("세션을 시작하면 현재 문항과 강의 참고 시점이 여기에 표시됩니다.")
        self.question_view.setMaximumHeight(160)
        layout.addWidget(self.question_view)
        form = QFormLayout()
        self.actual, self.notes = QLineEdit(), QPlainTextEdit()
        self.actual.setPlaceholderText("MM:SS 또는 HH:MM:SS")
        self.notes.setMaximumHeight(55)
        form.addRow("실제 강의 시점 (선택)", self.actual)
        form.addRow("평가 특이사항 (선택)", self.notes)
        layout.addLayout(form)
        self.send = QPushButton("등록된 질문 전송")
        self.send.clicked.connect(self._submit)
        layout.addWidget(self.send)
        self.condition_widgets = {}
        for identifier in CONDITIONS:
            bar = QHBoxLayout()
            label = QLabel(LABELS[identifier])
            label.setMinimumWidth(200)
            state = QLabel("대기")
            state.setWordWrap(True)
            state.setTextFormat(Qt.TextFormat.PlainText)
            retry = QPushButton("이 조건 재시도")
            retry.clicked.connect(lambda _checked=False, value=identifier: self._retry(value))
            bar.addWidget(label)
            bar.addWidget(state, 1)
            bar.addWidget(retry)
            self.condition_widgets[identifier] = (state, retry)
            layout.addLayout(bar)
        self.countdown = QLabel()
        layout.addWidget(self.countdown)
        layout.addStretch(1)
        return scroll_page(page)

    def _tab_changed(self, index: int) -> None:
        if self.tabs.widget(index) is self.result_tab:
            self.results.refresh(self.run.store.folder if self.run is not None else None)

    def _buttons(self) -> None:
        locked = self.starting or self.stopping or self.run is not None
        phase = self.run.phase if self.run is not None else None
        busy = phase in {"running", "preprocessing"}
        can_send = phase in {"collecting", "follow_up"} and not self.stopping
        self.place.setEnabled(not locked)
        self.confirm_region.setVisible(self.editing_region)
        self.confirm_region.setEnabled(not locked and not self.region_overlap)
        self.start.setEnabled(not locked and not self.region_overlap and self.region is not None
                              and bool(self.editor.dataset.version) and self.model_status == "ready"
                              and self.environment is not None)
        self.stop.setEnabled(self.run is not None and not busy and not self.stopping)
        self.key.setEnabled(not locked and not self.fake)
        self.send.setEnabled(can_send)
        self.actual.setEnabled(can_send)
        self.notes.setEnabled(can_send)
        for condition, (_, retry) in self.condition_widgets.items():
            retry.setVisible(self.states.get(condition) == "failed")
            retry.setEnabled(phase == "failed" and not self.stopping)
        self.editor.in_run = locked
        self.editor._refresh()
        self._update_hud()

    def _prepare_models(self) -> None:
        if self.close_pending:
            return
        if self.environment is None and self.environment_worker is None:
            root, interval = self.root, self.interval
            worker = FunctionWorker("evaluation_environment", lambda: evaluation_environment(root, interval))
            worker.signals.completed.connect(self._environment_ready, Qt.ConnectionType.QueuedConnection)
            worker.signals.failed.connect(self._environment_failed, Qt.ConnectionType.QueuedConnection)
            self.environment_worker, self.environment_error = worker, ""
            QThreadPool.globalInstance().start(worker)
            self._show_model_stages()
            self._update_hud()
        if self.model_status in {"preparing", "ready"}:
            return
        try:
            if self.controller is None:
                controller = production_controller(
                    self, evaluation_mode="full", session_manager=SessionManager(self.sessions),
                    on_context_available=lambda item: self.journal.publish(item),
                    on_observation=lambda value: self.journal.observe(self.controller.session.session_dir, value),
                    capture_backend=self.capture, model_region=CaptureRegion(0, 0, WIDTH, HEIGHT),
                    require_local_rag=not self.fake,
                )
                if not self.fake and not controller.audio_enabled:
                    controller.shutdown()
                    controller.deleteLater()
                    raise RuntimeError("실측 평가에서 음성 수집이 꺼져 있습니다. CLUE_ENABLE_AUDIO 설정을 확인하세요.")
                self.controller = controller
                self.model_stages = dict.fromkeys(controller.model_stages, "pending")
                controller.operation_completed.connect(self._capture_operation)
                controller.error_raised.connect(self._capture_error)
                controller.module_error.connect(self._module_error)
                controller.runtime_notice.connect(self._runtime_notice)
                controller.model_status_changed.connect(self._model_state)
                controller.model_stage_changed.connect(self._model_stage, Qt.ConnectionType.QueuedConnection)
            self.model_error = ""
            self._model_state("pending")
            self.controller.prepare_models()
        except Exception as exc:
            log.exception("Evaluation model initialization failed")
            self._model_state("failed")
            self._capture_error(str(exc))

    def _environment_ready(self, _operation: str, settings: dict) -> None:
        self.environment, self.environment_worker = settings, None
        self._buttons()

    def _environment_failed(self, _operation: str, message: str) -> None:
        self.environment_worker, self.environment_error = None, message
        self._show_model_stages()
        self._buttons()

    def _model_state(self, status: str) -> None:
        self.model_status = status
        self._show_model_stages()
        self._buttons()
        if self.close_pending and status == "pending":
            QTimer.singleShot(0, self, self.close)

    def _model_stage(self, name: str, status: str) -> None:
        self.model_stages[name] = status
        self._show_model_stages()

    def _show_model_stages(self) -> None:
        detail = "   ·   ".join(f"{MODEL_NAMES.get(name, name)} {MODEL_STATES[status]}"
                                for name, status in self.model_stages.items())
        if self.model_status == "failed":
            retryable = self.controller is None or self.controller.can_retry_models
            guide = "원인을 해결한 뒤 모델 준비 재시도를 누르세요." if retryable else "평가 창을 닫고 다시 실행하세요."
            detail = "\n".join(line for line in (detail, self.model_error, guide) if line)
        if self.environment_error:
            detail += f"\n수집 환경 확인 실패 · {self.environment_error}"
        self.model_detail.setText(detail or "필수 모델 준비 대기")
        self.retry_models.setText("수집 환경 확인 재시도" if self.environment_error and self.model_status != "failed"
                                  else "모델 준비 재시도")
        self.retry_models.setVisible(bool(self.environment_error) or (self.model_status == "failed" and
                                     (self.controller is None or self.controller.can_retry_models)))

    def _pick_region(self) -> None:
        if self.starting or self.stopping or self.run is not None:
            return
        try:
            self.monitors = monitor_bounds()
            if self.region is None:
                bounds = monitor_at(*cursor_position(), self.monitors)
                left, top, right, bottom = bounds
                region = fixed_region((left + right) // 2, (top + bottom) // 2, bounds)
            else:
                region = self.region
                bounds = monitor_at(region.left + WIDTH // 2, region.top + HEIGHT // 2, self.monitors)
            self.editing_region = True
            self._place_region(region, bounds)
            if self.region is not None and not self.outline.handle.isVisible():
                self.status.setText("이 모니터에는 이동 손잡이를 표시할 여백이 없습니다. 다른 모니터에서 다시 배치하세요.")
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def _begin_drag(self) -> None:
        self.drag_origin = None
        if self.editing_region and self.region is not None:
            try:
                self.drag_origin = (*cursor_position(), self.region)
            except OSError as exc:
                self.status.setText(str(exc))

    def _drag_region(self) -> None:
        if not self.editing_region or self.drag_origin is None:
            return
        start_x, start_y, origin = self.drag_origin
        try:
            x, y = cursor_position()
            bounds = monitor_at(x, y, self.monitors)
            region = fixed_region(origin.left + WIDTH // 2 + x - start_x,
                                  origin.top + HEIGHT // 2 + y - start_y, bounds)
            if region != self.region:
                self._place_region(region, bounds)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def _place_region(self, region: CaptureRegion, edit_bounds=None) -> None:
        try:
            self.outline.place(region, edit_bounds=edit_bounds)
        except OSError as exc:
            self.region = None
            self.editing_region = False
            self.status.setText(str(exc))
        else:
            self.region = region
            hint = " · 손잡이를 끌어 이동하세요." if self.editing_region else " · 배치 확정"
            self.status.setText(f"{SIZE_LABEL} 실제 픽셀 · 위치 ({region.left}, {region.top})" + hint)
        self._check_overlap()
        self._buttons()

    def _confirm_region(self) -> None:
        if self.region is not None and not self._check_overlap() and self.editing_region:
            self.editing_region = False
            self.drag_origin = None
            self._place_region(self.region)

    def _check_overlap(self) -> bool:
        try:
            overlap = self.region is not None and overlaps_window(self.region, self)
        except OSError:
            overlap = True
        if overlap != self.region_overlap:
            self.region_overlap = overlap
            self.overlap_warning.setVisible(overlap)
            self._buttons()
        return overlap

    def _api_key(self) -> None:
        key, accepted = QInputDialog.getText(self, "OpenAI API 키 설정", "이 설치에 사용할 키",
                                             QLineEdit.EchoMode.Password)
        if accepted:
            try:
                save_openai_api_key(key)
                self.status.setText("OpenAI API 키를 이 설치의 로컬 설정에 저장했습니다.")
            except (OSError, ValueError) as exc:
                self.status.setText(str(exc))

    def _start_capture(self) -> None:
        if (self.model_status != "ready" or self.starting or self.stopping or self.run is not None
                or self.environment is None or self.region is None or self._check_overlap() or not self.editor.dataset.version
                or not self.editor.flush()):
            return
        try:
            self.llm = FakeLLM() if self.fake else OpenAIClient()
            self.editing_region = False
            self.drag_origin = None
            self.outline.place(self.region)
            self.capture.lock(self.region, self.outline)
            self.journal = SnapshotJournal()
            self.starting = True
            self.last_status = None
            self.controller.start_session(self.region, "default")
            session = self.controller.session
            self.session_clock = session.clock if session is not None else None
            self.status.setText("수집을 준비 중입니다. 시작 안내가 표시될 때까지 강의를 재생하지 마세요.")
        except Exception as exc:
            self.starting = False
            self.last_status = "error"
            self.capture.unlock()
            self.status.setText(str(exc))
            log.warning("Evaluation startup failed: %s", type(exc).__name__)
        self._buttons()

    def _capture_operation(self, operation: str) -> None:
        if operation == "start":
            self.starting = False
            self.session_clock = self.controller.session.clock
            context = self.controller.context_qa
            try:
                if not self.fake and (context.rag is None or context.startup_notes):
                    raise RuntimeError("Full과 B에 사용할 로컬 RAG를 준비하지 못했습니다.")
                settings = {**self.environment, **context.session_settings, "llm": model_settings(self.llm),
                            "capture_region": asdict(self.region), "mock": self.fake}
                self.run = EvaluationRun(self.editor.dataset, self.controller.session, self.journal,
                                         self.controller.frame_processor, self.controller.audio_processor,
                                         self.llm, settings, context.rag, self.evaluation_event.emit)
            except Exception as exc:
                self._request_stop("interrupted", str(exc), failed=True)
                return
            self.results.active_folder = self.run.store.folder
            self.progress.setValue(0)
            self._reset_conditions()
            self._show_question()
            self.status.setText("데이터 수집 중 · 강의를 처음부터 재생해 주세요.")
            if self.close_pending:
                self._user_stop()
        elif operation == "stop":
            self._finish_stop()
        self._buttons()

    def _runtime_notice(self, message: str) -> None:
        if self.starting and not message.startswith("평가 전략"):
            self.status.setText(f"수집 준비 중 · {message}")

    def _capture_error(self, message: str) -> None:
        if self.model_status == "failed" and self.run is None and not self.starting and not self.stopping:
            self.model_error = message
            self._show_model_stages()
            return
        self.status.setText(message)
        if self.starting and message.startswith("start:"):
            QTimer.singleShot(0, self, lambda: self._recover_start(message))
        elif self.stopping and message.startswith("stop:"):
            self.expected_stop = "interrupted"
            self.stop_reason = message
            self.controller.shutdown()
            self.last_status = "error"
            self._model_state("failed")
            self._finish_stop()

    def _recover_start(self, message: str) -> None:
        self.starting = False
        self._request_stop("interrupted", message, failed=True)

    def _module_error(self, error) -> None:
        if self.run is None or self.stopping:
            return
        try:
            self.run.store.diagnostic({"source": error.module.value, "code": error.code,
                                       "session_ms": error.timestamp_ms, "recoverable": error.recoverable})
        except Exception:
            log.exception("Collection diagnostic could not be stored")
        if error.code in {"CAPTURE_WAITING", "CAPTURE_RESUMED"}:
            return
        # Lost input or a failed index can invalidate the comparison.
        reason = f"{error.module.value} · {error.code} · 저장된 결과는 계속 열 수 있습니다."
        self.run.collection_failure = reason
        if self.run.phase not in {"preprocessing", "running"}:
            self._request_stop("interrupted", reason, failed=True)

    def _show_question(self) -> None:
        question = self.run.question
        self.question_view.setPlainText(
            f"{question.question_id} / Q15  ·  참고 강의 시점 {question.reference_time}"
            + ("  ·  연속 질문\n\n" if question.follow_up else "\n\n")
            + f"실행 조건\n{question.trigger_condition}\n\n질문 원문\n{question.question}"
        )
        self.actual.clear()
        self.notes.clear()

    def _reset_conditions(self) -> None:
        self.states.clear()
        for state, _ in self.condition_widgets.values():
            state.setText("실행 대기")

    def _submit(self) -> None:
        submitted = monotonic_ns()
        try:
            self._reset_conditions()
            self.run.submit(self.actual.text(), self.notes.toPlainText(), submitted_ns=submitted)
            self.status.setText("수집 중단 · 평가 전처리 진행 중" if self.run.phase == "preprocessing"
                                else "연속 질문 · 기존 강의 맥락으로 평가 중")
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))
        self._buttons()

    def _retry(self, condition: str) -> None:
        try:
            self.run.retry(condition)
            self.status.setText(f"{LABELS[condition]} · 수동 재시도 중")
        except RuntimeError as exc:
            self.status.setText(str(exc))
        self._buttons()

    def _countdown(self) -> None:
        self._check_overlap()
        self._update_hud()
        if self.run is not None and self.run.phase == "preprocessing" and self.run.batch is not None:
            seconds = max(0, self.run.batch.cutoff_ns - monotonic_ns()) / 1_000_000_000
            self.countdown.setText(f"전처리 마감까지 {seconds:.1f}초")
        else:
            self.countdown.clear()

    def _update_hud(self) -> None:
        phase = self.run.phase if self.run is not None else None
        if self.stopping:
            status = "stopping"
        elif self.starting:
            status = "starting"
        elif phase is not None:
            status = {"preprocessing": "answer", "running": "answer", "complete": "answer",
                      "failed": "error", "interrupted": "error"}.get(phase, phase)
        else:
            if self.last_status is not None:
                status = self.last_status
            elif self.model_status == "failed" or self.environment_error:
                status = "error"
            elif self.model_status == "ready":
                status = "ready" if self.environment is not None else "environment"
            else:
                status = "models"
        icon, label, color = COLLECTION_STATES[status]
        state_text = f"{icon}  {label}"
        if self.collection_status.text() != state_text:
            self.collection_status.setText(state_text)
            self.collection_status.setStyleSheet(f"color: {color}; font-weight: bold")
        seconds = (self.session_clock.now_ms() if self.session_clock is not None else 0) // 1000
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        time_text = f"CLUE 세션 수집 시간  {hours:02d}:{minutes:02d}:{seconds:02d}"
        if self.collection_time.text() != time_text:
            self.collection_time.setText(time_text)

    def _event(self, event: str, condition: str, message: str) -> None:
        if self.run is None:
            return
        if condition:
            self.states[condition] = event
            self.condition_widgets[condition][0].setText(f"첫 답변 텍스트 · {message}" if event == "first_text" else message)
            if event == "saved" and self.tabs.currentWidget() is self.result_tab:
                self.results._load()
        else:
            self.status.setText(message)
        if event == "next":
            self.progress.setValue(self.run.index)
            self._show_question()
        elif event == "complete":
            self.progress.setValue(15)
            self._request_stop("completed", message)
        elif event == "fatal":
            self._request_stop("interrupted", self.run.collection_failure or message, failed=True)
        elif self.close_pending and event == "incomplete":
            self._request_stop("interrupted", "사용자가 평가를 종료했습니다.")
        if self.close_pending and event == "next":
            self._request_stop("interrupted", "사용자가 평가를 종료했습니다.")
        self._buttons()

    def _user_stop(self) -> None:
        self._request_stop("interrupted", "사용자가 평가 세션을 종료했습니다.")

    def _request_stop(self, status: str, message: str, *, failed: bool = False) -> None:
        if self.stopping:
            return
        self.stopping, self.expected_stop, self.stop_reason = True, status, message
        self.last_status = "error" if failed else "ended"
        if self.session_clock is not None:
            self.session_clock.pause_at(monotonic_ns())
        if self.run is not None and self.run.phase == "collecting":
            self.run.frame.stop_new_captures()
            if request_stop := getattr(self.run.audio, "request_collection_stop", None):
                request_stop()
        self.status.setText(message + " · 세션 정리 중")
        self._buttons()
        try:
            self.controller.stop_session()
            if self.controller.state == SessionState.IDLE:
                self._finish_stop()
        except RuntimeError:
            self.controller.shutdown()
            self.last_status = "error"
            self._model_state("failed")
            self._finish_stop()

    def _finish_stop(self) -> None:
        folder = None
        message = self.stop_reason or "세션을 종료했습니다."
        if self.run is not None:
            folder = self.run.store.folder
            try:
                self.run.finish(self.expected_stop, message)
            except Exception:
                log.exception("Run could not be finalized")
                message += " · 실행 상태 저장에 실패했습니다."
                self.last_status = "error"
        self.run, self.stopping = None, False
        self.results.active_folder = None
        self.results.refresh(folder)
        self.outline.hide()
        self.capture.unlock()
        self.region = None
        self.status.setText(message)
        self._check_overlap()
        self._buttons()
        if self.close_pending:
            self.close()

    def closeEvent(self, event):  # noqa: N802
        self.editor.flush()
        if self.run is not None or self.starting or self.stopping:
            event.ignore()
            self.close_pending = True
            if self.run is not None and self.run.phase not in {"preprocessing", "running"}:
                self._user_stop()
            else:
                self.status.setText("현재 작업의 저장이 끝나면 세션을 종료합니다.")
            return
        if self.controller is not None and self.controller.cancel_model_preparation():
            event.ignore()
            self.close_pending = True
            self.outline.hide()
            self.status.setText("현재 모델 준비 단계가 끝나면 평가 창을 종료합니다.")
            self.showMinimized()
            return
        self.close_pending = True
        self.ticker.stop()
        self.outline.hide()
        if self.controller is not None:
            self.controller.shutdown()
        event.accept()
