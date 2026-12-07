"""Separate desktop workflow for the final CLUE evaluation protocol."""

from dataclasses import asdict
from hashlib import sha256
import logging
import os
from pathlib import Path
import platform
import subprocess
from time import monotonic_ns

from PySide6.QtCore import QTimer, Qt, Signal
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
from interface_spec.contracts import SessionState

from .capture_region import CaptureOutline, FixedRegionCapture, RegionPicker
from .dataset_ui import DatasetEditor
from .results_ui import ResultsTab
from .runner import MAX_AUTOMATIC_RETRIES, PREPROCESS_S, EvaluationRun
from .snapshot import SnapshotJournal
from .storage import CONDITIONS, CONTEXT_COMPARISON, LABELS, SYSTEM_COMPARISON

log = logging.getLogger(__name__)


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
        "playback_speed": 1.0, "capture_resolution": [1280, 720], "capture_fps": 1,
        "experiments": {"context_comparison": CONTEXT_COMPARISON, "comparative_performance": SYSTEM_COMPARISON},
    }


class EvaluationWindow(QMainWindow):
    evaluation_event = Signal(str, str, str)

    def __init__(self, root: Path, data_root: Path, interval: float) -> None:
        super().__init__()
        self.root, self.interval = root, interval
        self.sessions = data_root / "sessions"
        self.region = self.picker = None
        self.outline = CaptureOutline()
        self.controller = self.journal = self.run = self.llm = None
        self.starting = self.stopping = self.close_pending = False
        self.expected_stop = "interrupted"
        self.stop_reason = None
        self.states = {}
        self.environment = None
        self.fake = env_flag("CLUE_FAKE_LLM")
        self.evaluation_event.connect(self._event, Qt.ConnectionType.QueuedConnection)
        self.setWindowTitle("CLUE 최종 평가 · Evaluation Mode" + (" · 테스트 API" if self.fake else ""))
        self.resize(890, 730)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.editor = DatasetEditor(data_root / "current_dataset.json")
        self.editor.changed.connect(self._buttons)
        self.tabs.addTab(self.editor, "데이터셋")
        self.tabs.addTab(self._run_tab(), "평가 실행")
        self.results = ResultsTab(self.sessions)
        self.tabs.addTab(self.results, "저장 결과 · Hovie")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.ticker = QTimer(self, interval=100)
        self.ticker.timeout.connect(self._countdown)
        self.ticker.start()
        self._buttons()

    def _run_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        instruction = QLabel("강의를 1.0배속으로 설정하고 화면을 빨간 영역에 맞추세요. 평가 창은 영역 밖에 두세요. "
                             "실행 조건에 도달하면 플레이어에서 직접 일시정지한 뒤 질문을 전송하세요.")
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        actions = QHBoxLayout()
        self.place = QPushButton("1280×720 영역 배치")
        self.start = QPushButton("수집 시작")
        self.stop = QPushButton("세션 종료")
        self.key = QPushButton("OpenAI API 키 설정")
        for widget, callback in (
            (self.place, self._pick_region), (self.start, self._start_capture),
            (self.stop, self._user_stop), (self.key, self._api_key),
        ):
            widget.clicked.connect(callback)
            actions.addWidget(widget)
        layout.addLayout(actions)
        self.status = QLabel("데이터셋을 검토·확정하고 캡처 영역을 배치하세요.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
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
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        return scroll

    def _tab_changed(self, index: int) -> None:
        if self.tabs.widget(index) is self.results:
            self.results.refresh(self.run.store.folder if self.run is not None else None)

    def _buttons(self) -> None:
        locked = self.starting or self.stopping or self.run is not None
        phase = self.run.phase if self.run is not None else None
        busy = phase in {"running", "preprocessing"}
        can_send = phase in {"collecting", "follow_up"} and not self.stopping
        self.place.setEnabled(not locked)
        self.start.setEnabled(not locked and self.region is not None and bool(self.editor.dataset.version))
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

    def _pick_region(self) -> None:
        self.picker = RegionPicker()
        self.picker.region_selected.connect(self._placed)
        self.picker.show()
        self.picker.raise_()
        self.picker.activateWindow()
        self.picker.setFocus()
        self.status.setText("캡처 영역의 중심이 될 강의 화면 위치를 클릭하세요. Esc로 취소할 수 있습니다.")

    def _placed(self, value) -> None:
        if isinstance(value, str):
            self.status.setText(value)
            return
        try:
            self.outline.place(value)
        except OSError as exc:
            self.region = None
            self.status.setText(str(exc))
        else:
            self.region = value
            self.status.setText(f"1280×720 실제 픽셀 · 위치 ({value.left}, {value.top})")
        self._buttons()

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
        if self.region is None or not self.editor.dataset.version or not self.editor.flush():
            return
        try:
            self.outline.place(self.region)
            self.llm = FakeLLM() if self.fake else OpenAIClient()
            if self.environment is None:
                self.environment = evaluation_environment(self.root, self.interval)
            if self.controller is not None:
                self.controller.shutdown()
                self.controller.deleteLater()
            self.journal = SnapshotJournal()
            self.controller = production_controller(
                self, evaluation_mode="full", session_manager=SessionManager(self.sessions),
                on_context_available=self.journal.publish,
                on_observation=lambda value: self.journal.observe(self.controller.session.session_dir, value),
                capture_backend=FixedRegionCapture(self.region, self.outline),
            )
            if not self.fake and not self.controller.audio_enabled:
                raise RuntimeError("실측 세션은 음성 수집을 켠 상태에서 시작해야 합니다.")
            self.starting = True
            self.controller.operation_completed.connect(self._capture_operation)
            self.controller.error_raised.connect(self._capture_error)
            self.controller.module_error.connect(self._module_error)
            self.controller.runtime_notice.connect(self._runtime_notice)
            self.controller.start_session(self.region, "default")
            self.status.setText("수집을 준비 중입니다. 시작 안내가 표시될 때까지 강의를 재생하지 마세요.")
        except Exception as exc:
            self.starting = False
            self.status.setText(str(exc))
            log.warning("Evaluation startup failed: %s", type(exc).__name__)
        self._buttons()

    def _capture_operation(self, operation: str) -> None:
        if operation == "start":
            self.starting = False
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
                self._request_stop("interrupted", str(exc))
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
        self.status.setText(message)
        if self.starting and message.startswith("start:"):
            self.starting = False
            self._buttons()
            if self.close_pending:
                self.close()
        elif self.stopping and message.startswith("stop:"):
            self.expected_stop = "interrupted"
            self.stop_reason = message
            self.controller.shutdown()
            self._finish_stop()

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
            self._request_stop("interrupted", reason)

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
        if self.run is not None and self.run.phase == "preprocessing" and self.run.batch is not None:
            seconds = max(0, self.run.batch.cutoff_ns - monotonic_ns()) / 1_000_000_000
            self.countdown.setText(f"전처리 마감까지 {seconds:.1f}초")
        else:
            self.countdown.clear()

    def _event(self, event: str, condition: str, message: str) -> None:
        if self.run is None:
            return
        if condition:
            self.states[condition] = event
            self.condition_widgets[condition][0].setText(f"첫 답변 텍스트 · {message}" if event == "first_text" else message)
            if event == "saved" and self.tabs.currentWidget() is self.results:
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
            self._request_stop("interrupted", self.run.collection_failure or message)
        elif self.close_pending and event == "incomplete":
            self._request_stop("interrupted", "사용자가 평가를 종료했습니다.")
        if self.close_pending and event == "next":
            self._request_stop("interrupted", "사용자가 평가를 종료했습니다.")
        self._buttons()

    def _user_stop(self) -> None:
        self._request_stop("interrupted", "사용자가 평가 세션을 종료했습니다.")

    def _request_stop(self, status: str, message: str) -> None:
        if self.stopping:
            return
        self.stopping, self.expected_stop, self.stop_reason = True, status, message
        self.status.setText(message + " · 세션 정리 중")
        self._buttons()
        try:
            self.controller.stop_session()
            if self.controller.state == SessionState.IDLE:
                self._finish_stop()
        except RuntimeError:
            self.controller.shutdown()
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
        self.run, self.stopping = None, False
        self.results.active_folder = None
        self.results.refresh(folder)
        self.outline.hide()
        self.region = None
        self.status.setText(message)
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
        if self.controller is not None:
            self.controller.shutdown()
        if self.picker is not None:
            self.picker.close()
        self.outline.hide()
        event.accept()
