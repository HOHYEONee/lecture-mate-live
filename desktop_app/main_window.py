"""User-facing PySide6 desktop window for CLUE session control."""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from datetime import datetime
from math import ceil
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import QByteArray, QPoint, QRect, QSettings, QSignalBlocker, QTimer, Qt, QSize, Signal, Slot
from PySide6.QtGui import (
    QColor, QFont, QFontDatabase, QIcon, QPainter, QPixmap, QTextBlock, QTextBlockFormat, QTextCursor,
    QTextDocument, QTextOption,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QLabel,
    QHBoxLayout,
    QMainWindow,
    QDialog,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from interface_spec.contracts import (
    AnswerCancelled,
    AnswerDelta,
    AnswerFailed,
    AnswerResult,
    CaptureRegion,
    SessionState,
)
from context_qa.llm import openai_api_key_error

from .api_key_dialog import ApiKeyDialog
from .controller import DesktopController, EVALUATION_MODES
from .region_selector import RegionSelector
from .styles import ClueDialog, style_vertical_scrollbar
from .tutorial import TutorialDialog
from .window_selector import WindowSelectionDialog


CHAT_FONT_FAMILY = "Malgun Gothic"
CHAT_FONT_SIZE = 15
USER_BUBBLE_FONT_SIZE = 14
CHAT_MESSAGE_GAP = 22
USER_BUBBLE_LINE_HEIGHT = 135


class ConversationView(QTextBrowser):
    """Rich text browser that renders locally without a Chromium subprocess."""

    BUBBLE_RIGHT_MARGIN = 16
    source_markdown = ""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._user_bubbles: list[tuple[QTextBlock, RoundedUserBubble]] = []
        self._bubble_layout_width = -1
        self._bubble_layout_timer = QTimer(self)
        self._bubble_layout_timer.setSingleShot(True)
        self._bubble_layout_timer.timeout.connect(self._layout_user_bubbles)
        self._restoring_scroll = False
        self._scroll_after_reflow: tuple[bool, int, QTextCursor | None, int] | None = None
        self._reflow_anchor: tuple[QTextCursor, int] | None = None
        self.verticalScrollBar().actionTriggered.connect(self._cancel_scroll_after_reflow)

    @contextmanager
    def keep_scroll(self, *, bottom: bool = False, follow_output: bool = False,
                    reflow: bool = False, deferred: bool = False):
        if self._restoring_scroll:
            yield
            return
        scrollbar = self.verticalScrollBar()
        value = scrollbar.value()
        bottom = bottom or (follow_output and value >= scrollbar.maximum() - 2)
        anchor, anchor_y = None, 0
        if reflow and not bottom:
            if self._reflow_anchor is None:
                anchor = self.cursorForPosition(QPoint(0, 0))
                self._reflow_anchor = (anchor, self.cursorRect(anchor).top())
            anchor, anchor_y = self._reflow_anchor
        else:
            self._reflow_anchor = None
        position = bottom, value, anchor, anchor_y
        self._restoring_scroll = True
        try:
            yield
        finally:
            try:
                self._restore_scroll(*position)
                if deferred and self._user_bubbles and self._scroll_after_reflow is None:
                    self._scroll_after_reflow = position
                    self._bubble_layout_timer.start(0)
            finally:
                self._restoring_scroll = False

    def _restore_scroll(self, bottom: bool, value: int, anchor: QTextCursor | None, anchor_y: int) -> None:
        scrollbar = self.verticalScrollBar()
        if bottom:
            scrollbar.setValue(scrollbar.maximum())
        elif anchor is not None:
            scrollbar.setValue(scrollbar.value() + self.cursorRect(anchor).top() - anchor_y)
        else:
            scrollbar.setValue(value)

    @Slot()
    def _cancel_scroll_after_reflow(self) -> None:
        self._scroll_after_reflow = None
        self._reflow_anchor = None

    def setHtml(self, text: str) -> None:
        self._cancel_scroll_after_reflow()
        for _block, label in self._user_bubbles:
            label.hide()
            label.deleteLater()
        self._user_bubbles.clear()
        super().setHtml(text)
        block = self.document().begin()
        while block.isValid():
            first = block.begin()
            if not first.atEnd() and "clue-user-message" in first.fragment().charFormat().anchorNames():
                label = RoundedUserBubble(block.text().replace("\u2028", "\n"), self.viewport())
                self._user_bubbles.append((block, label))
            block = block.next()
        if self._user_bubbles:
            self._bubble_layout_width = -1
            self._fit_user_bubbles()
            self._position_user_bubbles()

    def _layout_user_bubbles(self) -> None:
        if not self._user_bubbles:
            return
        with self.keep_scroll(follow_output=True, reflow=True):
            self._fit_user_bubbles()
        position = self._scroll_after_reflow
        self._scroll_after_reflow = None
        if position is not None:
            self._restore_scroll(*position)
        self._position_user_bubbles()

    def _fit_user_bubbles(self) -> None:
        viewport_width = self.viewport().width()
        if self._bubble_layout_width != viewport_width:
            self._bubble_layout_width = viewport_width
            for block, label in self._user_bubbles:
                label.fit_width(max(1, int(viewport_width * 0.83)))
                # The hidden text keeps the transcript searchable. Reserve the
                # visible bubble's height plus the same gap used before a question.
                cursor = QTextCursor(block)
                fmt = cursor.blockFormat()
                document_layout = self.document().documentLayout()
                previous = block.previous()
                if previous.isValid():
                    previous_cursor = QTextCursor(previous)
                    previous_cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock)
                    previous_format = previous_cursor.blockFormat()
                    trailing_space = 0
                    if previous_format.lineHeightType() == QTextBlockFormat.LineHeightTypes.ProportionalHeight.value:
                        line_height = self.cursorRect(previous_cursor).height()
                        trailing_space = line_height * (previous_format.lineHeight() / 100 - 1)
                    top_margin = max(0, CHAT_MESSAGE_GAP - trailing_space)
                    if previous_format.bottomMargin() > top_margin:
                        previous_format.setBottomMargin(top_margin)
                        previous_cursor.setBlockFormat(previous_format)
                    fmt.setTopMargin(top_margin)
                text_height = document_layout.blockBoundingRect(block).height()
                fmt.setBottomMargin(max(0, label.height() - text_height + CHAT_MESSAGE_GAP))
                cursor.setBlockFormat(fmt)

    def _position_user_bubbles(self) -> None:
        viewport_width = self.viewport().width()
        if self._user_bubbles and self._bubble_layout_width != viewport_width:
            self._bubble_layout_timer.start(0)
            return

        for block, label in self._user_bubbles:
            rect = self.cursorRect(QTextCursor(block))
            x = max(0, viewport_width - label.width() - self.BUBBLE_RIGHT_MARGIN)
            y = rect.top()
            visible = y + label.height() > 0 and y < self.viewport().height()
            label.move(x, y)
            label.setVisible(visible)
            if visible:
                label.raise_()

    def resizeEvent(self, event) -> None:
        with self.keep_scroll(follow_output=True, reflow=True, deferred=True):
            super().resizeEvent(event)
        self._position_user_bubbles()

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        super().scrollContentsBy(dx, dy)
        self._position_user_bubbles()

    def toPlainText(self) -> str:
        visible = super().toPlainText()
        source_math = re.findall(
            r"\\\[(.*?)\\\]|\$\$(.*?)\$\$|\\\((.*?)\\\)|(?<!\\)\$(?!\$)(.+?)(?<!\\)\$",
            MainWindow._normalize_markdown(self.source_markdown),
            re.S,
        )
        math_source = " ".join(next((part for part in group if part), "") for group in source_math)
        return visible + (" " + math_source if math_source else "")


class RoundedUserBubble(QFrame):
    """Selectable user message painted over a true rounded background."""

    HORIZONTAL_PADDING = 20
    VERTICAL_PADDING = 15

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("userBubble")
        self.editor = QTextEdit()
        self.editor.setReadOnly(True)
        self.editor.setFrameShape(QFrame.Shape.NoFrame)
        self.editor.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.editor.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.editor.setWordWrapMode(QTextOption.WrapMode.WrapAnywhere)
        self.editor.setStyleSheet(
            f"QTextEdit {{ background:transparent; color:#20242b; font:{USER_BUBBLE_FONT_SIZE}px '{CHAT_FONT_FAMILY}'; }}"
            "QTextEdit > QWidget { background:transparent; }"
        )
        self.editor.document().setDocumentMargin(0)
        self.editor.setPlainText(text)
        self._space_lines(self.editor.document())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(self.HORIZONTAL_PADDING, self.VERTICAL_PADDING,
                                  self.HORIZONTAL_PADDING, self.VERTICAL_PADDING)
        layout.addWidget(self.editor)

    @staticmethod
    def _space_lines(document: QTextDocument) -> None:
        cursor = QTextCursor(document)
        cursor.select(QTextCursor.SelectionType.Document)
        fmt = QTextBlockFormat()
        fmt.setLineHeight(USER_BUBBLE_LINE_HEIGHT, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        cursor.mergeBlockFormat(fmt)

    def fit_width(self, maximum: int) -> None:
        self.editor.ensurePolished()
        measurement = QTextDocument()
        measurement.setDocumentMargin(0)
        measurement.setDefaultTextOption(self.editor.document().defaultTextOption())
        measurement.setDefaultFont(self.editor.font())
        measurement.setPlainText(self.editor.toPlainText())
        self._space_lines(measurement)
        natural_width = ceil(measurement.idealWidth()) + 2 * self.HORIZONTAL_PADDING + 4
        width = min(maximum, natural_width)
        measurement.setTextWidth(max(1, width - 2 * self.HORIZONTAL_PADDING))
        self.resize(width, ceil(measurement.size().height()) + 2 * self.VERTICAL_PADDING)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f1f3f5"))
        painter.drawRoundedRect(self.rect(), 22, 22)


class QuestionInput(QTextEdit):
    submitted = Signal()

    MIN_HEIGHT = 58
    MAX_HEIGHT = 144

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("questionInput")
        self.setAcceptRichText(False)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAnywhere)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(0)
        self.setFixedHeight(self.MIN_HEIGHT)
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_height)
        self.document().documentLayout().documentSizeChanged.connect(self._schedule_fit)

    @Slot()
    def _schedule_fit(self) -> None:
        self._fit_timer.start(0)

    def _fit_height(self) -> None:
        padding = self.height() - self.viewport().height()
        height = ceil(self.document().size().height()) + padding
        self.setFixedHeight(max(self.MIN_HEIGHT, min(self.MAX_HEIGHT, height)))
        self.ensureCursorVisible()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.submitted.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class LecturePreview(QLabel):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        self._frame = QPixmap()
        self._aspect_ratio: float | None = None

    def set_frame(self, pixmap: QPixmap, aspect_ratio: float | None = None) -> None:
        self._frame = pixmap
        self._aspect_ratio = aspect_ratio
        self.clear()
        self.update()

    def frame_rect(self) -> QRect:
        area = self.contentsRect()
        target = area.size()
        ratio = self._aspect_ratio
        if ratio and not target.isEmpty():
            if target.width() / target.height() > ratio:
                target.setWidth(round(target.height() * ratio))
            else:
                target.setHeight(round(target.width() / ratio))
        rect = QRect(QPoint(), self._frame.size().scaled(target, Qt.AspectRatioMode.KeepAspectRatio))
        rect.moveCenter(area.center())
        return rect

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._frame.isNull():
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(self.frame_rect(), self._frame)


class MainWindow(QMainWindow):
    def __init__(self, controller: DesktopController) -> None:
        super().__init__()
        self.controller = controller
        self._region: CaptureRegion | None = None
        self._selector: RegionSelector | None = None
        self._draft_id: str | None = None
        self._awaiting_question_id: str | None = None
        self._answer_text = ""
        self._latest_answer = ""
        self._answer_render_start: int | None = None
        self._answer_render_end: int | None = None
        self._answer_status_range: tuple[int, int] | None = None
        self._conversation_markdown = ""
        self._has_started_session = False
        self._frame_capture_status = ""
        self._busy = False
        self._frame_preview_path: Path | None = None
        self._frame_pixmap = QPixmap()
        self._api_key_issue = ""
        self._submitted_question = ""
        self._chat_only = False
        self._regular_size = self.size()
        self._regular_splitter_sizes = [3, 2]
        self._regular_minimum_size = (900, 600)
        self._capture_window: tuple[int, str] | None = None
        self._capture_aspect_ratio: float | None = None

        self.setWindowTitle("CLUE — Lecture Mate Live")
        self.resize(1180, 760)
        self.setMinimumSize(900, 600)
        korean_font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
        if korean_font.is_file() and "Malgun Gothic" not in QFontDatabase.families():
            QFontDatabase.addApplicationFont(str(korean_font))
        self.setFont(QFont("Malgun Gothic", 10))
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #ffffff; color: #20242b; }
            QFrame#panel { background: white; border: none; }
            QFrame#lecturePanel { background: #fafbfc; border: none; }
            QFrame#chatPanel { background: #ffffff; border: none; }
            QSplitter::handle:horizontal { background: #e2e6eb; border-left: 3px solid white; border-right: 3px solid white; }
            QSplitter::handle:horizontal:hover { background: #cbd3de; }
            QFrame#toolbar { background: white; border: none; border-bottom: 1px solid #eceef1; }
            QLabel#sectionTitle { font-size: 16px; font-weight: 600; color: #20242b; }
            QLabel#muted { color: #858b95; }
            QLabel#sessionState { color: #416fe0; font-size: 12px; font-weight: 700; }
            QLabel#runtime { color: #626975; font-size: 12px; font-weight: 600; }
            QLabel#collectionStatus { color: #858b95; font-size: 11px; }
            QPushButton { background: transparent; border: none; border-radius: 9px; padding: 6px; }
            QPushButton:hover:enabled { background: #f2f4f7; }
            QPushButton#primary { background: #416fe0; color: white; border: none; font-weight: 600; }
            QPushButton#primary:hover:enabled { background: #315fce; }
            QPushButton#stop { background: transparent; color: #4b5563; border: none; }
            QPushButton#sendCircle { background: #416fe0; color: white; border: none; border-radius: 18px; }
            QPushButton#sendCircle:hover:enabled { background: #315fce; }
            QPushButton#sendCircle[busy="true"] { background: #e05252; }
            QPushButton#sendCircle[busy="true"]:hover:enabled { background: #cc3f3f; }
            QPushButton#copyButton { color: #77808c; font-size: 12px; }
            QFrame#apiKeyNotice, QLabel#apiKeyMessage { background: #f2f6fe; color: #334155; }
            QFrame#apiKeyNotice { border-radius: 9px; }
            QPushButton#apiKeyAction { color: #315fce; font-weight: 600; }
            QPushButton:disabled { color: #b7bdc7; background: transparent; }
            QTextEdit#questionInput { background: white; border: 1px solid #e2e5e9; border-radius: 20px; padding: 11px 15px; selection-background-color: #dce6ff; }
            QTextEdit#questionInput:focus { border-color: #b6c8f4; }
            QTextBrowser { background: white; border: none; padding: 6px 2px; selection-background-color: #dce6ff; }
            QLabel#lecturePreview { background: #f6f7f8; color: #87909c; border-radius: 14px; padding: 20px; }
            """
        )

        self.region_button = QPushButton("강의 화면 영역 선택")
        self.region_button.hide()
        self.region_button.clicked.connect(self._choose_region)
        self.region_label = QLabel("선택된 영역 없음")
        self.region_label.setObjectName("muted")
        self.region_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.preview = LecturePreview("강의 화면 영역을 선택해 주세요")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setWordWrap(True)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview.setMinimumHeight(360)
        self.preview.setObjectName("lecturePreview")
        self.preview.setStyleSheet("font-size:16px;")
        self.conversation = ConversationView()
        self.conversation.setOpenExternalLinks(True)
        style_vertical_scrollbar(self.conversation.verticalScrollBar())
        self.conversation.setHtml(self._render_conversation(""))

        left_panel = QFrame()
        left_panel.setObjectName("lecturePanel")
        left_layout = QVBoxLayout(left_panel)
        left_title = QLabel("강의 화면")
        left_title.setObjectName("sectionTitle")
        left_layout.addWidget(left_title)
        left_layout.addWidget(self.preview, 1)
        region_row = QHBoxLayout()
        region_row.addWidget(self.region_button)
        region_row.addWidget(self.region_label, 1)
        left_layout.addLayout(region_row)

        right_panel = QFrame()
        right_panel.setObjectName("chatPanel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 10, 12, 12)
        right_layout.setSpacing(8)
        chat_title = QLabel("CLUE 학습 도우미")
        chat_title.setObjectName("sectionTitle")
        chat_title.hide()
        right_layout.addWidget(chat_title)
        right_layout.addWidget(self.conversation, 1)
        answer_tools_row = QHBoxLayout()
        answer_tools_row.addStretch(1)
        self.copy_button = QPushButton()
        self.copy_button.setObjectName("copyButton")
        self.copy_button.setToolTip("마지막 답변 복사")
        self._set_icon_button(self.copy_button, "copy")
        self.copy_button.setFixedSize(32, 30)
        self.copy_button.setIconSize(QSize(16, 16))
        self.copy_button.setEnabled(False)
        self.copy_button.clicked.connect(self._copy_latest_answer)
        answer_tools_row.addWidget(self.copy_button)
        right_layout.addLayout(answer_tools_row)
        self.api_key_notice = QFrame()
        self.api_key_notice.setObjectName("apiKeyNotice")
        key_row = QHBoxLayout(self.api_key_notice)
        key_row.setContentsMargins(10, 4, 6, 4)
        self.api_key_message = QLabel()
        self.api_key_message.setObjectName("apiKeyMessage")
        self.api_key_message.setWordWrap(True)
        self.api_key_action = QPushButton("API 키 설정")
        self.api_key_action.setObjectName("apiKeyAction")
        self.api_key_action.clicked.connect(self._edit_openai_api_key)
        key_row.addWidget(self.api_key_message, 1)
        key_row.addWidget(self.api_key_action)
        right_layout.addWidget(self.api_key_notice)
        question_row = QHBoxLayout()
        self.question_input = QuestionInput()
        self.question_input.setPlaceholderText("강의 내용에 대해 질문해 보세요…")
        self.send_button = QPushButton("전송")
        self.send_button.setObjectName("sendCircle")
        self._set_icon_button(self.send_button, "arrow-up")
        self.send_button.setFixedSize(36, 36)
        self.send_button.setIconSize(QSize(18, 18))
        self.send_button.setToolTip("질문 전송")
        self.send_button.setProperty("busy", False)
        # Retain the previous attribute for integrations that inspect it.
        self.cancel_answer_button = self.send_button
        question_row.addWidget(self.question_input, 1)
        question_row.addWidget(self.send_button, 0, Qt.AlignmentFlag.AlignBottom)
        right_layout.addLayout(question_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter = splitter
        self.left_panel = left_panel
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setHandleWidth(8)
        splitter.setChildrenCollapsible(False)
        splitter.setOpaqueResize(True)
        splitter.setSizes(self._regular_splitter_sizes)

        self.state_label = QLabel(SessionState.IDLE.value.upper())
        self.state_label.setObjectName("sessionState")
        self.elapsed_label = QLabel("00:00:00")
        self.elapsed_label.setObjectName("runtime")
        self.evaluation_mode_select = QComboBox()
        self.evaluation_mode_select.setAccessibleName("평가 모드")
        for mode, label in EVALUATION_MODES.items():
            self.evaluation_mode_select.addItem(label, mode)
        self.evaluation_mode_select.setCurrentIndex(self.evaluation_mode_select.findData(controller.evaluation_mode))
        self.evaluation_mode_select.setVisible(controller.supports_evaluation_modes)
        self.evaluation_mode_select.currentIndexChanged.connect(self._select_evaluation_mode)
        self.collection_label = QLabel("준비됨 — 영역을 선택해 시작하세요")
        self.collection_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(self.collection_label)
        self.model_status_label = QLabel()
        self.model_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.model_status_label.hide()
        self.collection_label.setObjectName("collectionStatus")
        self.collection_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.region_button_top = QPushButton()
        self.region_button_top.setToolTip("화면 영역 캡처")
        self._set_icon_button(self.region_button_top, "scan")
        self.region_button_top.clicked.connect(self._choose_area_capture)
        self.window_button = QPushButton()
        self.window_button.setToolTip("프로그램 창 선택")
        self._set_icon_button(self.window_button, "app-window")
        self.window_button.clicked.connect(self._choose_window)
        self.mode_button = QPushButton()
        self.mode_button.setToolTip("채팅 전용 창으로 전환")
        self._set_icon_button(self.mode_button, "panel-left-close")
        self.mode_button.clicked.connect(self._toggle_chat_only)
        self.session_button = QPushButton()
        self.session_button.setObjectName("primary")
        self.start_button = self.pause_button = self.resume_button = self.session_button
        self.stop_button = QPushButton()
        self.stop_button.setObjectName("stop")
        self.session_button.setToolTip("시작")
        self._set_icon_button(self.session_button, "play")
        self._set_icon_button(self.stop_button, "square")
        self.settings_button = QPushButton()
        self.settings_button.setToolTip("현재 창 및 수집 상태")
        self.settings_button.setAccessibleName("현재 창 및 수집 상태")
        self._set_icon_button(self.settings_button, "settings")
        self.settings_button.clicked.connect(self._show_window_status)
        self.info_button = QPushButton()
        self.info_button.setToolTip("API 키 설정 및 사용 안내")
        self.info_button.setAccessibleName("API 키 설정 및 사용 안내")
        self._set_icon_button(self.info_button, "info")
        self.info_button.clicked.connect(self._show_info)
        self.mic_button = QPushButton()
        self.mic_button.setToolTip("오디오 입력 상태")
        self._set_icon_button(self.mic_button, "mic")
        self.mic_button.setEnabled(False)
        audio_enabled = bool(getattr(controller, "audio_enabled", False))
        self.mic_button.setToolTip(
            "마이크 · 오디오 입력 켜짐" if audio_enabled else "마이크 · 오디오 입력 꺼짐"
        )
        self.stop_button.setToolTip("수집 종료")

        toolbar_frame = QFrame()
        toolbar_frame.setObjectName("toolbar")
        toolbar = QVBoxLayout(toolbar_frame)
        toolbar.setContentsMargins(12, 7, 12, 7)
        toolbar.setSpacing(2)
        runtime_row = QHBoxLayout()
        runtime_row.setSpacing(8)
        runtime_row.addWidget(self.state_label)
        runtime_row.addWidget(self.elapsed_label)
        runtime_row.addStretch(1)
        runtime_row.addWidget(self.model_status_label)
        runtime_row.addWidget(self.evaluation_mode_select)
        actions_row = QHBoxLayout()
        actions_row.setSpacing(4)
        actions_row.addWidget(self.region_button_top)
        actions_row.addWidget(self.window_button)
        actions_row.addWidget(self.session_button)
        actions_row.addWidget(self.stop_button)
        actions_row.addWidget(self.mic_button)
        actions_row.addWidget(self.settings_button)
        actions_row.addWidget(self.info_button)
        actions_row.addStretch(1)
        actions_row.addWidget(self.mode_button)
        toolbar.addLayout(runtime_row)
        toolbar.addLayout(actions_row)

        root = QVBoxLayout()
        root.addWidget(toolbar_frame)
        root.addWidget(splitter, 1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        self.session_button.clicked.connect(self._toggle_session)
        self.stop_button.clicked.connect(self._stop)
        self.send_button.clicked.connect(self._send_or_cancel)
        self.question_input.textChanged.connect(self._begin_question_draft)
        self.question_input.submitted.connect(self._submit_question)
        controller.state_changed.connect(self._set_state)
        controller.busy_changed.connect(self._set_busy)
        controller.model_status_changed.connect(self._show_model_status)
        controller.operation_completed.connect(self._on_operation_completed)
        controller.error_raised.connect(self._show_error)
        controller.runtime_notice.connect(self._show_runtime_notice)
        controller.frame_capture_status_changed.connect(self._show_frame_capture_status)
        controller.evaluation_mode_changed.connect(self._show_evaluation_mode)
        controller.answer_event_received.connect(self._handle_answer_event)

        self._display_timer = QTimer(self)
        self._display_timer.setInterval(250)
        self._display_timer.timeout.connect(self._refresh_elapsed)
        self._display_timer.start()
        self._frame_timer = QTimer(self)
        self._frame_timer.setInterval(750)
        self._frame_timer.timeout.connect(self._refresh_preview)
        self._frame_timer.start()
        self._stream_render_timer = QTimer(self)
        self._stream_render_timer.setSingleShot(True)
        self._stream_render_timer.setInterval(80)
        self._stream_render_timer.timeout.connect(self._render_streaming_answer)
        self._set_state(controller.state)
        self._show_model_status(controller.model_status)
        self._update_buttons()
        for message in controller.startup_notices:
            self._show_runtime_notice(message)

    @Slot()
    def _choose_region(self) -> None:
        if self.controller.state not in (SessionState.IDLE, SessionState.PAUSED):
            return
        selector = RegionSelector()
        self._selector = selector
        selector.region_selected.connect(self._region_selected)
        selector.cancelled.connect(self._selection_cancelled)
        selector.finished.connect(self._restore_after_selection)
        self.hide()
        try:
            selector.show()
            selector.activateWindow()
            selector.setFocus()
        except Exception:
            self.show()
            self.activateWindow()
            raise

    @Slot()
    def _selection_cancelled(self) -> None:
        self.collection_label.setText("영역 선택 취소됨")

    @Slot()
    def _restore_after_selection(self) -> None:
        self._selector = None
        self.show()
        self.raise_()
        self.activateWindow()

    @Slot(object)
    def _region_selected(self, region: CaptureRegion) -> None:
        self._region = region
        self._capture_aspect_ratio = region.width / region.height
        self.controller.set_capture_region(region)
        self._frame_preview_path = None
        self._frame_pixmap = QPixmap()
        self.preview.set_frame(self._frame_pixmap)
        self.region_label.setText(
            f"{region.left}, {region.top}  ·  {region.width} × {region.height}px"
        )
        self.preview.setText(
            "영역 선택 완료 — 수집을 시작하면 대표 프레임이 세션에 저장됩니다."
        )
        self.collection_label.setText("영역 선택 완료")
        self._update_buttons()

    @Slot()
    def _start(self) -> None:
        if self._region is None:
            self._show_error("수집을 시작하기 전에 강의 화면 영역을 선택하세요.")
            return
        try:
            self.controller.request_start(self._region, "default")
        except Exception as exc:
            self._show_error(str(exc))

    @Slot(int)
    def _select_evaluation_mode(self, _index: int) -> None:
        try:
            self.controller.set_evaluation_mode(self.evaluation_mode_select.currentData())
        except (RuntimeError, ValueError) as exc:
            self._show_evaluation_mode(self.controller.evaluation_mode)
            self._show_error(str(exc))

    @Slot(str)
    def _show_evaluation_mode(self, mode: str) -> None:
        with QSignalBlocker(self.evaluation_mode_select):
            self.evaluation_mode_select.setCurrentIndex(self.evaluation_mode_select.findData(mode))

    @Slot()
    def _toggle_session(self) -> None:
        if self.controller.state == SessionState.IDLE:
            self._start()
        elif self.controller.state == SessionState.RUNNING:
            self._pause()
        elif self.controller.state == SessionState.PAUSED:
            self._resume()

    @Slot()
    def _pause(self) -> None:
        self._invoke(self.controller.pause_session)

    @Slot()
    def _resume(self) -> None:
        self._invoke(self.controller.resume_session)

    @Slot()
    def _stop(self) -> None:
        self._invoke(self.controller.stop_session)

    def _invoke(self, operation) -> None:
        try:
            operation()
        except Exception as exc:
            self._show_error(str(exc))

    @Slot()
    def _begin_question_draft(self) -> None:
        if not self.question_input.toPlainText().strip():
            if self._draft_id is not None:
                self.controller.discard_question_draft(self._draft_id)
                self._draft_id = None
            return
        if self._draft_id is not None:
            return
        if self.controller.state != SessionState.RUNNING or self.controller.needs_openai_api_key:
            return
        try:
            self._draft_id = self.controller.begin_question()
        except Exception as exc:
            self._show_error(str(exc))

    @Slot()
    def _submit_question(self) -> None:
        text = self.question_input.toPlainText().strip()
        if not text or self._awaiting_question_id is not None:
            return
        if self.controller.needs_openai_api_key:
            self._update_api_key_notice()
            self.api_key_action.setFocus()
            self._show_runtime_notice("질문 입력란 위의 API 키 설정에서 OpenAI 키를 입력해 주세요.")
            return
        try:
            if self._draft_id is None:
                self._draft_id = self.controller.begin_question()
            question_id = self._draft_id
            self.controller.submit_question(question_id, text)
        except Exception as exc:
            self._show_error(str(exc))
            return
        self._draft_id = None
        self._awaiting_question_id = question_id
        self._submitted_question = text
        self._answer_text = ""
        self.copy_button.setEnabled(False)
        with self.conversation.keep_scroll(bottom=True):
            self._append_text(f"\n\n**YOU:** {text}\n\n**CLUE:**\u00a0")
            self._insert_answer_status()
        self.question_input.clear()
        self._set_question_busy(True)

    @Slot()
    def _cancel_answer(self) -> None:
        if self._awaiting_question_id is None:
            return
        self._invoke(lambda: self.controller.cancel_question(self._awaiting_question_id))

    @Slot()
    def _send_or_cancel(self) -> None:
        if self._awaiting_question_id is not None:
            self._cancel_answer()
        else:
            self._submit_question()

    @Slot()
    def _copy_latest_answer(self) -> None:
        if self._latest_answer:
            from PySide6.QtWidgets import QApplication

            QApplication.clipboard().setText(self._latest_answer)

    @Slot(object)
    def _handle_answer_event(self, event: object) -> None:
        if getattr(event, "session_id", None) != getattr(self.controller.session, "session_id", None):
            return
        if getattr(event, "question_id", None) != self._awaiting_question_id:
            return
        if isinstance(event, AnswerDelta):
            self._answer_text += event.text_delta
            self._conversation_markdown += event.text_delta
            self.conversation.source_markdown = self._conversation_markdown
            if not self._stream_render_timer.isActive():
                self._stream_render_timer.start()
        elif isinstance(event, AnswerResult):
            self._submitted_question = ""
            self._api_key_issue = ""
            self._update_api_key_notice()
            self._stream_render_timer.stop()
            answer = event.answer or self._answer_text
            if self._answer_text:
                self._conversation_markdown = self._conversation_markdown[:-len(self._answer_text)]
            self._answer_text = answer
            self._conversation_markdown += answer + "\n"
            self.conversation.source_markdown = self._conversation_markdown
            self._render_streaming_answer(final=True)
            self._latest_answer = answer
            self.copy_button.setEnabled(bool(self._latest_answer))
            self._clear_answer_render_range()
            self._awaiting_question_id = None
            self._set_question_busy(False)
        elif isinstance(event, AnswerCancelled):
            self._submitted_question = ""
            self._stream_render_timer.stop()
            if event.partial_answer.startswith(self._answer_text):
                self._conversation_markdown += event.partial_answer[len(self._answer_text):]
                self._answer_text = event.partial_answer
            if self._answer_text:
                self._render_streaming_answer(final=True)
            self._append_text("\n\n응답이 취소되었습니다.\n")
            self._latest_answer = self._answer_text
            self.copy_button.setEnabled(bool(self._latest_answer))
            self._clear_answer_render_range()
            self._awaiting_question_id = None
            self._set_question_busy(False)
        elif isinstance(event, AnswerFailed):
            question, self._submitted_question = self._submitted_question, ""
            self._stream_render_timer.stop()
            if self._answer_text:
                self._render_streaming_answer(final=True)
            self._append_text(f"\n\n답변을 가져오지 못했습니다: {event.message}\n")
            self._latest_answer = self._answer_text
            self.copy_button.setEnabled(bool(self._latest_answer))
            self._clear_answer_render_range()
            self._awaiting_question_id = None
            self._set_question_busy(False)
            if event.code in {"llm_api_key_required", "llm_api_key_invalid", "llm_auth_failed", "llm_permission_denied"}:
                self._api_key_issue = event.message
                self._update_api_key_notice()
                if question and not self.question_input.toPlainText():
                    with QSignalBlocker(self.question_input):
                        self.question_input.setPlainText(question)
                        self.question_input.moveCursor(QTextCursor.MoveOperation.End)
                self.api_key_action.setFocus()

    def _append_text(self, text: str, *, scroll_to_bottom: bool = False) -> None:
        self._conversation_markdown += text
        self.conversation.source_markdown = self._conversation_markdown
        with self.conversation.keep_scroll(bottom=scroll_to_bottom):
            self.conversation.setHtml(self._render_conversation(self._conversation_markdown))

    def _insert_answer_status(self) -> None:
        self._last_rendered_answer: tuple[str, bool] | None = None
        self._stream_render_timer.setInterval(80)
        cursor = QTextCursor(self.conversation.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._answer_render_start = cursor.position()
        cursor.insertHtml('&nbsp;&nbsp;<span style="color:#9aa8b9"><i>답변 생성 중…</i></span>')
        self._answer_render_end = cursor.position()
        self._answer_status_range = (self._answer_render_start, self._answer_render_end)

    def _clear_answer_render_range(self) -> None:
        self._answer_render_start = None
        self._answer_render_end = None
        self._answer_status_range = None

    @staticmethod
    def _unfinished_math_start(text: str) -> int | None:
        pattern = re.compile(r"\$\$|(?<!\\)\$|\\\[|\\\]|\\\(|\\\)")
        closing = {"$$": "$$", "$": "$", r"\[": r"\]", r"\(": r"\)"}
        opening = None
        for match in pattern.finditer(text):
            token = match.group(0)
            if opening is None:
                if token in closing:
                    opening = (closing[token], match.start())
            elif token == opening[0]:
                opening = None
        return opening[1] if opening else None

    def _render_streaming_answer(self, final: bool = False) -> None:
        if self._answer_render_start is None or self._answer_render_end is None:
            return
        start, end = self._answer_render_start, self._answer_render_end
        stream_text = self._normalize_markdown(self._answer_text)
        pending_math = None if final else self._unfinished_math_start(stream_text)
        complete_text = stream_text if pending_math is None else stream_text[:pending_math]
        render_key = (complete_text, pending_math is not None)
        if render_key == self._last_rendered_answer:
            return
        started = perf_counter()
        fragment = self._render_conversation(complete_text)
        if pending_math is not None:
            fragment = fragment.replace(
                "</body>", '<p><span style="color:#9aa8b9"><i>수식 생성 중…</i></span></p></body>'
            )

        with self.conversation.keep_scroll(follow_output=True):
            cursor = QTextCursor(self.conversation.document())
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            cursor.beginEditBlock()
            cursor.removeSelectedText()
            cursor.insertHtml(fragment)
            cursor.endEditBlock()
        self._answer_render_end = cursor.position()
        self._answer_status_range = None
        self._last_rendered_answer = render_key
        render_ms = (perf_counter() - started) * 1000
        self._stream_render_timer.setInterval(max(80, min(240, int(render_ms * 3))))

    @staticmethod
    def _set_icon_button(button: QPushButton, name: str) -> None:
        icon_path = Path(__file__).parent / "icons" / f"{name}.svg"
        svg = icon_path.read_text(encoding="utf-8")
        if button.objectName() in {"primary", "sendCircle"}:
            svg = svg.replace("#334155", "#ffffff")
        renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        pixmap = QPixmap(24, 24)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        button.setText("")
        button.setIcon(QIcon(pixmap))
        button.setIconSize(QSize(18, 18))
        button.setFixedSize(34, 34)

    @staticmethod
    def _normalize_markdown(text: str) -> str:
        # Model output sometimes over-escapes Markdown punctuation and TeX
        # delimiters. Normalize those while preserving ordinary backslashes.
        text = re.sub(r"\\+([*])", r"\1", text)
        text = re.sub(r"\\+_", "_", text)
        text = re.sub(r"\\{2,}([()\[\]])", r"\\\1", text)
        return text.replace("&#x20;", " ")

    @staticmethod
    def _render_conversation(markdown: str) -> str:
        """Render Markdown and common LaTeX notation using local HTML only."""
        import html
        text = MainWindow._normalize_markdown(markdown)
        user_messages: list[tuple[str, str]] = []
        clue_headers: list[str] = []
        session_dividers: list[str] = []

        def hold_user_message(match):
            key = f"CLUEUSERMESSAGE{len(user_messages)}TOKEN"
            content = html.escape(match.group(1).strip()).replace("\n", "<br>")
            bubble = (
                f'<p align="right" style="margin:{CHAT_MESSAGE_GAP}px 0 0;line-height:100%">'
                '<a name="clue-user-message"></a>'
                f'<span style="color:transparent;font-size:1px">{content}</span></p>'
            )
            user_messages.append((key, bubble))
            return key + "\n\n**CLUE:**"

        text = re.sub(r"\*\*YOU:\*\*\s*(.*?)\n\n\*\*CLUE:\*\*", hold_user_message, text, flags=re.S)

        def hold_session_divider(match):
            key = f"CLUESESSIONDIVIDER{len(session_dividers)}TOKEN"
            session_dividers.append(match.group(1))
            return key

        text = re.sub(r"^<!-- CLUE_CAPTURE_SESSION (\d{2}:\d{2}) -->$",
                      hold_session_divider, text, flags=re.M)

        def hold_clue_header(_match):
            key = f"CLUEASSISTANTHEADER{len(clue_headers)}TOKEN"
            clue_headers.append(key)
            return key

        text = re.sub(r"\*\*CLUE:\*\*", hold_clue_header, text)
        formulas: list[tuple[str, bool]] = []
        delimiters = re.compile(r"\\\[(.*?)\\\]|\$\$(.*?)\$\$|\\\((.*?)\\\)|(?<!\\)\$(?!\$)(.+?)(?<!\\)\$", re.S)

        def hold_formula(match):
            formula = next((part for part in match.groups() if part is not None), "")
            display = match.group(1) is not None or match.group(2) is not None
            key = f"CLUEFORMULA{len(formulas)}TOKEN"
            formulas.append((key, MainWindow._latex_html(formula, display)))
            return key

        text = delimiters.sub(hold_formula, text)
        try:
            from markdown_it import MarkdownIt
            renderer = MarkdownIt("default", {"html": False}).enable("table")
            rendered = renderer.render(text)
            rendered = rendered.replace("<table>", '<table class="markdownTable">')
        except ImportError:
            rendered = "<pre>" + html.escape(text) + "</pre>"
        for key, value in user_messages:
            rendered = rendered.replace(f"<p>{key}</p>", value)
        for index, time in enumerate(session_dividers):
            rendered = rendered.replace(
                f"<p>CLUESESSIONDIVIDER{index}TOKEN</p>",
                '<hr style="height:1px;background-color:#e2e8f0">'
                f'<p align="center" style="margin:6px 0 12px;color:#64748b;font-size:12px">'
                f"새로운 캡처 세션 · {time}</p>",
            )
        sparkles_uri = (Path(__file__).parent / "icons" / "sparkles.svg").resolve().as_uri()
        for key in clue_headers:
            rendered = rendered.replace(
                f"<p>{key}",
                f'<p style="margin:0 0 10px"><img src="{sparkles_uri}" width="18" height="18" align="middle"> '
                '<strong>CLUE</strong><br>',
            )
        for key, value in formulas:
            rendered = rendered.replace(key, value)
        return (
            "<!doctype html><html><head><meta charset='utf-8'><style>"
            f"body{{font:{CHAT_FONT_SIZE}px '{CHAT_FONT_FAMILY}',sans-serif;"
            "color:#20242b;background:#fff;margin:12px 16px;line-height:1.7}"
            """
        p{margin:0 0 12px}h1,h2,h3,h4{line-height:1.35;margin:20px 0 10px;color:#20242b}ul,ol{margin:6px 0 14px;padding-left:26px}
        table.markdownTable{border-collapse:collapse;margin:12px 0;width:100%}.markdownTable th,.markdownTable td{border:1px solid #e5e7eb;padding:7px 9px;text-align:left}.markdownTable th{background:#f7f8fa;font-weight:600}
        pre{background:#f6f7f8;border-radius:8px;padding:12px;white-space:pre-wrap}code{background:#f2f4f7;border-radius:4px;padding:2px 5px}blockquote{border-left:3px solid #cad6e8;padding-left:12px;color:#52647c;margin-left:0}
        .math-inline{font-family:'Cambria Math','Times New Roman',serif;font-size:1.12em;white-space:nowrap}.math-display{text-align:center;margin:14px 0;font-family:'Cambria Math','Times New Roman',serif;font-size:1.2em}
        .frac{display:inline-table;vertical-align:middle;text-align:center;line-height:1.15;margin:0 2px;border-collapse:collapse}.frac td:first-child{border-bottom:1px solid;padding:0 3px 2px}.frac td:last-child{padding:2px 3px 0}
        sup,sub{font-size:.75em;line-height:0} </style>
        </head><body>""" + rendered + "</body></html>"
        )

    @staticmethod
    def _latex_html(source: str, display: bool) -> str:
        import html
        value = html.escape(source.strip())
        # Resolve nested fractions from the inside out.
        fraction = re.compile(r"\\(?:d?frac)\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
        for _ in range(8):
            value, count = fraction.subn(
                r'<table cellspacing="0" cellpadding="0" style="border-collapse:collapse;margin:0 2px"><tr><td align="center" style="border-bottom:1px solid #1d2a3a;padding:0 3px 2px">\1</td></tr><tr><td align="center" style="padding:2px 3px 0">\2</td></tr></table>',
                value,
            )
            if not count:
                break
        value = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√<span>(\1)</span>", value)
        value = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", value)
        value = re.sub(r"([A-Za-z0-9)])\^\{([^{}]*)\}", r"\1<sup>\2</sup>", value)
        value = re.sub(r"([A-Za-z0-9)])_\{([^{}]*)\}", r"\1<sub>\2</sub>", value)
        value = re.sub(r"([A-Za-z0-9)])\^([A-Za-z0-9+-])", r"\1<sup>\2</sup>", value)
        value = re.sub(r"([A-Za-z0-9)])_([A-Za-z0-9+-])", r"\1<sub>\2</sub>", value)
        value = value.replace("\\\\", "<br>")
        symbols = {"\\times": "×", "\\cdot": "·", "\\pm": "±", "\\le": "≤", "\\leq": "≤",
                   "\\ge": "≥", "\\geq": "≥", "\\neq": "≠", "\\approx": "≈", "\\infty": "∞",
                   "\\sum": "∑", "\\prod": "∏", "\\int": "∫", "\\pi": "π", "\\theta": "θ",
                   "\\alpha": "α", "\\beta": "β", "\\gamma": "γ", "\\Delta": "Δ", "\\lambda": "λ",
                   "\\mu": "μ", "\\sigma": "σ", "\\omega": "ω", "\\rightarrow": "→", "\\to": "→"}
        for command, symbol in symbols.items():
            value = value.replace(command, symbol)
        value = value.replace("\\left", "").replace("\\right", "").replace("\\,", " ").replace("\\;", " ")
        value = re.sub(r"\\[a-zA-Z]+", "", value).replace("{", "").replace("}", "")
        return f'<div class="math-display">{value}</div>' if display else f'<span class="math-inline">{value}</span>'

    @Slot()
    def _toggle_chat_only(self) -> None:
        with self.conversation.keep_scroll(follow_output=True, reflow=True, deferred=True):
            self._chat_only = not self._chat_only
            if self._chat_only:
                self._regular_size = self.size()
                self._regular_splitter_sizes = self.splitter.sizes()
                self._regular_minimum_size = (self.minimumWidth(), self.minimumHeight())
                self.left_panel.hide()
                self.setMinimumSize(620, 480)
                self.resize(650, min(700, self.height()))
            else:
                self.setMinimumSize(*self._regular_minimum_size)
                self.resize(self._regular_size)
                self.left_panel.show()
                self.splitter.setSizes(self._regular_splitter_sizes)
            self.centralWidget().layout().activate()
        self._set_icon_button(self.mode_button, "panel-left-close")
        self.mode_button.setToolTip("좌우 화면으로 복원" if self._chat_only else "채팅 전용 창으로 전환")

    @Slot()
    def _choose_area_capture(self) -> None:
        self._capture_window = None
        backend = getattr(self.controller, "window_capture_backend", None)
        if backend is not None:
            backend.select(None)
        self._choose_region()

    @Slot()
    def _choose_window(self) -> None:
        if self.controller.state not in (SessionState.IDLE, SessionState.PAUSED):
            return
        from frame_processing.capture import WindowsWindowCapture
        try:
            windows = WindowsWindowCapture.list_windows()
        except Exception as exc:
            self._show_error(str(exc))
            return
        if not windows:
            QMessageBox.warning(self, "창을 찾을 수 없음", "캡처할 수 있는 프로그램 창이 없습니다.")
            return
        dialog = WindowSelectionDialog(windows, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            dialog.deleteLater()
            return
        selection = dialog.selected_window()
        dialog.deleteLater()
        backend = getattr(self.controller, "window_capture_backend", None)
        if backend is None:
            QMessageBox.critical(self, "창 캡처 오류", "Windows 창 캡처 기능을 사용할 수 없습니다.")
            return
        self._capture_window = selection
        backend.select(self._capture_window[0])
        self._region_selected(CaptureRegion(0, 0, max(1, self.preview.width()), max(1, self.preview.height())))
        # A live HWND can change dimensions; fit its own source ratio each frame.
        self._capture_aspect_ratio = None
        self.region_label.setText(f"창: {self._capture_window[1]}")

    def show_first_run_tutorial(self) -> None:
        settings = QSettings("CLUE", "LectureMate")
        if settings.value("tutorial/version", 0, int) > 0:
            return

        dialog = ClueDialog(self, "CLUE 사용 안내")
        dialog.setObjectName("firstRunTutorialPrompt")
        dialog.add_heading("CLUE 사용법을 볼까요?")
        dialog.content.addWidget(QLabel("화면 캡처, 음성 수집, AI 질의응답 사용법을 안내합니다."))
        dialog.content.addStretch()
        footer = QHBoxLayout()
        skip = QPushButton("건너뛰기")
        skip.setObjectName("skipTutorial")
        skip.clicked.connect(dialog.reject)
        show = QPushButton("사용법 보기")
        show.setObjectName("clueDialogPrimary")
        show.setDefault(True)
        show.clicked.connect(dialog.accept)
        footer.addWidget(skip)
        footer.addStretch()
        footer.addWidget(show)
        dialog.content.addLayout(footer)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._show_tutorial(first_run=True)
        settings.setValue("tutorial/version", 2)
        dialog.deleteLater()

    def _update_api_key_notice(self) -> None:
        message = self._api_key_issue or self.controller.openai_api_key_issue
        self.api_key_message.setText(message)
        self.api_key_notice.setVisible(self.controller.uses_real_qa and bool(message))
        self.api_key_action.setEnabled(self._awaiting_question_id is None)

    @Slot()
    def _edit_openai_api_key(self) -> None:
        self._show_api_key_dialog()

    def _show_api_key_dialog(self, *, offer_guide: bool = False) -> int:
        if self._awaiting_question_id is not None:
            return QDialog.DialogCode.Rejected
        issue = self._api_key_issue or self.controller.openai_api_key_issue
        saved = not issue and openai_api_key_error(os.environ.get("OPENAI_API_KEY", "")) is None
        dialog = ApiKeyDialog(self, offer_guide=offer_guide, issue=issue, saved=saved)
        result = dialog.exec()
        dialog.deleteLater()
        if result == QDialog.DialogCode.Accepted:
            self._api_key_issue = ""
            self._show_runtime_notice("OpenAI API 키를 이 PC에 저장했습니다.")
            self._update_buttons()
            if self.question_input.isEnabled():
                self.question_input.setFocus()
        return result

    @Slot()
    def _show_window_status(self) -> None:
        dialog = ClueDialog(self, "CLUE 창 및 수집 상태")
        dialog.setObjectName("windowStatusDialog")
        dialog.add_heading("현재 창 및 수집 상태")
        window_mode = "전체 화면" if self.isFullScreen() else "최대화" if self.isMaximized() else "일반 창"
        layout_mode = "채팅 전용" if self._chat_only else "미리보기 및 채팅"
        settings = (
            ("창 모드", f"{window_mode} · {layout_mode}"),
            ("캡처 대상", self.region_label.text()),
            ("수집 상태", self.collection_label.text()),
            ("평가 모드", EVALUATION_MODES[self.controller.evaluation_mode]),
        )
        for name, value in settings:
            row = QLabel(f"{name}  ·  {value}")
            row.setTextFormat(Qt.TextFormat.PlainText)
            row.setWordWrap(True)
            dialog.content.addWidget(row)
        dialog.content.addStretch()
        close = QPushButton("닫기")
        close.setObjectName("clueDialogPrimary")
        close.clicked.connect(dialog.accept)
        dialog.content.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()
        dialog.deleteLater()

    @Slot()
    def _show_info(self) -> None:
        if self._awaiting_question_id is not None:
            self._show_tutorial()
        elif self._show_api_key_dialog(offer_guide=True) == ApiKeyDialog.SHOW_GUIDE:
            self._show_tutorial()

    def _show_tutorial(self, *, first_run: bool = False) -> None:
        dialog = TutorialDialog(
            self, include_api_key_step=first_run and self.controller.needs_openai_api_key,
        )

        if dialog.exec() == TutorialDialog.REQUEST_API_KEY:
            self._show_api_key_dialog(offer_guide=True)
            dialog.exec()
        dialog.deleteLater()

    @Slot(str)
    def _show_model_status(self, status: str) -> None:
        if status == "preparing":
            self.model_status_label.setText(
                "모델 준비 중 · 완료되면 수집을 시작합니다"
                if self.controller.start_requested else "모델 준비 중…"
            )
        elif status == "failed":
            self.model_status_label.setText("모델 준비 실패 · 안내 메시지를 확인하세요")
        self.model_status_label.setVisible(status in ("preparing", "failed"))
        self._update_buttons()

    def _set_question_busy(self, busy: bool) -> None:
        self.api_key_action.setEnabled(not busy)
        self.question_input.setEnabled(not busy and self.controller.state == SessionState.RUNNING)
        self.send_button.setEnabled(busy or self.controller.state == SessionState.RUNNING)
        self.send_button.setProperty("busy", busy)
        self.send_button.setToolTip("답변 중지" if busy else "질문 전송")
        self._set_icon_button(self.send_button, "square" if busy else "arrow-up")
        self.send_button.setFixedSize(36, 36)
        self.send_button.setIconSize(QSize(18, 18))
        self.send_button.style().unpolish(self.send_button)
        self.send_button.style().polish(self.send_button)

    @Slot(str)
    def _show_frame_capture_status(self, status: str) -> None:
        self._frame_capture_status = status
        if self.controller.state == SessionState.RUNNING:
            self.collection_label.setText(self._running_capture_text())

    def _running_capture_text(self) -> str:
        if self._frame_capture_status == "CAPTURE_WAITING":
            return "선택한 창이 최소화되어 화면 수집을 일시 대기 중입니다."
        if self._frame_capture_status == "CAPTURE_FAILED":
            return "화면 수집 중단 · 대상 창을 다시 선택하려면 녹화를 중지하세요."
        if not getattr(self.controller, "audio_enabled", True):
            return "화면 수집 중 · 오디오 꺼짐"
        return "화면·시스템 오디오 수집 중"

    @Slot(object)
    def _set_state(self, state: SessionState) -> None:
        self.state_label.setText(state.value.upper())
        if state == SessionState.IDLE:
            self._frame_capture_status = ""
        if state in (SessionState.STOPPING, SessionState.IDLE, SessionState.ERROR):
            if self._draft_id is not None:
                self.controller.discard_question_draft(self._draft_id)
                self._draft_id = None
            if state != SessionState.STOPPING and self._awaiting_question_id is not None:
                self._stream_render_timer.stop()
                if self._answer_text:
                    self._render_streaming_answer(final=True)
                    self._latest_answer = self._answer_text
                    self.copy_button.setEnabled(True)
                self._append_text("\n\n응답이 중단되었습니다.\n")
                self._clear_answer_render_range()
                self._awaiting_question_id = None
                self._submitted_question = ""
                self._set_question_busy(False)
        labels = {
            SessionState.IDLE: "준비됨 — 영역을 선택해 시작하세요",
            SessionState.RUNNING: self._running_capture_text(),
            SessionState.PAUSING: "수집 일시정지 중…",
            SessionState.PAUSED: "수집 일시정지됨",
            SessionState.STOPPING: "남은 작업 정리 중…",
            SessionState.ERROR: "수집 오류 — 대화창 메시지를 확인하세요",
        }
        self.collection_label.setText(labels[state])
        self._update_buttons()

    @Slot(bool)
    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._update_buttons()

    @Slot(str)
    def _on_operation_completed(self, operation: str) -> None:
        if operation == "start" and self.controller.state == SessionState.RUNNING:
            if self._has_started_session:
                self._append_text(
                    f"\n\n<!-- CLUE_CAPTURE_SESSION {datetime.now():%H:%M} -->\n\n",
                    scroll_to_bottom=True,
                )
            self._has_started_session = True
            return
        if operation != "stop":
            return
        self.controller.clear_capture_region()
        self._region = None
        self._frame_preview_path = None
        self._frame_pixmap = QPixmap()
        self._capture_aspect_ratio = None
        self.preview.set_frame(self._frame_pixmap)
        self.preview.setText("강의 화면 영역을 선택해 주세요")
        self.region_label.setText("선택된 영역 없음")
        self._stream_render_timer.stop()
        self._clear_answer_render_range()
        self.question_input.clear()
        self._submitted_question = ""
        self._draft_id = None
        self._awaiting_question_id = None
        self._answer_text = ""
        self._set_question_busy(False)
        self.collection_label.setText("대기 중 · 영역을 선택해 시작하세요")
        self._refresh_elapsed()
        self._update_buttons()

    def _update_buttons(self) -> None:
        state = self.controller.state
        self._update_api_key_notice()
        can_select_mode = self.controller.can_select_evaluation_mode
        self.evaluation_mode_select.setEnabled(can_select_mode)
        self.evaluation_mode_select.setToolTip("평가 모드" if can_select_mode else "현재 세션의 평가 모드")
        can_change_capture = state in (SessionState.IDLE, SessionState.PAUSED) and not self._busy
        self.region_button.setEnabled(can_change_capture)
        self.region_button_top.setEnabled(can_change_capture)
        self.window_button.setEnabled(can_change_capture)
        if state == SessionState.RUNNING:
            self.session_button.setToolTip("Pause session")
            self._set_icon_button(self.session_button, "pause")
            self.session_button.setEnabled(not self._busy)
        elif state == SessionState.PAUSED:
            self.session_button.setToolTip("Resume session")
            self._set_icon_button(self.session_button, "play")
            self.session_button.setEnabled(not self._busy)
        else:
            self.session_button.setToolTip("Start session")
            self._set_icon_button(self.session_button, "play")
            self.session_button.setEnabled(state == SessionState.IDLE and self._region is not None and not self._busy
                                           and not self.controller.start_requested)
        self.stop_button.setEnabled(
            state in (SessionState.RUNNING, SessionState.PAUSING, SessionState.PAUSED, SessionState.ERROR)
            and not (self._busy and state != SessionState.PAUSING)
        )
        self.question_input.setEnabled(state == SessionState.RUNNING and self._awaiting_question_id is None)
        busy = self._awaiting_question_id is not None
        self.send_button.setEnabled(state == SessionState.RUNNING)
        self.send_button.setProperty("busy", busy)
        self.send_button.setToolTip("Stop answer" if busy else "Send question")
        self._set_icon_button(self.send_button, "square" if busy else "arrow-up")
        self.send_button.setFixedSize(36, 36)
        self.send_button.setIconSize(QSize(18, 18))
        self.send_button.style().unpolish(self.send_button)
        self.send_button.style().polish(self.send_button)

    @Slot()
    def _refresh_preview(self) -> None:
        session = self.controller.session
        if session is None:
            return
        frame_dir = session.session_dir / "frames"
        try:
            latest = max(frame_dir.glob("*.jpg"), key=lambda path: path.stat().st_mtime_ns)
        except (OSError, ValueError):
            if self._frame_pixmap.isNull():
                self.preview.setText("대표 프레임 수집을 기다리는 중…")
            return
        if latest != self._frame_preview_path:
            pixmap = QPixmap(str(latest))
            if pixmap.isNull():
                return
            self._frame_preview_path = latest
            self._frame_pixmap = pixmap
            self.preview.set_frame(pixmap, self._capture_aspect_ratio)

    @Slot()
    def _refresh_elapsed(self) -> None:
        session = self.controller.session
        if session is None:
            elapsed_ms = 0
        else:
            elapsed_ms = session.clock.now_ms()
        seconds = elapsed_ms // 1000
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.elapsed_label.setText(f"{hours:02d}:{minutes:02d}:{seconds:02d}")

    @Slot(str)
    def _show_runtime_notice(self, message: str) -> None:
        self.statusBar().showMessage(message)
        self._show_error(message)

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self._append_text(f"\n[Notice] {message}\n")

