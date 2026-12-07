"""The desktop controls shown in CLUE's first-run guide."""

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Slot
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)


STEPS = (
    (
        "CLUE 소개",
        "강의 화면과 시스템 오디오를 수집하고, 강의 내용에 대해 바로 질문할 수 있어요. "
        "호환되는 NVIDIA GPU에서 화면 분류와 음성 전사를 준비해요.",
        (("scan", "화면 캡처"), ("mic", "음성 전사"), ("sparkles", "AI 질의응답")),
    ),
    (
        "캡처 영역 선택과 녹화",
        "상단의 영역 선택 버튼으로 화면을 드래그하거나, 창 선택 버튼으로 강의 창을 고르세요. "
        "미리보기를 확인한 뒤 시작 버튼을 누르세요.",
        (("scan", "영역 선택"), ("app-window", "창 선택"), ("play", "녹화 시작")),
    ),
    (
        "일시정지, 재개 및 중지",
        "녹화 중에는 일시정지 버튼으로 수집을 잠시 멈추고, 재생 버튼으로 이어서 수집할 수 있어요. "
        "중지해도 앱을 닫기 전까지 채팅 기록은 남아요.",
        (("pause", "일시정지"), ("play", "재개"), ("square", "녹화 중지")),
    ),
    (
        "AI 질의응답과 채팅",
        "상단의 API 키 설정에서 OpenAI 키를 저장한 뒤, 녹화 중 질문을 쓰고 Enter를 누르세요. "
        "답변 생성 중에는 전송 버튼이 응답 중지 버튼으로 바뀌어요.",
        (("settings", "API 키 설정"), ("arrow-up", "질문 전송"), ("square", "응답 중지")),
    ),
    (
        "창 모드와 편의 기능",
        "창 모드 버튼으로 강의 미리보기와 채팅을 함께 보거나 채팅만 볼 수 있어요. "
        "상단의 사용 안내 버튼을 누르면 이 가이드를 바로 다시 볼 수 있어요.",
        (("panel-left-close", "창 모드 전환"), ("info", "사용 안내")),
    ),
    (
        "준비 완료",
        "강의 창을 열고 캡처할 영역을 선택해 보세요. 녹화를 마친 뒤 새 세션을 시작하면 채팅에 구분선이 표시돼요.",
        (("play", "녹화 시작"),),
    ),
)


class TutorialDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("clueTutorial")
        self.setWindowTitle("CLUE 시작 가이드")
        self.setStyleSheet("""
            QDialog#clueTutorial { background: #ffffff; }
            QLabel#tutorialTitle { font-size: 23px; font-weight: 700; color: #20242b; }
            QLabel#tutorialStep { color: #416fe0; font-weight: 600; }
            QFrame#tutorialCard { background: #f6f8fc; border: 1px solid #e2e8f0; border-radius: 12px; }
            QFrame#tutorialCard QLabel { background: transparent; }
            QProgressBar { background: #e8eef9; border: none; border-radius: 3px; }
            QProgressBar::chunk { background: #416fe0; border-radius: 3px; }
            QPushButton#tutorialNext { background: #416fe0; color: white; border: none; }
            QPushButton#tutorialNext:hover { background: #365fca; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 24)
        layout.setSpacing(14)

        self.step_label = QLabel()
        self.step_label.setObjectName("tutorialStep")
        self.progress = QProgressBar()
        self.progress.setRange(1, len(STEPS))
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setAccessibleName("튜토리얼 진행 상태")
        layout.addWidget(self.step_label)
        layout.addWidget(self.progress)

        self.pages = QStackedWidget()
        for title, description, controls in STEPS:
            self.pages.addWidget(self._make_page(title, description, controls))
        layout.addWidget(self.pages, 1)

        footer = QHBoxLayout()
        self.skip = QPushButton("건너뛰기")
        self.previous = QPushButton("이전")
        self.next = QPushButton("다음")
        self.next.setObjectName("tutorialNext")
        self.next.setDefault(True)
        self.skip.clicked.connect(self.reject)
        self.previous.clicked.connect(self._previous)
        self.next.clicked.connect(self._next)
        footer.addWidget(self.skip)
        footer.addStretch(1)
        footer.addWidget(self.previous)
        footer.addWidget(self.next)
        layout.addLayout(footer)
        self._set_step(0)
        self.setFixedSize(self.sizeHint().expandedTo(QSize(530, 380)))

    def _make_page(self, title: str, description: str, controls: tuple) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 6)
        layout.setSpacing(14)
        heading = QLabel(title)
        heading.setObjectName("tutorialTitle")
        layout.addWidget(heading)
        detail = QLabel(description)
        detail.setWordWrap(True)
        layout.addWidget(detail)

        cards = QHBoxLayout()
        cards.setSpacing(10)
        for icon_name, caption in controls:
            card = QFrame()
            card.setObjectName("tutorialCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(12, 14, 12, 14)
            icon = QLabel()
            path = Path(__file__).parent / "icons" / f"{icon_name}.svg"
            icon.setPixmap(QIcon(str(path)).pixmap(QSize(25, 25)))
            card_layout.addWidget(icon, alignment=Qt.AlignmentFlag.AlignHCenter)
            card_layout.addWidget(QLabel(caption), alignment=Qt.AlignmentFlag.AlignHCenter)
            cards.addWidget(card, 1)
        layout.addLayout(cards)
        layout.addStretch(1)
        return page

    def _set_step(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        self.step_label.setText(f"STEP {index + 1} / {len(STEPS)}")
        self.progress.setValue(index + 1)
        self.previous.setEnabled(index > 0)
        self.next.setText("시작하기" if index == len(STEPS) - 1 else "다음")

    @Slot()
    def _previous(self) -> None:
        self._set_step(self.pages.currentIndex() - 1)

    @Slot()
    def _next(self) -> None:
        index = self.pages.currentIndex()
        if index == len(STEPS) - 1:
            self.accept()
        else:
            self._set_step(index + 1)
