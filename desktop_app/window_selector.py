"""Dialog for choosing a running window to capture."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout,
)

from .styles import style_vertical_scrollbar


class WindowSelectionDialog(QDialog):
    def __init__(self, windows: list[tuple[int, str]], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("프로그램 창 선택")
        self.setObjectName("windowSelectionDialog")
        self.resize(530, 380)
        self.setMinimumSize(410, 300)
        self.setStyleSheet("""
            QDialog#windowSelectionDialog { background: #ffffff; }
            QLabel#windowSelectionTitle { font-size: 23px; font-weight: 700; color: #20242b; }
            QLabel#windowSelectionHelp { color: #52647c; }
            QListWidget { background: #f6f8fc; border: 1px solid #e2e8f0; border-radius: 12px;
                          padding: 5px; outline: none; }
            QListWidget::item { color: #20242b; padding: 8px 10px; border-radius: 6px; }
            QListWidget::item:hover { background: #edf2fb; }
            QListWidget::item:selected { background: #dce6ff; color: #20242b; }
            QPushButton#windowSelectionConfirm { background: #416fe0; color: white; border: none; }
            QPushButton#windowSelectionConfirm:hover { background: #365fca; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 24)
        layout.setSpacing(14)
        title = QLabel("프로그램 창 선택")
        title.setObjectName("windowSelectionTitle")
        help_text = QLabel("캡처할 강의나 프로그램 창을 선택하세요.")
        help_text.setObjectName("windowSelectionHelp")
        help_text.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(help_text)

        self.window_list = QListWidget()
        self.window_list.setAccessibleName("캡처할 프로그램 창")
        self.window_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        style_vertical_scrollbar(self.window_list.verticalScrollBar())
        self.window_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.window_list.setUniformItemSizes(True)
        for hwnd, name in windows:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, hwnd)
            item.setToolTip(name)
            self.window_list.addItem(item)
        self.window_list.setCurrentRow(0)
        self.window_list.itemActivated.connect(self.accept)
        layout.addWidget(self.window_list, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("취소")
        cancel.clicked.connect(self.reject)
        choose = QPushButton("선택")
        choose.setObjectName("windowSelectionConfirm")
        choose.setDefault(True)
        choose.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(choose)
        layout.addLayout(buttons)
        self.window_list.setFocus()

    def selected_window(self) -> tuple[int, str]:
        item = self.window_list.currentItem()
        return int(item.data(Qt.ItemDataRole.UserRole)), item.text()
