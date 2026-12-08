"""Shared desktop widget styles."""

from PySide6.QtWidgets import QDialog, QLabel, QScrollBar, QVBoxLayout


DIALOG_STYLE = """
    QDialog { background: #ffffff; }
    QLabel#clueDialogTitle { font-size: 23px; font-weight: 700; color: #20242b; }
    QPushButton#clueDialogPrimary {
        background: #416fe0; color: white; border: none; border-radius: 9px; padding: 8px 16px;
    }
    QPushButton#clueDialogPrimary:hover { background: #365fca; }
"""


class ClueDialog(QDialog):
    def __init__(self, parent, title: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setStyleSheet(DIALOG_STYLE)
        self.setFixedSize(530, 380)
        self.content = QVBoxLayout(self)
        self.content.setContentsMargins(26, 24, 26, 24)
        self.content.setSpacing(14)

    def add_heading(self, text: str) -> None:
        heading = QLabel(text)
        heading.setObjectName("clueDialogTitle")
        self.content.addWidget(heading)


def style_vertical_scrollbar(scrollbar: QScrollBar) -> None:
    scrollbar.setFixedWidth(6)
    scrollbar.setStyleSheet("""
        QScrollBar:vertical { width:6px; background:transparent; margin:0; border:none; }
        QScrollBar::handle:vertical { min-height:24px; background:#cbd5e1; border-radius:3px; border:none; }
        QScrollBar::handle:vertical:hover { background:#94a3b8; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; border:none; background:transparent; }
        QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical { width:0; height:0; border:none; background:transparent; }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:transparent; }
    """)
