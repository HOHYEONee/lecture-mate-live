"""Shared desktop widget styles."""

from PySide6.QtWidgets import QScrollBar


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
