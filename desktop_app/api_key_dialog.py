"""CLUE's shared OpenAI API key entry dialog."""

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton

from .settings import save_openai_api_key
from .styles import ClueDialog, DIALOG_STYLE


class ApiKeyDialog(ClueDialog):
    SHOW_GUIDE = 2

    def __init__(self, parent, *, offer_guide: bool = False, issue: str = "", saved: bool = False) -> None:
        super().__init__(parent, "OpenAI API 키 설정")
        self.setObjectName("apiKeyDialog")
        self.setStyleSheet(DIALOG_STYLE + """
            QLineEdit { background: #f6f8fc; color: #20242b; border: 1px solid #cbd5e1;
                        border-radius: 9px; padding: 9px 12px; }
            QLineEdit:focus { border-color: #416fe0; }
            QLabel#apiKeyError { color: #a32626; }
        """)
        layout = self.content
        self.add_heading("OpenAI API 키 설정")
        detail = QLabel("이 PC에 OpenAI API 키가 저장되어 있습니다." if saved else
                        "강의 중 AI에 질문하려면 이 PC에서 사용할 OpenAI API 키를 입력하세요.")
        detail.setWordWrap(True)
        layout.addWidget(detail)

        self.key_input = QLineEdit()
        self.key_input.setAccessibleName("OpenAI API 키")
        self.key_input.setPlaceholderText("OpenAI API 키")
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)
        layout.addWidget(self.key_input)
        self.error = QLabel(issue)
        self.error.setObjectName("apiKeyError")
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        self.error.setVisible(bool(issue))
        layout.addWidget(self.error)

        layout.addStretch()
        footer = QHBoxLayout()
        if offer_guide:
            guide = QPushButton("사용 안내")
            guide.clicked.connect(lambda: self.done(self.SHOW_GUIDE))
            footer.addWidget(guide)
        footer.addStretch()
        cancel = QPushButton("닫기" if saved else "취소")
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        self.save_button = QPushButton("저장")
        self.save_button.setObjectName("clueDialogPrimary")
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self._save)
        footer.addWidget(self.save_button)
        layout.addLayout(footer)
        if saved:
            self.key_input.hide()
            self.save_button.hide()
            self.change_button = QPushButton("키 변경")
            self.change_button.setObjectName("clueDialogPrimary")
            self.change_button.setDefault(True)
            footer.addWidget(self.change_button)

            def show_key_input() -> None:
                self.change_button.hide()
                detail.setText("새 OpenAI API 키를 입력하세요.")
                self.key_input.show()
                self.save_button.show()
                self.save_button.setDefault(True)
                self.key_input.setFocus()

            self.change_button.clicked.connect(show_key_input)
        else:
            self.key_input.setFocus()

    @Slot()
    def _save(self) -> None:
        try:
            save_openai_api_key(self.key_input.text())
        except ValueError as exc:
            self.error.setText(str(exc))
        except OSError:
            self.error.setText("API 키를 저장할 수 없습니다. 설치 폴더의 쓰기 권한을 확인하세요.")
        else:
            self.key_input.clear()
            self.accept()
            return
        self.error.show()
        self.key_input.setFocus()
