"""Operator-only manual Claude export, import, review, and finalization."""

from pathlib import Path

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLineEdit,
    QMessageBox, QPlainTextEdit, QSpinBox, QVBoxLayout, QWidget,
)

from ..dataset import atomic_json
from .claude import MAX_BATCH_SIZE, ClaudeScoring, PROMPT, batch_upper_bounds
from .packages import JSON_LIMIT, read_blind
from .store import ScoringStore
from .ui import ERRORS, button, label


class ClaudePanel(QWidget):
    def __init__(self, data_root: Path, parent=None):
        super().__init__(parent)
        self.store = ScoringStore(data_root / "scoring" / "scoring.db")
        self.session = None
        self.state = None
        self.setWindowTitle("CLUE · Claude 독립 평가 관리")
        self.resize(840, 650)
        layout = QVBoxLayout(self)
        opening = QHBoxLayout()
        opening.addWidget(button("블라인드 ZIP 열기", self._open))
        self.saved = QComboBox()
        opening.addWidget(self.saved, 1)
        opening.addWidget(button("저장 작업 열기", self._resume))
        layout.addLayout(opening)
        self.status = label("Claude 평가에 사용할 블라인드 ZIP을 여세요.")
        layout.addWidget(self.status)
        layout.addWidget(label(
            "묶음마다 프로젝트 밖에서 새 Claude 시크릿 채팅(Incognito Chat)을 사용하세요. "
            "같은 모델과 표준 프롬프트를 유지하고, 가능한 경우 개인 맞춤 설정과 사용자 지정 스타일을 끄세요. "
            "Claude가 반환한 JSON 원본을 파일로 저장한 뒤 시크릿 채팅을 종료하세요."
        ))
        form = QFormLayout()
        self.size = QSpinBox()
        self.size.setRange(1, MAX_BATCH_SIZE)
        self.size.setValue(MAX_BATCH_SIZE)
        self.size.setToolTip("공통 근거 이미지가 많거나 입력이 길면 묶음당 답변 상한을 줄이세요.")
        form.addRow("묶음당 답변 상한", self.size)
        self.evaluated_at = QLineEdit()
        self.evaluated_at.setPlaceholderText("2026-12-08T20:00:00+09:00")
        form.addRow("해당 결과의 실제 평가 시각 (선택)", self.evaluated_at)
        self.batches = QComboBox()
        form.addRow("발행된 묶음", self.batches)
        layout.addLayout(form)
        self.controls = {}
        for row in (
            (("new", "신규 묶음 ZIP", lambda: self._allocate(False)),
             ("retry", "누락·기술 오류 묶음 ZIP", lambda: self._allocate(True)),
             ("existing", "발행한 묶음 ZIP 다시 저장", self._reexport)),
            (("file", "결과 JSON 파일 열기", self._import_file),
             ("paste", "결과 JSON 붙여넣기", self._import_text),
             ("finalize", "결과 검토 및 확정", self._finalize), ("export", "확정 결과 JSON", self._export)),
        ):
            bar = QHBoxLayout()
            for key, title, action in row:
                widget = button(title, action)
                self.controls[key] = widget
                bar.addWidget(widget)
            layout.addLayout(bar)
        prompt = QHBoxLayout()
        prompt.addWidget(button("표준 프롬프트 복사", lambda: QGuiApplication.clipboard().setText(self._current_prompt())))
        prompt.addWidget(button("표준 프롬프트 파일 저장", self._save_prompt))
        layout.addLayout(prompt)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        layout.addWidget(self.details, 1)
        self._list_saved()
        self._refresh()

    def _list_saved(self):
        self.saved.clear()
        self.saved.addItem("로컬 Claude 작업 선택", None)
        for row in self.store.list_scoring("llm", "claude"):
            self.saved.addItem(f"{row['lecture_title']} · {row['model_name']} · {row['package_id'][:8]}",
                               row["package_id"])

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Claude 평가용 블라인드 ZIP", "", "ZIP (*.zip)")
        if not path:
            return
        try:
            package = read_blind(Path(path))
            if any(row["run_id"] == package.identity["run_id"] for row in self.store.list_scoring("llm", "claude")):
                self.session = ClaudeScoring(self.store, package)
            else:
                dialog = QDialog(self)
                dialog.setWindowTitle("Claude 평가 환경 확정")
                form = QFormLayout(dialog)
                model, version, settings, notes = (QLineEdit() for _ in range(4))
                for heading, widget in (("실제로 사용할 Claude 모델", model), ("정확한 모델 버전 (선택)", version),
                                        ("추가 설정 (선택)", settings), ("평가 특이사항 (선택)", notes)):
                    form.addRow(heading, widget)
                buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
                buttons.accepted.connect(dialog.accept)
                buttons.rejected.connect(dialog.reject)
                form.addRow(buttons)
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    return
                self.session = ClaudeScoring(self.store, package, model_name=model.text(),
                                             model_version=version.text().strip() or None,
                                             settings=settings.text(), notes=notes.text())
                self._list_saved()
            self._refresh()
        except ERRORS as exc:
            self._error(exc)

    def _resume(self):
        if path := self.saved.currentData():
            try:
                self.session = ClaudeScoring(self.store, self.store.load_package(path))
                self._refresh()
            except ERRORS as exc:
                self._error(exc)

    def _refresh(self):
        state = self.session.state() if self.session else None
        self.state = state
        locked = state is not None and state["finalized_at"] is not None
        for name, widget in self.controls.items():
            widget.setEnabled(state is not None and (
                locked if name == "export" else bool(state["batches"]) if name == "existing" else not locked
            ))
        if not state:
            return
        choice = self.batches.currentData()
        self.batches.clear()
        self.batches.addItem("전체 발행 묶음", None)
        counts = self.session.progress(state)
        info = []
        for batch_id, batch in state["batches"].items():
            received = sum(len(i["answer_ids"]) for i in state["imports"] if i["batch_id"] == batch_id)
            text = f"{batch_id[:8]} · {received}/{len(batch['answer_ids'])} · {batch['method']}"
            self.batches.addItem(text, batch_id)
            info.append(text + (f" · 재처리 {batch['reason']}" if batch["retry"] else ""))
        self.batches.setCurrentIndex(max(0, self.batches.findData(choice)))
        self.status.setText(f"{state['lecture_title']} · {state['model_name']} · 프롬프트 v{state['prompt_version']} · "
                            f"{'확정' if locked else '진행 중'} · 발행 답변 {counts['allocated']}/{counts['total']} · "
                            f"수신 {counts['received']} · 채점 {counts['scored']} · "
                            f"근거 부족·누락 {counts['unscorable']} · Claude 처리 실패 {counts['technical_errors']} · "
                            f"미수신 {len(counts['missing'])}")
        missing = [f"{self.session.records[aid]['question_id']}  {aid}" for aid in counts["missing"]]
        unresolved = [f"{row['question_id']}  {aid} · {row['status']} · {row['reason']}"
                      for aid, row in state["results"].items() if row["status"] != "scored" or row["review_required"]]
        self.details.setPlainText("\n".join(("발행 묶음", *info, "", "검토 필요", *unresolved, "", "미수신 답변", *missing)))

    def _allocate(self, retry):
        reason = ""
        if retry:
            reason, accepted = QInputDialog.getText(self, "재처리 사유", "누락, 형식 또는 기술 오류를 기록하세요.")
            if not accepted:
                return
        size = self.size.value()
        text_bound, image_bound = batch_upper_bounds(self.session.records.values(), size)
        if (text_bound > 36_000 or image_bound > MAX_BATCH_SIZE) and QMessageBox.question(
            self, "큰 평가 묶음",
            f"묶음당 입력 상한 추정치는 본문 {text_bound:,}자와 공통 근거 이미지 {image_bound}장입니다. "
            "입력이 길거나 첨부가 많으면 묶음당 답변 상한을 줄이세요. 현재 크기로 계속하시겠습니까?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        path = self._zip_path()
        if not path:
            return
        try:
            batch_ids = self.session.allocate(size, retry=retry, reason=reason)
            self.session.write_batches(path, batch_ids)
            self._refresh()
        except ERRORS as exc:
            self._refresh()
            self._error(exc)

    def _zip_path(self):
        path, _ = QFileDialog.getSaveFileName(self, "Claude 평가 묶음 ZIP 저장",
                                             f"claude_{self.state['run_id'][:8]}.zip", "ZIP (*.zip)")
        return Path(path) if path else None

    def _reexport(self):
        if path := self._zip_path():
            batch = self.batches.currentData()
            try:
                self.session.write_batches(path, (batch,) if batch else tuple(self.state["batches"]))
            except ERRORS as exc:
                self._error(exc)

    def _import_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Claude 결과 JSON", "", "JSON (*.json)")
        if path:
            try:
                with Path(path).open("rb") as handle:
                    self._import_result(handle.read(JSON_LIMIT + 1))
            except ERRORS as exc:
                self._error(exc)

    def _import_text(self):
        value, accepted = QInputDialog.getMultiLineText(self, "Claude 결과 JSON", "Claude의 JSON 객체를 붙여넣으세요.")
        if accepted:
            self._import_result(value)

    def _import_result(self, data):
        try:
            received = self.session.import_response(data, evaluated_at=self.evaluated_at.text().strip() or None)
            self._refresh()
            QMessageBox.information(self, "Claude 결과", f"새 결과 {received}건을 저장했습니다.")
        except (TypeError, RecursionError, *ERRORS) as exc:
            self._error(exc)

    def _finalize(self):
        counts = self.session.progress(self.state)
        if QMessageBox.question(self, "Claude 최종 확정",
                               f"채점 {counts['scored']}/{counts['total']} · 근거 부족·누락 {counts['unscorable']} · "
                               f"Claude 처리 실패 {counts['technical_errors']} · 미수신 {len(counts['missing'])}\n\n"
                               "현재 기록을 확정하고 읽기 전용으로 전환하시겠습니까?") == QMessageBox.StandardButton.Yes:
            try:
                self.session.finalize()
                self._refresh()
            except ERRORS as exc:
                self._error(exc)

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "확정 Claude 결과", f"scores_{self.state['run_id'][:8]}_claude.json",
                                             "JSON (*.json)")
        if path:
            try:
                atomic_json(Path(path), self.session.export())
            except ERRORS as exc:
                self._error(exc)

    def _current_prompt(self):
        return self.session.prompt if self.session else PROMPT

    def _save_prompt(self):
        path, _ = QFileDialog.getSaveFileName(self, "표준 Claude 프롬프트", "claude_prompt.txt", "텍스트 (*.txt)")
        if path:
            try:
                Path(path).write_bytes(self._current_prompt().encode("utf-8"))
            except OSError as exc:
                self._error(exc)

    def _error(self, exc):
        QMessageBox.warning(self, "Claude 평가", str(exc))
