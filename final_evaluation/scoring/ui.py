"""Qt-only human scoring interface for the independent offline entry point."""

from pathlib import Path
import sqlite3

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QPixmap, QTextDocument
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QTextBrowser, QVBoxLayout, QWidget,
)

from ..dataset import RUBRICS, atomic_json
from .packages import TEAM, read_blind
from .store import HumanScoring, ScoringStore, components

ERRORS = (ValueError, OSError, sqlite3.Error)
TEXT_FORMAT = Qt.TextFormat.PlainText


def label(text: str = "") -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(TEXT_FORMAT)
    widget.setWordWrap(True)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return widget


def team_picker() -> QComboBox:
    picker = QComboBox()
    picker.addItem("팀원 선택", None)
    for member_id, name in TEAM.items():
        picker.addItem(name, member_id)
    return picker


def button(text, callback) -> QPushButton:
    widget = QPushButton(text)
    widget.clicked.connect(callback)
    return widget


class SafeAnswer(QTextBrowser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.document().setMarkdown(text, QTextDocument.MarkdownFeature.MarkdownDialectGitHub |
                                    QTextDocument.MarkdownFeature.MarkdownNoHTML)
        self.setMinimumHeight(138)

    def loadResource(self, _kind, _url):  # noqa: N802 - Qt virtual
        return QByteArray()


class ScoreCard(QGroupBox):
    def __init__(self, number, question, answer, rating, locked, save, show_original):
        super().__init__(f"답변 {number}")
        self.answer_id = answer["answer_id"]
        layout = QVBoxLayout(self)
        text = answer["answer"]
        layout.addWidget(SafeAnswer(text or "기록된 답변 없음"))
        layout.addWidget(button("원문 펼치기", lambda: show_original(f"답변 {number} 원문", text)))
        scores = rating.get("scores", {})
        self.groups = {}
        form = QFormLayout()
        needed = components(question)
        titles = ("정확성",) if len(needed) == 1 else RUBRICS[1:]
        for key, title in zip(needed, titles):
            row = QHBoxLayout()
            group = QButtonGroup(self)
            self.groups[key] = group
            for score in range(3):
                control = QPushButton(f"{score}점")
                control.setCheckable(True)
                control.setChecked(scores.get(key) == score)
                control.setEnabled(not locked)
                control.clicked.connect(lambda _checked=False, k=key, v=score: save(self.answer_id, score_key=k, score=v))
                group.addButton(control, score)
                row.addWidget(control)
            form.addRow(title, row)
        layout.addLayout(form)
        self.note = QPlainTextEdit(rating.get("note", ""))
        self.note.setPlaceholderText("평가 메모 (선택)")
        self.note.setMaximumHeight(64)
        self.note.setReadOnly(locked)
        self.note.textChanged.connect(lambda: save(self.answer_id, note=self.note.toPlainText()))
        layout.addWidget(self.note)
        self.completion = label()
        layout.addWidget(self.completion)
        self.update_completion(rating, len(needed))

    def update_completion(self, rating, count):
        total = rating.get("total_score")
        self.completion.setText(f"채점 완료 · {total}/{2 * count}점" if total is not None
                                else f"미채점 항목 {count - len(rating.get('scores', {}))}개")


class HumanScoringPanel(QWidget):
    def __init__(self, data_root: Path, parent=None):
        super().__init__(parent)
        self.store = ScoringStore(data_root / "scoring" / "scoring.db")
        self.session = None
        self.state = None
        self.cards = []
        self.setWindowTitle("CLUE · 인간 블라인드 채점")
        self.resize(1050, 820)

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.evaluator = team_picker()
        self.bound_profile = self.store.human_profile()
        if self.bound_profile:
            self.evaluator.setCurrentIndex(self.evaluator.findData(self.bound_profile))
        self.open = button("블라인드 ZIP 열기", self._import)
        self.saved = QComboBox()
        self.resume = button("이어서 채점", self._resume)
        self.close_session = button("채점 닫기", self._close_session)
        for widget in (self.evaluator, self.open, self.saved, self.resume, self.close_session):
            header.addWidget(widget)
        layout.addLayout(header)
        self.evaluator.currentIndexChanged.connect(self._list_saved)
        self.saved.currentIndexChanged.connect(self._controls)
        self.status = label("평가자를 선택한 뒤 받은 블라인드 ZIP을 여세요.")
        layout.addWidget(self.status)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll, 1)
        self.progress = label()
        layout.addWidget(self.progress)
        self.save_status = label()
        layout.addWidget(self.save_status)
        footer = QHBoxLayout()
        self.previous = button("이전 문항", lambda: self._move(-1))
        self.next = button("다음 문항", lambda: self._move(1))
        self.review = button("채점 검토 및 확정", self._review)
        self.export = button("확정 채점 JSON 내보내기", self._export)
        for widget in (self.previous, self.next, self.review, self.export):
            footer.addWidget(widget)
        layout.addLayout(footer)
        self._list_saved()

    def _controls(self):
        active = self.session is not None
        self.evaluator.setEnabled(not active and self.bound_profile is None)
        self.open.setEnabled(not active and bool(self.evaluator.currentData()))
        self.saved.setEnabled(not active)
        self.resume.setEnabled(not active and bool(self.saved.currentData()))
        self.close_session.setEnabled(active)
        self.scroll.setVisible(active)
        if not active:
            for widget in (self.previous, self.next, self.review, self.export):
                widget.setEnabled(False)

    def _list_saved(self):
        self.saved.clear()
        self.saved.addItem("로컬 채점 선택", None)
        if eid := self.bound_profile:
            for row in self.store.list_scoring("human", eid):
                title = row["lecture_title"]
                version = row["dataset_version"][:10]
                self.saved.addItem(f"{title} · {version} · {row['run_id'][:8]}", row["package_id"])
        self._controls()

    def _open_package(self, package):
        self.session = HumanScoring(self.store, package, self.evaluator.currentData(), bind_profile=True)
        self.bound_profile = self.session.evaluator_id
        self._render()

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "블라인드 채점 ZIP", "", "ZIP (*.zip)")
        if path:
            try:
                self._open_package(read_blind(Path(path)))
            except ERRORS as exc:
                QMessageBox.warning(self, "채점 시작 실패", str(exc))

    def _resume(self):
        try:
            self._open_package(self.store.load_package(self.saved.currentData()))
        except ERRORS as exc:
            QMessageBox.warning(self, "채점 열기 실패", str(exc))

    def _close_session(self):
        self.session = self.state = None
        self.cards.clear()
        self.scroll.setWidget(QWidget())
        self.status.setText("평가자를 선택한 뒤 받은 블라인드 ZIP을 여세요.")
        self.progress.clear()
        self.save_status.clear()
        self._list_saved()

    def _render(self, index=None):
        self.state = self.session.state()
        state, package = self.state, self.session.package
        if index is not None:
            state["current"] = index
        question = package.questions[state["current"]]
        locked = state["finalized_at"] is not None
        self.status.setText(f"{package.manifest['lecture_title']} · {state['lecture_id']} · "
                            f"평가자 {state['evaluator_name']} · 버전 {state['dataset_version'][:12]} · "
                            f"{question['question_id']} / Q15")
        page = QWidget()
        content = QVBoxLayout(page)
        prompt = QGroupBox("문항")
        heading = QVBoxLayout(prompt)
        heading.addWidget(label(f"{question['question_type']} · 참고 시점 {question['reference_time']}"
                                + (" · 연속 질문" if question["follow_up"] else "")))
        heading.addWidget(label(question["question"]))
        heading.addWidget(label(f"실행 조건   {question['trigger_condition']}"))
        content.addWidget(prompt)

        rubric = QGroupBox("모범답안과 채점 기준")
        rubric_layout = QVBoxLayout(rubric)
        rubric_layout.addWidget(label(question["expected_answer"]))
        for name, scores in zip(RUBRICS, question["scoring_criteria"]):
            if any(scores):
                rubric_layout.addWidget(label(name + "\n" + "\n".join(f"{i}점   {v}" for i, v in enumerate(scores))))
        content.addWidget(rubric)

        common = question["evidence"]
        if common["images"] or common["text"]:
            box = QGroupBox("공통 근거")
            evidence = QVBoxLayout(box)
            if common["text"]:
                evidence.addWidget(label(common["text"]))
            for index, asset in enumerate(common["images"], 1):
                pixmap = QPixmap()
                pixmap.loadFromData(package.assets[asset], "PNG")
                image = QLabel()
                image.setPixmap(pixmap.scaled(540, 320, Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.SmoothTransformation))
                evidence.addWidget(image)
                evidence.addWidget(button(f"근거 이미지 {index} 확대", lambda _checked=False, p=pixmap: self._image(p)))
            content.addWidget(box)

        answers = {a["answer_id"]: a for a in question["answers"]}
        grid = QGridLayout()
        self.cards = []
        for slot, aid in enumerate(state["orders"][question["question_id"]]):
            card = ScoreCard(slot + 1, question, answers[aid], state["ratings"].get(aid, {}), locked,
                             self._save, self._original)
            self.cards.append(card)
            grid.addWidget(card, slot // 2, slot % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        content.addLayout(grid)
        self.scroll.setWidget(page)
        self._update_progress()
        self._controls()

    def _update_progress(self):
        state = self.state
        progress = self.session.progress(state)
        qid = self.session.package.questions[state["current"]]["question_id"]
        count = len(state["orders"][qid])
        done = progress["by_question"][qid]
        locked = state["finalized_at"] is not None
        self.progress.setText(f"문항 {progress['questions']}/15 · 답변 {progress['answers']}/{progress['total']} · "
                              f"현재 문항 {done}/{count} · 미채점 항목 {progress['missing']}개")
        self.save_status.setText(("최종 확정 · " if locked else "저장 완료 · ") + state["updated_at"])
        self.previous.setEnabled(state["current"] > 0)
        self.next.setEnabled(state["current"] < 14 and (locked or done == count))
        self.review.setEnabled(not locked)
        self.export.setEnabled(locked)

    def _save(self, answer_id, **kwargs):
        q = self.session.package.questions[self.state["current"]]
        try:
            self.session.rate(q["question_id"], answer_id, **kwargs)
            self.state = self.session.state()
            for card in self.cards:
                if card.answer_id == answer_id:
                    card.update_completion(self.state["ratings"][answer_id], len(components(q)))
            self._update_progress()
        except ERRORS as exc:
            self._render()
            self.save_status.setText(f"저장 실패 · {exc}")

    def _move(self, direction):
        try:
            if self.state["finalized_at"]:
                self._render(self.state["current"] + direction)
            else:
                self.session.move(direction)
                self._render()
        except ERRORS as exc:
            self.save_status.setText(str(exc))

    def _review(self):
        summary = self.session.progress(self.state)
        message = (f"{self.state['lecture_title']} · {self.state['evaluator_name']}\n"
                   f"데이터셋 {self.state['dataset_version']}\n\n"
                   f"완료 문항 {summary['questions']}/15\n완료 답변 {summary['answers']}/{summary['total']}\n"
                   f"미채점 항목 {summary['missing']}개")
        if summary["missing"]:
            QMessageBox.information(self, "채점 검토", message)
            return
        if QMessageBox.question(self, "독립 채점 최종 확정", message + "\n\n확정하면 기록이 읽기 전용으로 전환됩니다.") == QMessageBox.StandardButton.Yes:
            try:
                self.session.finalize()
                self._render()
            except ERRORS as exc:
                QMessageBox.warning(self, "확정 실패", str(exc))

    def _export(self):
        name = f"scores_{self.state['run_id'][:8]}_{self.state['evaluator_id']}.json"
        path, _ = QFileDialog.getSaveFileName(self, "인간 채점 결과", name, "JSON (*.json)")
        if path:
            try:
                atomic_json(Path(path), self.session.export())
            except ERRORS as exc:
                QMessageBox.warning(self, "채점 결과 내보내기 실패", str(exc))

    def _original(self, title, text):
        from PySide6.QtWidgets import QDialog

        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(820, 640)
        layout = QVBoxLayout(dialog)
        original = QPlainTextEdit(text)
        original.setReadOnly(True)
        layout.addWidget(original)
        dialog.exec()

    def _image(self, pixmap):
        from PySide6.QtWidgets import QDialog

        dialog = QDialog(self)
        dialog.setWindowTitle("공통 근거 이미지")
        dialog.resize(950, 650)
        layout = QVBoxLayout(dialog)
        scroll = QScrollArea()
        image = QLabel()
        image.setPixmap(pixmap)
        scroll.setWidget(image)
        layout.addWidget(scroll)
        dialog.exec()
