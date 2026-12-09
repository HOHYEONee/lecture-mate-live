"""Open and export saved runs, and enter manually measured Hovie results."""

import json
from pathlib import Path
import sqlite3

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from .dataset import QIDS, atomic_json
from .hovie import NOTE_READY, read_recorder_file
from .storage import DB_NAME, LABELS, RunStore, available_after_cutoff, read_run, read_run_header


class ResultsTab(QWidget):
    def __init__(self, sessions: Path) -> None:
        super().__init__()
        self.sessions = sessions
        self.folder = None
        self.active_folder = None
        self.record = None
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.runs = QComboBox()
        self.runs.currentIndexChanged.connect(self._load)
        refresh = QPushButton("목록 새로 고침")
        refresh.clicked.connect(self.refresh)
        self.export = QPushButton("원본 결과 JSON 내보내기")
        self.export.clicked.connect(self._export)
        self.hovie = QPushButton("Hovie 수동 등록")
        self.hovie.clicked.connect(self._hovie)
        self.hovie_import = QPushButton("Hovie Recorder JSON 가져오기")
        self.hovie_import.clicked.connect(self._import_hovie)
        for widget in (self.runs, refresh, self.export, self.hovie_import, self.hovie):
            bar.addWidget(widget)
        layout.addLayout(bar)
        scoring = QHBoxLayout()
        self.packages = QPushButton("평가 ZIP 내보내기")
        human = QPushButton("블라인드 채점")
        claude = QPushButton("Claude 평가 관리")
        self.packages.clicked.connect(self._packages)
        human.clicked.connect(self._human_scoring)
        claude.clicked.connect(self._claude_scoring)
        for widget in (self.packages, human, claude):
            scoring.addWidget(widget)
        layout.addLayout(scoring)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.questions = QComboBox()
        self.questions.addItems(QIDS)
        self.questions.currentIndexChanged.connect(self._render)
        layout.addWidget(self.questions)
        views = QTabWidget()
        self.answers, self.details = QPlainTextEdit(), QPlainTextEdit()
        for name, widget in (("답변", self.answers), ("지표·사용한 맥락", self.details)):
            widget.setReadOnly(True)
            views.addTab(widget, name)
        layout.addWidget(views)
        self.refresh()

    def refresh(self, selected=None) -> None:
        selected = selected or self.folder
        files = sorted(self.sessions.glob(f"*/{DB_NAME}"), key=lambda p: p.stat().st_mtime, reverse=True)
        self.runs.blockSignals(True)
        self.runs.clear()
        for path in files:
            try:
                run = read_run_header(path.parent)
                dataset = run["dataset"]
                name = f"{dataset['lecture_id']} · {run['started_at'][:19].replace('T', ' ')} UTC · {path.parent.name[:8]}"
            except Exception:
                name = f"읽기 오류 · {path.parent.name}"
            self.runs.addItem(name, str(path.parent))
        index = self.runs.findData(str(selected))
        self.runs.setCurrentIndex(max(0, index))
        self.runs.blockSignals(False)
        self._load()

    def _load(self) -> None:
        path = self.runs.currentData()
        self.folder = Path(path) if path else None
        self.record = None
        if self.folder is not None:
            try:
                self.record = read_run(self.folder)
            except Exception as exc:
                self.status.setText(f"저장된 결과를 읽을 수 없습니다. {type(exc).__name__}")
        else:
            self.status.setText("저장된 평가 실행이 없습니다.")
        self._render()

    def _render(self) -> None:
        qid = self.questions.currentText()
        self.export.setEnabled(self.record is not None)
        self.hovie.setEnabled(self.record is not None)
        self.hovie_import.setEnabled(self.record is not None)
        self.packages.setEnabled(self.record is not None)
        if self.record is None:
            self.answers.clear()
            self.details.clear()
            return
        run = self.record
        dataset_question = run["dataset"]["questions"][max(0, self.questions.currentIndex())]
        status = {"running": "진행 중", "completed": "내부 평가 완료", "interrupted": "평가 중단"}.get(
            run["status"], run["status"]
        )
        if run["status"] == "running" and self.folder != self.active_folder:
            status = "비정상 종료 · 맥락을 다시 이어갈 수 없습니다"
        self.status.setText(f"{status}  /  내부 답변 {sum(row['status'] == 'saved' for row in run['conditions'])}/75"
                            f"  /  Hovie 노트 갱신 {sum(row['variant'] == NOTE_READY for row in run['hovie'])}/15"
                            f"  /  버전 {run['dataset']['version'][:12]}")
        question = next((row for row in run["questions"] if row["question_id"] == qid), None)
        conditions = [row for row in run["conditions"] if row["question_id"] == qid]
        hovie = [row for row in run["hovie"] if row["question_id"] == qid]
        answer_rows = [f"{qid} · {dataset_question['question']}"]
        for row in conditions:
            result = row["result"] or {}
            answer_rows.append(f"{LABELS[row['condition_id']]} · {row['status']}\n{result.get('answer') or result.get('error_code') or ''}")
        for row in hovie:
            variant = {NOTE_READY: "Hovie · 노트 갱신", "base_5s": "Hovie · 이전 5초 조건",
                       "additional_30s": "Hovie · 이전 30초 조건"}[row["variant"]]
            answer_rows.append(f"{variant}\n{row['record']['answer'] or '답변 실패'}")
        self.answers.setPlainText("\n\n".join(answer_rows))
        ids = {row["answer_id"] for row in conditions}
        self.details.setPlainText(json.dumps(
            {"question": summarize_snapshot(question, run["availability"]), "conditions": conditions,
             "hovie": hovie, "attempts": [a for a in run["attempts"] if a["answer_id"] in ids]},
            indent=2, ensure_ascii=False,
        ))

    def _export(self) -> None:
        name, _ = QFileDialog.getSaveFileName(self, "원본 결과 JSON 내보내기",
                                              f"clue_evaluation_{self.record['run_id'][:8]}.json", "JSON (*.json)")
        if name:
            try:
                atomic_json(Path(name), read_run(self.folder))
            except (OSError, ValueError, sqlite3.Error) as exc:
                QMessageBox.warning(self, "내보내기 실패", str(exc))

    def _hovie(self) -> None:
        dialog = HovieDialog(self.record, max(0, self.questions.currentIndex()), self.folder, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._load()

    def _import_hovie(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Hovie Recorder 결과 선택", "", "JSON (*.json)")
        if not name:
            return
        store = RunStore(self.folder)
        try:
            payload = read_recorder_file(Path(name))
            plan = store.import_hovie_recorder(payload, preview=True)
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Recorder JSON 확인 실패", str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Hovie Recorder 가져오기 미리보기")
        dialog.resize(670, 430)
        layout = QVBoxLayout(dialog)
        details = QPlainTextEdit(plan.text())
        details.setReadOnly(True)
        layout.addWidget(details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        if plan.can_import:
            accept = buttons.addButton(f"{len(plan.records)}문항 등록", QDialogButtonBox.ButtonRole.AcceptRole)
            accept.clicked.connect(dialog.accept)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                done = store.import_hovie_recorder(payload)
                self._load()
                QMessageBox.information(self, "Hovie Recorder 가져오기", f"{len(done.records)}문항을 저장했습니다.")
            except (OSError, ValueError, sqlite3.Error) as exc:
                QMessageBox.warning(self, "Recorder JSON 저장 실패", str(exc))

    def _packages(self) -> None:
        from .scoring.package_ui import PackageDialog

        try:
            PackageDialog(self.folder, self.sessions.parent, self.record, self).exec()
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "패키지 도구 열기 실패", str(exc))

    def _human_scoring(self) -> None:
        from .scoring.ui import HumanScoringPanel

        self._open_scoring_panel(HumanScoringPanel, "CLUE · 인간 블라인드 채점")

    def _claude_scoring(self) -> None:
        from .scoring.claude_ui import ClaudePanel

        self._open_scoring_panel(ClaudePanel, "CLUE · Claude 독립 평가 관리")

    def _open_scoring_panel(self, panel, title) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(1050, 820)
        try:
            QVBoxLayout(dialog).addWidget(panel(self.sessions.parent, dialog))
            dialog.exec()
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Scoring Mode 열기 실패", str(exc))


def summarize_snapshot(question, availability):
    if question is None:
        return None
    snapshot = question["snapshot"]
    return {**question, "snapshot": {
        **snapshot, "chunks": [{k: v for k, v in c.items() if k != "embedding"} for c in snapshot["chunks"]],
        "available_after_cutoff": available_after_cutoff(snapshot, availability),
    }}


class HovieDialog(QDialog):
    def __init__(self, run, index, folder, parent) -> None:
        super().__init__(parent)
        self.run, self.store = run, RunStore(folder)
        self.setWindowTitle("Hovie 외부 평가")
        self.resize(650, 440)
        form = QFormLayout(self)
        self.question = QComboBox()
        self.question.addItems(QIDS)
        self.question.setCurrentIndex(index)
        self.text = QLabel()
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setWordWrap(True)
        self.answer, self.notes = QPlainTextEdit(), QPlainTextEdit()
        self.first, self.total, self.wait = QLineEdit(), QLineEdit(), QLineEdit()
        self.failed = QCheckBox("답변 실패")
        self.instructions = QLabel()
        self.instructions.setWordWrap(True)
        for title, widget in (
            ("문항", self.question), ("질문·실행 조건", self.text),
            ("답변 원문", self.answer), ("첫 응답 시간 (초)", self.first), ("전체 응답 시간 (초)", self.total),
            ("질문 전 실제 대기 (초)", self.wait), ("특이사항", self.notes), ("", self.failed),
            ("", self.instructions),
        ):
            form.addRow(title, widget)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        form.addWidget(buttons)
        self.question.currentIndexChanged.connect(self._fill)
        self._fill()

    def _fill(self) -> None:
        q = self.run["dataset"]["questions"][self.question.currentIndex()]
        self.text.setText(f"{q['question_type']} · {q['reference_time']}\n{q['trigger_condition']}\n{q['question']}")
        qid = q["question_id"]
        entry = next((x["record"] for x in self.run["hovie"]
                      if x["question_id"] == qid and x["variant"] == NOTE_READY), {})
        self.answer.setPlainText(entry.get("answer", ""))
        self.notes.setPlainText(entry.get("notes", ""))
        self.failed.setChecked(entry.get("failed", False))
        for field, key in ((self.first, "first_response_s"), (self.total, "total_response_s"), (self.wait, "question_wait_s")):
            value = entry.get(key)
            field.setText("" if value is None else str(value))
        self.instructions.setText("연속 질문에서는 추가 갱신이 없으면 질문 전 대기를 비워두세요." if q["follow_up"]
                                  else "정지 시점의 노트 작성 완료 후 질문하세요. 확인하지 못한 시간은 비워두세요.")

    def _save(self) -> None:
        try:
            numbers = tuple(float(field.text()) if field.text().strip() else None
                            for field in (self.first, self.total, self.wait))
            self.store.save_hovie(self.question.currentText(), NOTE_READY, self.answer.toPlainText(),
                                  *numbers, self.notes.toPlainText(), self.failed.isChecked())
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Hovie 기록 저장 실패", str(exc))
            return
        self.accept()
