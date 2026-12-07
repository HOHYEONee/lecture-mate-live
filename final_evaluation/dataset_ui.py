"""Dataset editing, validation, and review for the evaluation window."""

from dataclasses import replace
import json
from pathlib import Path

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from .dataset import Dataset, Question, QIDS, RUBRICS, TYPES, atomic_json


class DatasetEditor(QWidget):
    changed = Signal()

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path
        self.dataset = Dataset.draft()
        self.index = 0
        self.loading = False
        self.in_run = False
        self.pending_save = False
        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self.flush)

        layout = QVBoxLayout(self)
        self.editor = QWidget()
        body = QVBoxLayout(self.editor)
        form = QFormLayout()
        self.lecture = [QLineEdit() for _ in range(3)]
        for label, field in zip(("강의 ID", "강의 제목", "강의 파일·주소 (선택)"), self.lecture):
            form.addRow(label, field)
            field.textChanged.connect(self._edit)
        body.addLayout(form)

        bar = QHBoxLayout()
        self.previous = QPushButton("이전 문항")
        self.next = QPushButton("다음 문항")
        self.pick = QComboBox()
        self.pick.addItems(QIDS)
        self.pick.currentIndexChanged.connect(self._pick)
        self.previous.clicked.connect(lambda: self.pick.setCurrentIndex(self.index - 1))
        self.next.clicked.connect(lambda: self.pick.setCurrentIndex(self.index + 1))
        for widget in (self.previous, self.pick, self.next):
            bar.addWidget(widget)
        body.addLayout(bar)
        self.progress = QProgressBar()
        self.progress.setRange(0, 15)
        self.progress.setFormat("작성 완료 %v / %m")
        body.addWidget(self.progress)
        self.counts, self.validation = QLabel(), QLabel()
        self.counts.setWordWrap(True)
        self.validation.setWordWrap(True)
        body.addWidget(self.counts)
        body.addWidget(self.validation)

        self.fields = QWidget()
        fields = QFormLayout(self.fields)
        self.kind = QComboBox()
        self.kind.addItems(("", *TYPES))
        self.reference = QLineEdit()
        self.reference.setPlaceholderText("MM:SS")
        self.follow_up = QCheckBox("이전 문항의 연속 질문")
        self.texts = [self._box() for _ in range(3)]
        fields.addRow("질문 유형", self.kind)
        fields.addRow("참고 강의 시점", self.reference)
        fields.addRow(self.follow_up)
        for label, field in zip(("질문 실행 조건", "질문 원문", "모범답안"), self.texts):
            fields.addRow(label, field)
        self.rubrics = []
        for rubric in RUBRICS:
            group = QWidget()
            group_form = QFormLayout(group)
            group_form.addRow(QLabel(rubric))
            entries = [self._box(40) for _ in range(3)]
            for score, field in enumerate(entries):
                group_form.addRow(f"{score}점", field)
            self.rubrics.append((group, entries))
            fields.addRow(group)
        self.kind.currentTextChanged.connect(self._edit)
        self.reference.textChanged.connect(self._edit)
        self.follow_up.toggled.connect(self._edit)
        body.addWidget(self.fields)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.editor)
        layout.addWidget(scroll)

        actions = QHBoxLayout()
        self.import_button = QPushButton("JSON 불러오기")
        self.export_button = QPushButton("JSON 내보내기")
        self.clone_button = QPushButton("복제하여 새 버전 작성")
        self.review_button = QPushButton("검토 및 확정")
        self.import_button.clicked.connect(self._import)
        self.export_button.clicked.connect(self._export)
        self.clone_button.clicked.connect(self._clone)
        self.review_button.clicked.connect(self._review)
        self.new_button = QPushButton("새 데이터셋")
        self.new_button.clicked.connect(self._new)
        for button in (self.new_button, self.import_button, self.export_button, self.clone_button, self.review_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.save_status = QLabel()
        layout.addWidget(self.save_status)

        warning = None
        try:
            if path.is_file():
                self.dataset = Dataset.from_payload(json.loads(path.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError) as exc:
            warning = f"자동 저장본을 열 수 없습니다. {exc}"
        self._load()
        if warning:
            self.save_status.setText(warning)

    def _box(self, height: int = 58) -> QPlainTextEdit:
        field = QPlainTextEdit()
        field.setFixedHeight(height)
        field.textChanged.connect(self._edit)
        return field

    def _pick(self, index: int) -> None:
        if not self.loading and index >= 0:
            self.index = index
            self._load()

    def _load(self) -> None:
        self.loading = True
        question = self.dataset.questions[self.index]
        for widget, value in zip(self.lecture, (self.dataset.lecture_id, self.dataset.title, self.dataset.source)):
            widget.setText(value)
        self.kind.setCurrentText(question.question_type)
        self.reference.setText(question.reference_time)
        self.follow_up.setChecked(question.follow_up)
        for widget, value in zip(self.texts, (question.trigger_condition, question.question, question.expected_answer)):
            widget.setPlainText(value)
        for (_, group), values in zip(self.rubrics, question.scoring_criteria):
            for widget, value in zip(group, values):
                widget.setPlainText(value)
        self.pick.setCurrentIndex(self.index)
        self._refresh()
        self.loading = False

    def _edit(self) -> None:
        if self.loading or self.dataset.version or self.in_run:
            return
        qid = QIDS[self.index]
        trigger, text, expected = (widget.toPlainText() for widget in self.texts)
        question = Question(qid, self.kind.currentText(), self.reference.text(), trigger, text,
                            self.follow_up.isChecked(), expected, tuple(
                                tuple(widget.toPlainText() for widget in group) for _, group in self.rubrics
                            ))
        questions = list(self.dataset.questions)
        questions[self.index] = question
        lecture_id, title, source = (widget.text().strip() for widget in self.lecture)
        self.dataset = replace(self.dataset, lecture_id=lecture_id, title=title, source=source, questions=tuple(questions))
        self.pending_save = True
        self._refresh()
        self.timer.start()
        self.changed.emit()

    def _refresh(self) -> None:
        errors = self.dataset.errors()
        for pos, qid in enumerate(QIDS):
            self.pick.setItemText(pos, f"{qid} · {'미완료' if qid in errors else '완료'}")
        self.progress.setValue(sum(qid not in errors for qid in QIDS))
        self.counts.setText("  /  ".join(
            f"{kind} {sum(q.question_type == kind for q in self.dataset.questions)}" for kind in TYPES
        ))
        q_errors = errors.get(QIDS[self.index], ())
        lecture_errors = errors.get("강의", ())
        if self.dataset.version:
            self.validation.setText(f"확정 버전 {self.dataset.version[:12]}")
        else:
            self.validation.setText("확인할 항목 · " + ", ".join((*lecture_errors, *q_errors))
                                    if lecture_errors or q_errors else "현재 문항 작성 완료")
        locked = bool(self.dataset.version) or self.in_run
        self.fields.setEnabled(not locked)
        for widget in self.lecture:
            widget.setReadOnly(locked)
        self.follow_up.setEnabled(self.index > 0 and not locked)
        self.previous.setEnabled(self.index > 0)
        self.next.setEnabled(self.index < len(QIDS) - 1)
        self.review_button.setEnabled(not errors and not locked)
        for widget in (self.import_button, self.clone_button, self.new_button):
            widget.setEnabled(not self.in_run)
        generate = self.kind.currentText() == TYPES[2]
        for index, (widget, _) in enumerate(self.rubrics):
            widget.setVisible((index != 0) == generate)

    def flush(self) -> bool:
        self.timer.stop()
        if not self.pending_save and self.path.exists():
            return True
        try:
            atomic_json(self.path.parent / "datasets" / f"{self.dataset.draft_id}.json", self.dataset.payload())
            atomic_json(self.path, self.dataset.payload())
        except OSError as exc:
            self.save_status.setText(f"자동 저장 실패 · {exc}")
            return False
        self.save_status.setText("자동 저장 완료")
        self.pending_save = False
        return True

    def _replace(self, dataset: Dataset) -> None:
        if not self.flush():
            return
        self.dataset = dataset
        self.index = 0
        self.pending_save = True
        self._load()
        self.flush()
        self.changed.emit()

    def _import(self) -> None:
        drafts = self.path.parent / "datasets"
        name, _ = QFileDialog.getOpenFileName(self, "평가 데이터셋 불러오기",
                                              str(drafts if drafts.is_dir() else self.path.parent), "JSON (*.json)")
        if not name:
            return
        try:
            self._replace(Dataset.from_payload(json.loads(Path(name).read_text(encoding="utf-8-sig"))))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "데이터셋을 열 수 없습니다", str(exc))

    def _export(self) -> None:
        name, _ = QFileDialog.getSaveFileName(self, "데이터셋 내보내기", "clue_dataset.json", "JSON (*.json)")
        if name:
            try:
                atomic_json(Path(name), self.dataset.payload())
            except OSError as exc:
                QMessageBox.warning(self, "내보내기 실패", str(exc))

    def _clone(self) -> None:
        self._replace(self.dataset.clone())

    def _new(self) -> None:
        self._replace(Dataset.draft())

    def _review(self) -> None:
        dataset = self.dataset.finalize()
        dialog = QDialog(self)
        dialog.setWindowTitle("강의 및 Q01~Q15 최종 검토")
        dialog.resize(760, 620)
        layout = QVBoxLayout(dialog)
        rows = [f"{dataset.lecture_id} · {dataset.title}\n{dataset.source}"]
        for q in dataset.questions:
            lines = [f"{q.question_id} · {q.question_type} · {q.reference_time}",
                     "연속 질문" if q.follow_up else "일반 질문", f"실행 조건   {q.trigger_condition}",
                     f"질문   {q.question}", f"모범답안   {q.expected_answer}"]
            for label, scores in zip(RUBRICS, q.scoring_criteria):
                if any(v.strip() for v in scores):
                    lines.append(label + "\n" + "\n".join(f"  {i}점   {value}" for i, value in enumerate(scores)))
            rows.append("\n".join(lines))
        preview = QPlainTextEdit("\n\n".join(rows))
        preview.setReadOnly(True)
        layout.addWidget(preview)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        actions.button(QDialogButtonBox.StandardButton.Ok).setText("이 버전 확정")
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        layout.addWidget(actions)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._replace(dataset)
