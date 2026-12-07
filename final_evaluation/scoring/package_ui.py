"""Author common evidence and export original or blind packages from STEP 1."""

from pathlib import Path

from PySide6.QtCore import QByteArray, QBuffer, QIODevice
from PySide6.QtGui import QImage, QImageReader, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QMessageBox,
    QPlainTextEdit, QVBoxLayout,
)

from ..dataset import QIDS
from ..storage import read_run
from .packages import (
    MAX_IMAGES, Evidence, build_blind, evidence_png, missing_hovie_additional, session_image,
    write_blind, write_original,
)
from .store import ScoringStore
from .ui import ERRORS, button, label, team_picker


def load_image(path: Path) -> bytes:
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    bounds = reader.size()
    if not bounds.isValid() or bounds.width() * bounds.height() > 12_000_000 or max(
        bounds.width(), bounds.height()
    ) > 8192:
        raise ValueError("이미지를 읽을 수 없거나 근거 이미지의 해상도 제한을 초과했습니다.")
    source = reader.read()
    if source.isNull():
        raise ValueError("근거 이미지를 디코딩할 수 없습니다.")
    clean = QImage(source.size(), QImage.Format.Format_RGB32)
    clean.fill(0xFFFFFFFF)
    painter = QPainter(clean)
    painter.drawImage(0, 0, source)
    painter.end()
    data = QByteArray()
    handle = QBuffer(data)
    handle.open(QIODevice.OpenModeFlag.WriteOnly)
    if not clean.save(handle, "PNG"):
        raise ValueError("근거 이미지를 PNG로 저장할 수 없습니다.")
    return evidence_png(bytes(data), strip_metadata=True)


class PackageDialog(QDialog):
    def __init__(self, folder: Path, data_root: Path, run: dict, parent=None):
        super().__init__(parent)
        self.folder, self.run = folder, run
        self.store = ScoringStore(data_root / "scoring" / "scoring.db")
        self.run_id = run["run_id"]
        self.setWindowTitle("평가 결과 패키지")
        self.resize(600, 320)
        form = QFormLayout(self)
        form.addRow(label(f"{run['dataset']['title']} · {run['dataset']['lecture_id']}"))
        self.owner = team_picker()
        found = self.owner.findData(self.store.owner(self.run_id))
        self.owner.setCurrentIndex(max(0, found))
        form.addRow("강의 담당자", self.owner)
        self.question = QComboBox()
        self.question.addItems(QIDS)
        form.addRow("공통 근거 문항", self.question)
        form.addRow(button("문항 근거 편집", self._evidence))
        form.addRow(button("블라인드 채점용 ZIP 저장", lambda: self._export(blind=True)))
        form.addRow(button("팀장용 원본 결과 ZIP 저장", lambda: self._export(blind=False)))
        self.status = label("공식 블라인드 ZIP을 만들려면 기본 답변 90개와 담당자 지정이 필요합니다.")
        form.addRow(self.status)

    def _evidence(self):
        qid = self.question.currentText()
        question = self.run["dataset"]["questions"][self.question.currentIndex()]
        stored = next((row for row in self.run["questions"] if row["question_id"] == qid), None)
        frame = (stored["snapshot"].get("submit_frame") or {}).get("image_path") if stored else None
        dialog = EvidenceDialog(question, self.store.evidence(self.run_id).get(qid, Evidence()),
                                session_image(self.folder, frame), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                self.store.save_evidence(self.run_id, qid, dialog.evidence())
                self.status.setText(f"{qid} 공통 근거가 로컬에 저장되었습니다.")
            except ERRORS as exc:
                QMessageBox.warning(self, "근거 저장 실패", str(exc))

    def _export(self, *, blind: bool):
        owner = self.owner.currentData()
        try:
            self.store.save_owner(self.run_id, owner)
            evidence = self.store.evidence(self.run_id)
            run = read_run(self.folder)
            package = build_blind(run, owner, evidence) if blind else None
        except ERRORS as exc:
            self._failure(exc)
            return
        if missing := missing_hovie_additional(run):
            QMessageBox.warning(
                self, "Hovie 30초 추가 평가 미등록",
                f"다음 문항에 Hovie 30초 추가 평가 기록이 없습니다.\n{', '.join(missing)}\n\n"
                "현재 기록으로 패키지를 저장할 수 있습니다.",
            )
        kind = "blind" if blind else "original"
        name, _ = QFileDialog.getSaveFileName(self, "평가 ZIP 저장", f"clue_{kind}_{self.run_id[:8]}.zip", "ZIP (*.zip)")
        if name:
            try:
                if package:
                    write_blind(Path(name), package)
                    self.status.setText(f"블라인드 패키지 저장 완료 · {sum(len(q['answers']) for q in package.questions)}개 답변")
                else:
                    write_original(Path(name), self.folder, owner, evidence)
                    self.status.setText("원본 패키지 저장 완료 · 팀장용")
            except ERRORS as exc:
                self._failure(exc)

    def _failure(self, exc):
        dialog = QDialog(self)
        dialog.setWindowTitle("패키지 검증 또는 저장 실패")
        dialog.resize(620, 430)
        layout = QVBoxLayout(dialog)
        details = QPlainTextEdit(str(exc))
        details.setReadOnly(True)
        layout.addWidget(details)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(dialog.reject)
        layout.addWidget(close)
        dialog.exec()


class EvidenceDialog(QDialog):
    def __init__(self, question, initial: Evidence, submit_frame: Path | None, parent=None):
        super().__init__(parent)
        self.images = list(initial.images)
        self.setWindowTitle(f"{question['question_id']} 공통 근거")
        self.resize(650, 490)
        layout = QVBoxLayout(self)
        layout.addWidget(label(question["question"]))
        self.text = QPlainTextEdit(initial.text)
        self.text.setPlaceholderText("공통 전사, 과거 화면 설명, 연속 질문의 참조 정보 (선택)")
        layout.addWidget(self.text, 1)
        self.selected = QComboBox()
        layout.addWidget(self.selected)
        self.status = label()
        layout.addWidget(self.status)
        layout.addWidget(button("강의 근거 이미지 첨부", self._attach))
        snapshot = button("공통 제출 화면 첨부", lambda: self._load(submit_frame))
        snapshot.setEnabled(submit_frame is not None)
        layout.addWidget(snapshot)
        layout.addWidget(button("선택한 이미지 제외", self._remove))
        self.confirm = QCheckBox("질문 시점까지의 자료이며 모든 답변에 공통으로 적용됨을 확인했습니다.")
        layout.addWidget(self.confirm)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._confirm)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._list()

    def _list(self):
        self.selected.clear()
        self.selected.addItems([f"근거 이미지 {index}" for index, _ in enumerate(self.images, 1)])
        self.status.setText(f"첨부 {len(self.images)}/{MAX_IMAGES}장")

    def _attach(self):
        name, _ = QFileDialog.getOpenFileName(self, "강의 근거 이미지", "", "이미지 (*.png *.jpg *.jpeg)")
        if name:
            self._load(Path(name))

    def _load(self, path):
        if len(self.images) >= MAX_IMAGES:
            self.status.setText(f"한 문항에는 {MAX_IMAGES}장까지 첨부할 수 있습니다.")
            return
        try:
            image = load_image(path)
            if image not in self.images:
                self.images.append(image)
            self._list()
        except ERRORS as exc:
            self.status.setText(str(exc))

    def _remove(self):
        if self.selected.currentIndex() >= 0:
            del self.images[self.selected.currentIndex()]
            self._list()

    def _confirm(self):
        if (self.images or self.text.toPlainText().strip()) and not self.confirm.isChecked():
            self.status.setText("공통 범위와 질문 시점 확인란을 선택하세요.")
            return
        self.accept()

    def evidence(self):
        return Evidence(self.text.toPlainText(), tuple(self.images))
