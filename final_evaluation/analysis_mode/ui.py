"""Qt workspaces for importing, adjudicating and analyzing final evaluations."""

from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSplitter, QTabWidget, QTableView, QVBoxLayout,
    QWidget,
)

from ..dataset import TYPES, dumps
from ..scoring.packages import TEAM
from .charts import SIZE, catalogue, paint, write_chart
from .metrics import LABELS, Filters, analyze
from .reports import banner, export_bundle
from .store import AnalysisStore


def text_value(value):
    if value is None:
        return "N/A"
    if isinstance(value, (dict, list, tuple)):
        return dumps(value)
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


class Rows(QAbstractTableModel):
    def __init__(self, rows=(), parent=None):
        super().__init__(parent)
        self.rows = rows
        self.keys = list(dict.fromkeys(key for row in rows for key in row))

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.keys)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.keys[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            value = text_value(self.rows[index.row()].get(self.keys[index.column()]))
            return value[:500] + "…" if len(value) > 500 else value
        return None


class Table(QTableView):
    def __init__(self):
        super().__init__()
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.setWordWrap(False)
        self.horizontalHeader().setDefaultSectionSize(136)

    def set_rows(self, rows):
        model = self.model()
        self.setModel(Rows(rows, self))
        if model:
            model.deleteLater()

    def current_row(self):
        index = self.currentIndex()
        return self.model().rows[index.row()] if index.isValid() else None


class Plot(QWidget):
    def __init__(self):
        super().__init__()
        self.chart = None
        self.language = "ko"
        self.status = ""
        self.setMinimumHeight(380)

    def paintEvent(self, event):
        if not self.chart:
            return
        painter = QPainter(self)
        try:
            scale = min(self.width() / SIZE[0], self.height() / SIZE[1])
            painter.translate((self.width() - SIZE[0] * scale) / 2, (self.height() - SIZE[1] * scale) / 2)
            painter.scale(scale, scale)
            paint(painter, self.chart, language=self.language, status=self.status)
        finally:
            painter.end()


def button(label, slot):
    btn = QPushButton(label)
    btn.clicked.connect(slot)
    return btn


def plain_label(value):
    label = QLabel(value)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def readout(value):
    widget = QPlainTextEdit()
    widget.setPlainText(value)
    widget.setReadOnly(True)
    return widget


class AnalysisWindow(QWidget):
    def __init__(self, data_dir: Path):
        super().__init__()
        self.setWindowTitle("CLUE · 최종 평가 분석")
        self.resize(1260, 850)
        self.store = AnalysisStore(data_dir / "analysis" / "analysis.db")
        self.import_log = []
        self.version = QComboBox()
        self.status = plain_label("")
        self.tabs = QTabWidget()
        outer = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("분석 버전"))
        controls.addWidget(self.version)
        controls.addWidget(button("정정 버전 만들기", self.correct))
        controls.addStretch()
        outer.addLayout(controls)
        outer.addWidget(self.status)
        outer.addWidget(self.tabs)
        self._import_tab()
        self._consensus_tab()
        self.workspaces = {}
        self.filters = {}
        self._results_tab()
        self._export_tab()
        self.version.currentIndexChanged.connect(self.refresh)
        self._load_versions()

    def _page(self, title):
        page = QWidget()
        self.tabs.addTab(page, title)
        return QVBoxLayout(page)

    def _import_tab(self):
        layout = self._page("입력과 검증")
        tools = QHBoxLayout()
        tools.addWidget(button("ZIP / JSON 가져오기", self.import_files))
        tools.addWidget(button("폴더 가져오기", self.import_folder))
        tools.addWidget(button("선택한 원본/채점 파일 사용", self.choose_source))
        self.freeze_human_button = button("인간 평가 확정", self.freeze_human)
        tools.addWidget(self.freeze_human_button)
        tools.addStretch()
        layout.addLayout(tools)
        layout.addWidget(plain_label("원본 ZIP과 확정 채점 JSON을 가져오세요. 상충하는 파일은 사용할 항목과 사유를 등록합니다. "
                                     "최초 채점과 합의 진행 중에는 원본 시스템 조건을 열람하지 마세요."))
        self.counts = plain_label("")
        self.issues = readout("")
        self.issues.setMaximumHeight(125)
        layout.addWidget(self.counts)
        layout.addWidget(self.issues)
        self.sources, self.per_lecture, self.imports = Table(), Table(), Table()
        for table, label in ((self.per_lecture, "강의별 진행"), (self.sources, "보존된 입력"), (self.imports, "가져오기 기록")):
            layout.addWidget(QLabel(label))
            layout.addWidget(table, 1)

    def _consensus_tab(self):
        layout = self._page("블라인드 합의")
        bar = QHBoxLayout()
        self.case_pick = QComboBox()
        self.case_pick.currentIndexChanged.connect(self.show_case)
        self.pending_only = QCheckBox("미합의만")
        self.pending_only.setChecked(True)
        self.pending_only.toggled.connect(self._load_cases)
        bar.addWidget(QLabel("합의 대상"))
        bar.addWidget(self.case_pick, 1)
        bar.addWidget(self.pending_only)
        layout.addLayout(bar)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.case_text = readout("")
        split.addWidget(self.case_text)
        self.picture_box = QWidget()
        self.picture_layout = QVBoxLayout(self.picture_box)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.picture_box)
        split.addWidget(scroll)
        split.setSizes([790, 400])
        layout.addWidget(split, 1)
        form = QGridLayout()
        self.scores = {}
        for i, (key, label) in enumerate((("score", "일반 정확성"), ("relevance", "관련성"),
                                         ("validity", "타당성"), ("answer_correctness", "정답·풀이"))):
            combo = QComboBox()
            combo.addItem("선택", None)
            for value in range(3):
                combo.addItem(str(value), value)
            title = QLabel(label)
            self.scores[key] = (title, combo)
            form.addWidget(title, 0, 2 * i)
            form.addWidget(combo, 0, 2 * i + 1)
        self.operator = QComboBox()
        for member, name in TEAM.items():
            self.operator.addItem(name, member)
        self.confirmations = [QCheckBox(), QCheckBox()]
        form.addWidget(QLabel("등록자"), 1, 0)
        form.addWidget(self.operator, 1, 1)
        for i, confirm in enumerate(self.confirmations):
            form.addWidget(confirm, 1, 2 + i * 3, 1, 3)
        self.reason = QPlainTextEdit()
        self.reason.setPlaceholderText("합의 근거")
        self.reason.setMaximumHeight(78)
        form.addWidget(self.reason, 2, 0, 1, 7)
        self.save_case_button = button("합의 저장", self.save_case)
        form.addWidget(self.save_case_button, 2, 7)
        layout.addLayout(form)

    def _results_tab(self):
        layout = self._page("분석")
        self.filter_group = QWidget()
        grid = QGridLayout(self.filter_group)
        choices = [
            ("lecture", "강의", []), ("question_type", "유형", [(t, t) for t in TYPES]),
            ("condition", "조건", [(c, label) for c, label in LABELS.items()]),
            ("question_kind", "문항", [("qa", "일반"), ("generated", "유사 문제 생성")]),
            ("scope", "실험 범위", [("base", "기본"), ("additional", "추가")]),
            ("rater", "평가", [("human", "인간"), ("claude", "Claude")]),
            ("generation", "생성 상태", [("success", "정상"), ("failed", "실패")]),
            ("retry", "재시도", [("retry", "발생"), ("first", "없음")]),
        ]
        for i, (key, label, options) in enumerate(choices):
            combo = QComboBox()
            if key != "rater":
                combo.addItem("전체", "")
            for value, title in options:
                combo.addItem(title, value)
            combo.currentIndexChanged.connect(self._load_results)
            self.filters[key] = combo
            grid.addWidget(QLabel(label), i // 4, 2 * (i % 4))
            grid.addWidget(combo, i // 4, 2 * (i % 4) + 1)
        layout.addWidget(self.filter_group)
        self.filtered_status = plain_label("")
        layout.addWidget(self.filtered_status)
        results = QTabWidget()
        layout.addWidget(results)
        tabs = {
            "대시보드": ("dashboard", "execution_settings", "execution_environment", "objectives",
                    "question_counts", "incomplete_runs"),
            "인간 신뢰도": ("reliability",),
            "실험 1": ("experiment1", "question_types", "lectures", "problem_generation", "paired_comparison"),
            "실험 2": ("experiment2", "question_types", "lectures", "problem_generation", "paired_comparison"),
            "최신 맥락": ("hovie_additional", "hovie_deltas", "hovie_missing", "hovie_latest_latency"),
            "효율성과 안정성": ("latency", "tokens_cost", "token_savings", "frames_storage", "frame_summary",
                           "stability", "attempts", "error_events"),
            "Claude 교차 검증": ("claude_ranking", "claude_validation", "claude_coverage", "claude_disagreements"),
        }
        for title, tables in tabs.items():
            pane = QWidget()
            pane_layout = QVBoxLayout(pane)
            selector = QComboBox()
            for name in tables:
                selector.addItem(name)
            table = Table()
            pane_layout.addWidget(selector)
            pane_layout.addWidget(table)
            selector.currentIndexChanged.connect(self._render_tables)
            table.doubleClicked.connect(lambda index, t=table: self.show_detail(t))
            self.workspaces[title] = selector, table
            results.addTab(pane, title)

    def _export_tab(self):
        layout = self._page("그래프와 내보내기")
        top = QHBoxLayout()
        self.chart_list = QComboBox()
        self.language = QComboBox()
        self.language.addItem("한국어", "ko")
        self.language.addItem("English", "en")
        self.language.currentIndexChanged.connect(self._load_charts)
        self.chart_list.currentIndexChanged.connect(self._preview)
        top.addWidget(self.language)
        top.addWidget(self.chart_list, 1)
        top.addWidget(button("현재 그래프 저장", lambda: self.export_charts(False)))
        top.addWidget(button("그래프 일괄 저장", lambda: self.export_charts(True)))
        layout.addLayout(top)
        self.plot = Plot()
        layout.addWidget(self.plot, 1)
        bottom = QHBoxLayout()
        self.freeze_final_button = button("최종 분석 확정", self.freeze_final)
        bottom.addWidget(self.freeze_final_button)
        bottom.addWidget(button("전체 결과 묶음 내보내기", self.export_results))
        layout.addLayout(bottom)
        self.export_path = plain_label("")
        layout.addWidget(self.export_path)

    def _operation(self, action, *, refresh=True):
        try:
            result = action()
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "CLUE 분석", str(exc))
            return None
        if refresh:
            self.refresh()
        return result

    def _load_versions(self, current=None):
        versions = self.store.versions()
        self.version.blockSignals(True)
        self.version.clear()
        for version in versions:
            self.version.addItem(f"v{version['id']} · {version['reason']}", version["id"])
        self.version.setCurrentIndex(self.version.findData(current or versions[-1]["id"]))
        self.version.blockSignals(False)
        self.refresh()

    def refresh(self):
        self.review = self.store.review(self.version.currentData())
        progress = self.review.progress()
        self.status.setText(progress["stage"])
        keys = (("공식 강의", "official_lectures", 4), ("문항", "questions", 60), ("기본 답변", "base_answers", 360),
                ("인간 채점", "human_base", 720), ("Claude 받은 결과", "claude_base", 360),
                ("Claude 유효", "claude_valid", 360))
        counts = progress["totals"]
        self.counts.setText("  |  ".join(f"{label} {counts.get(key, 0)}/{total}" for label, key, total in keys)
                            + f"\n합의 대기 {counts['pending_consensus']}"
                            + f" · Claude 평가 불가 {counts.get('claude_unscorable', 0)}"
                            + f" · Claude 오류 {counts.get('claude_error', 0)}")
        self.issues.setPlainText("\n".join(progress["issues"]))
        self.per_lecture.set_rows(progress["lectures"])
        self.sources.set_rows([{"file": Path(s["original_path"]).name,
                                **{k: s[k] for k in ("lecture_id", "run_id", "kind", "slot", "active", "sha", "imported_at")},
                                "selection_reason": self.review.selections.get(s["slot"], {}).get("reason")}
                               for s in self.review.sources])
        self.imports.set_rows(self.import_log)
        self.freeze_human_button.setEnabled(not self.review.version["human_at"])
        self.freeze_final_button.setEnabled(self.review.human_confirmed and not self.review.version["final_at"])
        self.filter_group.setEnabled(self.review.human_confirmed)
        lecture = self.filters["lecture"]
        old = lecture.currentData()
        lecture.blockSignals(True)
        lecture.clear()
        lecture.addItem("전체", "")
        for name in sorted(self.review.lectures):
            lecture.addItem(name, name)
        lecture.setCurrentIndex(max(0, lecture.findData(old)))
        lecture.blockSignals(False)
        self._load_cases()
        self._load_results()

    def _load_cases(self):
        self.cases = {c["key"]: c for c in self.review.blind_cases()}
        old = self.case_pick.currentData()
        self.case_pick.blockSignals(True)
        self.case_pick.clear()
        for key, case in self.cases.items():
            if self.pending_only.isChecked() and (case["decision"] or not (case["differences"] or case["requires_reconsensus"])):
                continue
            label = f"{case['lecture_id']} / {case['question']['question_id']} / {key.split('/')[1][:12]}"
            self.case_pick.addItem(label + (" · 재합의" if case["requires_reconsensus"] else ""), key)
        self.case_pick.setCurrentIndex(max(0, self.case_pick.findData(old)))
        self.case_pick.blockSignals(False)
        self.show_case()

    def show_case(self):
        case = self.cases.get(self.case_pick.currentData())
        while self.picture_layout.count():
            item = self.picture_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if not case:
            self.case_text.setPlainText("이 보기에서 합의할 답변이 없습니다.")
        else:
            q = case["question"]
            rubrics = [f"{key}\n" + "\n".join(f"  {n}점  {v}" for n, v in parts.items())
                       for key, parts in case["rubric"].items()]
            self.case_text.setPlainText("\n\n".join((
                f"{case['lecture_id']} / {q['question_id']} · {q['question_type']}",
                f"질문\n{q['question']}\n시점 {q['reference_time']} · {q['trigger_condition']} · "
                f"연속 질문 {'예' if q['follow_up'] else '아니오'}",
                f"모범답안\n{q['expected_answer']}", "\n".join(rubrics),
                f"공통 근거\n{q['evidence']['text']}", f"답변 원문\n{case['answer']}",
                *(f"{TEAM[e]} 최초 점수 {s}\n{n}"
                  for e, s, n in zip(case["evaluators"], case["scores"], case["notes"])),
                f"점수 차이\n{case['differences']}",
                *(("채점 출처가 변경되었거나 이전 합의의 출처를 검증할 수 없습니다. 두 평가자의 확인을 다시 기록하세요.",)
                  if case["requires_reconsensus"] else ()),
            )))
            for name in q["evidence"]["images"]:
                image = QPixmap()
                data = self.store.evidence(case["source"], name)
                if data and image.loadFromData(data, "PNG"):
                    label = QLabel()
                    label.setPixmap(image.scaledToWidth(min(image.width(), 500), Qt.TransformationMode.SmoothTransformation))
                    self.picture_layout.addWidget(label)
                else:
                    self.picture_layout.addWidget(plain_label("공통 근거 이미지를 표시할 수 없습니다."))
        self.picture_layout.addStretch()
        saved = (case["decision"] or {}) if case else {}
        writable = bool(case and not self.review.version["human_at"])
        self.reason.setPlainText(saved.get("reason", ""))
        self.reason.setReadOnly(not writable)
        self.operator.setCurrentIndex(max(0, self.operator.findData(saved.get("operator"))))
        self.operator.setEnabled(writable)
        for key, (label, combo) in self.scores.items():
            active = bool(case and key in case["scores"][0])
            label.setVisible(active)
            combo.setVisible(active)
            combo.setCurrentIndex(max(0, combo.findData(saved.get("scores", {}).get(key))))
            combo.setEnabled(writable)
        for i, widget in enumerate(self.confirmations):
            widget.setVisible(bool(case))
            widget.setEnabled(writable)
            if case:
                member = case["evaluators"][i]
                widget.setText(TEAM[member] + " 확인")
                widget.setChecked(member in saved.get("confirmed", []))
        self.save_case_button.setEnabled(writable)

    def save_case(self):
        case = self.cases.get(self.case_pick.currentData())
        if case:
            scores = {key: self.scores[key][1].currentData() for key in case["scores"][0]}
            confirmed = [member for member, widget in zip(case["evaluators"], self.confirmations) if widget.isChecked()]
            self._operation(lambda: self.store.decide(self.version.currentData(), case["key"], scores,
                                                      self.reason.toPlainText(), self.operator.currentData(), confirmed))

    def _load_results(self):
        if not hasattr(self, "review"):
            return
        self.filter_values = (Filters(**{key: combo.currentData() or "" for key, combo in self.filters.items()})
                              if self.review.human_confirmed else Filters())
        self.data = analyze(self.review, self.filter_values)
        tables = self.data["tables"]
        full = next((r for r in tables.get("quality", []) if r["condition"] == "full"), {})
        full_stats = {r["metric"]: r for r in tables.get("latency", []) if r["condition"] == "full"
                      and "lecture_id" not in r and "sample_kind" not in r and "question_flow" not in r}
        dashboard = [{"metric": label, "value": full.get(key), "n": full.get(n)} for label, key, n in (
            ("Full 완전 정답률 (%)", "exact_pct", "qa_n"), ("Full 유사 문제 품질 (%)", "generated_quality_pct", "generated_n"),
            ("Full 통합 품질 (%)", "normalized_quality_pct", "valid_questions"))]
        dashboard.extend({"metric": metric, "value": full_stats.get(key, {}).get("median"), "n": full_stats.get(key, {}).get("count")}
                         for metric, key in (("Full 첫 응답 중앙값 (s)", "first_response_s"),
                                             ("Full 완료 중앙값 (s)", "total_response_s")))
        dashboard.extend({"metric": f"Full vs {LABELS[r['right']]} (%p)", "value": r["accuracy_difference_pp"], "n": r["qa_n"]}
                         for r in tables.get("paired_comparison", []) if r["right"] in (self.data["hovie_condition"], "recent_window"))
        for key, scope, label in (("reliability", "overall", "인간 최초 채점 일치율 (%)"),
                                   ("claude_validation", "combined", "인간 합의–Claude 일치율 (%)")):
            r = next((x for x in tables.get(key, []) if x["group"] == scope and x["component"] == "score"
                      and x["scope"] == (self.filter_values.scope or "base")
                      and x.get("comparison", "consensus") == "consensus"), {})
            dashboard.append({"metric": label, "value": r.get("exact_pct"), "n": r.get("n")})
        tables["dashboard"] = dashboard
        settings = ", ".join(combo.currentText() for combo in self.filters.values() if combo.currentData())
        self.filtered_status.setText(f"{self.data['status']} · {settings} · "
                                     f"표시 범위 답변 {len(tables.get('raw_results', []))}건")
        self._render_tables()
        self._load_charts()

    def _render_tables(self):
        if not hasattr(self, "data"):
            return
        for workspace, (selector, table) in self.workspaces.items():
            name = selector.currentText()
            rows = self.data["tables"].get(name, [])
            if name == "paired_comparison" and workspace in ("실험 1", "실험 2"):
                options = ("a", "b", "c") if workspace == "실험 1" else ("recent_window", self.data["hovie_condition"])
                rows = [r for r in rows if r["right"] in options]
            table.set_rows(rows)

    def show_detail(self, table):
        row = table.current_row()
        if row is None:
            return
        if row.get("claude_vote"):
            q = next(q for q in self.data["tables"]["questions"]
                     if q["run_id"] == row["run_id"] and q["question_id"] == row["question_id"])
            row = {**q, **row}
        popup = QDialog(self)
        popup.setWindowTitle("결과 상세")
        popup.resize(840, 650)
        layout = QVBoxLayout(popup)
        layout.addWidget(readout("\n\n".join(f"{k}\n{text_value(v)}" for k, v in row.items())))
        layout.addWidget(button("닫기", popup.accept))
        popup.exec()

    def _load_charts(self):
        if not hasattr(self, "data"):
            return
        self.charts = catalogue(self.data, self.language.currentData())
        old = self.chart_list.currentData()
        self.chart_list.blockSignals(True)
        self.chart_list.clear()
        for chart in self.charts:
            self.chart_list.addItem(chart.title, chart.path)
        self.chart_list.setCurrentIndex(max(0, self.chart_list.findData(old)))
        self.chart_list.blockSignals(False)
        self._preview()

    def _preview(self):
        self.plot.chart = next((c for c in self.charts if c.path == self.chart_list.currentData()), None)
        self.plot.language = self.language.currentData()
        self.plot.status = banner(self.data, self.plot.language)
        self.plot.update()

    def import_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "확정 평가 자료 가져오기", "", "평가 자료 (*.zip *.json)")
        if paths:
            self._import(paths)

    def import_folder(self):
        directory = QFileDialog.getExistingDirectory(self, "입력 폴더 선택")
        if directory:
            files = [p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in (".zip", ".json")]
            self._import(files)

    def _import(self, paths):
        self.import_log = self.store.import_files(paths)
        self.refresh()

    def choose_source(self):
        item = self.sources.current_row()
        if item:
            reason, ok = QInputDialog.getMultiLineText(self, "사용할 평가 자료", "선택 또는 재평가 사유")
            if ok:
                self._operation(lambda: self.store.select(self.version.currentData(), item["sha"], reason))

    def freeze_human(self):
        self._operation(lambda: self.store.freeze_humans(self.version.currentData()))

    def freeze_final(self):
        self._operation(lambda: self.store.freeze_final(self.version.currentData()))

    def correct(self):
        reason, ok = QInputDialog.getMultiLineText(self, "분석 정정 버전", "정정 사유")
        if ok:
            result = self._operation(lambda: self.store.correction(self.version.currentData(), reason), refresh=False)
            if result:
                self._load_versions(result)
                self.pending_only.setChecked(False)

    def export_charts(self, all_charts):
        selected = self.charts if all_charts else [c for c in self.charts if c.path == self.chart_list.currentData()]
        if not selected:
            return
        directory = QFileDialog.getExistingDirectory(self, "그래프 저장 위치")
        if not directory:
            return
        root = Path(directory) / f"charts-v{self.version.currentData()}-{uuid4().hex[:8]}"
        language = self.language.currentData()
        result = self._operation(lambda: [write_chart(c, root, language=language, status=banner(self.data, language))
                                          for c in selected], refresh=False)
        if result:
            self.export_path.setText(str(root))

    def export_results(self):
        directory = QFileDialog.getExistingDirectory(self, "결과 묶음 저장 위치")
        if directory:
            target = self._operation(lambda: export_bundle(self.store, self.version.currentData(), Path(directory),
                                                           language=self.language.currentData()), refresh=False)
            if target:
                self.export_path.setText(str(target))
