"""Publication plots painted to PNG and self-contained SVG from the same values."""

from dataclasses import dataclass
import os
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetricsF, QGuiApplication, QImage, QPainter, QPainterPath, QPen
from PySide6.QtSvg import QSvgGenerator

from ..dataset import TYPES
from ..hovie import NOTE_READY
from .metrics import EXPERIMENT1, LABELS

COLORS = {"full": "#214d73", "recent_window": "#b56631", NOTE_READY: "#247d70",
          "hovie_5s": "#247d70", "hovie_30s": "#7c5490",
          "a": "#6e7788", "b": "#4c82b3", "c": "#987a32", "complete": "#214d73", "partial": "#518e9e",
          "wrong": "#bd7750", "win": "#214d73", "tie": "#83909e", "loss": "#b56631",
          "human": "#214d73", "claude": "#7c5490"}
TYPE_ABBR = ("예시 이유", "풀이 비교", "유사 문제", "시각 정보", "과거·연속", "최신·참조")
TYPE_EN = ("Examples", "Methods", "Generation", "Visual", "History", "Current")
SIZE = (1000, 650)
QUALITY_SAMPLE = {"exact_pct": "qa_n", "normalized_quality_pct": "valid_questions"}


@dataclass
class Chart:
    path: str
    title: str
    unit: str
    mode: str
    rows: list
    percentage: bool = False
    basis: str = ""


def catalogue(data, language="ko"):
    tables = data["tables"]
    english = language == "en"
    choose = lambda ko, en: en if english else ko
    charts = []
    titles = dict(zip(TYPES, TYPE_EN if english else TYPE_ABBR))

    def add(path, ko, en, unit, rows, *, mode="bar", pct=False, basis=""):
        rows = list(rows)
        if rows:
            charts.append(Chart(path, choose(ko, en), unit, mode, rows, pct, basis))

    def row(label, series, value, n):
        return {"label": label, "series": series, "value": value, "n": n if value is not None else 0}

    preferred_scope = data["settings"]["filters"]["scope"] or "base"
    reliability = [r for r in tables["reliability"] if r["group"] == "lecture" and r["question_type"] == "all"
                   and r["scope"] == preferred_scope]
    add("reliability/human-agreement", "강의별 인간 채점 일치율", "Human agreement by lecture", "%",
        (row(f"{r['identity']} · {r['component']}", "human", r["exact_pct"], r["n"]) for r in reliability), pct=True)
    if not data["human_confirmed"]:
        return charts

    modern = data.get("hovie_condition") == NOTE_READY
    for name, conditions, stem in (("experiment1", EXPERIMENT1, "Effectiveness of Multimodal Context Utilization"),
                                    ("experiment2", tuple(r["condition"] for r in tables["experiment2"]),
                                     "Comparative Performance Evaluation")):
        ko = "멀티모달 맥락 활용 효과" if name == "experiment1" else "시스템 비교"
        quality = {r["condition"]: r for r in tables[name]}
        add(f"{name}/exact-accuracy", f"{ko} · 완전 정답률", f"{stem} · Exact accuracy", "%",
            (row(LABELS[c], c, quality[c]["exact_pct"], quality[c]["qa_n"]) for c in conditions), pct=True)
        add(f"{name}/outcomes", f"{ko} · 완전·부분·오답", f"{stem} · Complete, partial and wrong", "%",
            (row(LABELS[c], series, quality[c][column], quality[c]["qa_n"]) for c in conditions
             for series, column in (("complete", "exact_pct"), ("partial", "partial_pct"), ("wrong", "wrong_pct"))),
            mode="stack", pct=True)
        add(f"{name}/question-types", f"{ko} · 질문 유형별 품질", f"{stem} · Quality by question type", "%",
            (row(titles[r["question_type"]], r["condition"], r["normalized_quality_pct"], r["valid_questions"])
             for r in tables["question_types"] if r["condition"] in conditions), pct=True)
        add(f"{name}/generation", f"{ko} · 유사 문제 생성", f"{stem} · Problem generation", "%",
            (row(r["component"], r["condition"], r["normalized_pct"], r["count"])
             for r in tables["problem_generation"] if r["condition"] in conditions), pct=True)
        add(f"{name}/paired", f"{ko} · Full 승·무·패", f"{stem} · Full wins, ties and losses", choose("문항", "Questions"),
            (row(LABELS[r["right"]], side, r[value] if r["n"] else None, r["n"])
             for r in tables["paired_comparison"] if r["right"] in conditions
             for side, value in (("win", "wins"), ("tie", "ties"), ("loss", "losses"))), mode="stack")
    for metric, stem, title in (("exact_pct", "accuracy", ("완전 정답률", "Exact accuracy")),
                                ("normalized_quality_pct", "quality", ("평균 품질", "Mean quality"))):
        add(f"realtime/latest-{stem}", f"최신 맥락 공통 문항 · {title[0]}", f"Matched current context · {title[1]}", "%",
            (row(LABELS[r["condition"]], r["condition"], r[metric], r[QUALITY_SAMPLE[metric]])
             for r in tables["hovie_additional"]), pct=True)
    if not modern:
        add("realtime/hovie-score-change", "문항별 Hovie 30초−5초 점수 변화", "Paired Hovie 30 s minus 5 s", choose("점", "Score"),
            (row(f"{r['lecture_id']}/{r['question_id']}", "hovie_30s", r["hovie_30_minus_5"], 1)
             for r in tables["hovie_deltas"]))
    latest_timing = [r for r in tables["hovie_latest_latency"] if "lecture_id" not in r]
    first = "evaluation_submit_to_first_s" if modern else "first_response_s"
    done = "evaluation_submit_to_done_s" if modern else "total_response_s"
    wait = "pre_question_wait_sec" if modern else "question_wait_s"
    common_basis = choose("두 시스템의 질문 전송부터 첫 답변 또는 완료까지", "From question submission to first text or completion")
    old_basis = choose("Full은 조건 시작 기준 · 이전 Hovie는 질문 후 수동 계측", "Full: condition start · legacy Hovie: timed after submission")
    for metric, slug, ko, en, basis in (
            (first, "first-response", "첫 응답", "first response", common_basis if modern else old_basis),
            (done, "completion", "완료", "completion", common_basis if modern else old_basis),
            (wait, "question-wait", "질문 전 대기", "wait before submission",
             choose("Hovie가 질문을 보내기 전에 기록한 대기", "Recorded Hovie wait before submitting the question"))):
        add(f"realtime/latest-{slug}", f"최신 맥락 · {ko} 중앙값", f"Current context · median {en}", "s",
            (row(LABELS[r["condition"]], r["condition"], r["median"], r["count"]) for r in latest_timing
             if r["metric"] == metric and (metric != wait or r["condition"] != "full")), basis=basis)
    overall = [r for r in tables["latency"] if r["condition"] != "hovie_30s"
               and "lecture_id" not in r and "sample_kind" not in r and "question_flow" not in r]
    base_basis = common_basis if modern else old_basis
    for metric, scope, title in ((first, "first-response", ("첫 응답", "First response")),
                                 (done, "completion", ("응답 완료", "Completion"))):
        timing = [r for r in overall if r["metric"] == metric]
        add(f"efficiency/{scope}-median", f"{title[0]} · 중앙값", f"{title[1]} · Median", "s",
            (row(LABELS[r["condition"]], r["condition"], r["median"], r["count"]) for r in timing), basis=base_basis)
        add(f"efficiency/{scope}-distribution", f"{title[0]} · 응답시간 분포", f"{title[1]} · Response time distribution", "s",
            ({**row(LABELS[r["condition"]], r["condition"], r["median"], r["count"]),
              **{k: r[k] for k in ("min", "q1", "q3", "max")}} for r in timing), mode="box", basis=base_basis)
        add(f"efficiency/{scope}-mean-p95", f"{title[0]} · 평균 및 P95", f"{title[1]} · Mean and P95", "s",
            (row(LABELS[r["condition"]], f"{r['condition']}:{column}", r[column], r["count"])
             for r in timing for column in ("mean", "p95")), basis=base_basis)
    if modern:
        hovie_labels = (
            ("note_wait_sec", "노트 갱신 대기", "Note refresh wait"),
            ("note_generation_sec", "노트 작성", "Note generation"),
            ("pre_question_wait_sec", "질문 전 실제 대기", "Wait before submission"),
            ("ui_operation_sec", "UI 조작", "UI operation"),
            ("end_to_end_first_sec", "사용자 체감 첫 응답", "User-perceived first response"),
            ("end_to_end_complete_sec", "사용자 체감 전체 응답", "User-perceived completion"),
            ("system_first_response_sec", "시스템 중심 첫 응답", "System first response"),
            ("system_complete_response_sec", "시스템 중심 전체 응답", "System completion"),
        )
        labels = {key: choose(ko, en) for key, ko, en in hovie_labels}
        flows = {"standalone": choose("일반 문항", "Standalone"), "follow_up": choose("연속 질문", "Follow-up")}
        for flow, title in flows.items():
            add(f"realtime/hovie-{flow}", f"Hovie · {title} 중앙값", f"Hovie · {title} medians", "s",
                (row(labels[r["metric"]], NOTE_READY, r["median"], r["count"]) for r in tables["latency"]
                 if r.get("question_flow") == flow and r["metric"] in labels and r["count"]),
                basis=choose("노트 갱신 대기는 맥락 준비의 대리 지표", "Note refresh wait approximates context readiness"))
    add("efficiency/context-preparation", "Full / Baseline 맥락 처리 평균", "Full / Baseline mean context processing", "s",
        (row(LABELS[r["condition"]], r["condition"], r["mean"], r["count"]) for r in overall
         if r["metric"] == "context_s" and r["condition"] in ("full", "recent_window")))
    overall = [r for r in tables["tokens_cost"] if "lecture_id" not in r]
    for name, ko, en, columns, value, unit, only in (
            ("mean-tokens", "평균 입력·출력 토큰", "Mean input and output tokens", ("input_tokens", "output_tokens"),
             "mean", "tokens", ()),
            ("full-baseline-input", "Full / Baseline 평균 입력 토큰", "Full / Baseline mean input tokens",
             ("input_tokens",), "mean", "tokens", ("full", "recent_window")),
            ("mean-cost", "평균 추정 API 비용", "Mean estimated API cost", ("api_cost_usd",), "mean", "USD", ()),
            ("total-cost", "기록된 추정 API 비용 합계", "Recorded estimated API cost", ("api_cost_usd",),
             "recorded_sum", "USD", ())):
        add(f"efficiency/{name}", ko, en, unit,
            (row(LABELS[r["condition"]], r["condition"] if len(columns) == 1 else f"{r['condition']}:{r['metric']}",
                 r[value], r["n"]) for r in overall if r["metric"] in columns and (not only or r["condition"] in only)))
    add("efficiency/input-tokens-over-questions", "문항 순서별 입력 토큰", "Input tokens by question order", "tokens",
        (row(f"{r['lecture_id']}/{r['question_id']}", r["condition"], r["input_tokens"], 1)
         for r in tables["token_rows"] if r["condition"] in ("full", "recent_window")), mode="line")
    frame_rows = tables["frame_summary"]
    add("efficiency/periodic-vs-retained", "Full · 주기적 원본 캡처와 대표 프레임", "Full · captures and retained frames",
        choose("프레임", "Frames"),
        (row("Full (D)", f"full:{r['metric']}", r["mean"], r["count"]) for r in frame_rows
         if r["condition"] == "full" and r["metric"] in ("periodic_capture_count", "retained_frames")))
    for name, ko, en, metric, unit in (
            ("retained-bytes", "현재 논리 저장량", "Current logical storage", "retained_bytes", "bytes"),
            ("cumulative-writes", "누적 쓰기 용량", "Cumulative writes", "cumulative_written_bytes", "bytes"),
            ("ai-input-images", "답변 요청당 AI 입력 이미지", "AI input images per answer", "ai_input_images", choose("장", "Images")),
            ("frame-reduction", "Full 대표 프레임 축소율", "Full representative frame reduction", "reduction_pct", "%")):
        subset = [r for r in frame_rows if r["metric"] == metric
                  and (metric == "ai_input_images" or r["condition"] in ("full", "recent_window"))
                  and (metric != "reduction_pct" or r["condition"] == "full")]
        # Storage snapshots are cumulative or current. Use the last available snapshot in each lecture.
        if metric in ("retained_bytes", "cumulative_written_bytes", "reduction_pct"):
            last = {}
            for r in tables["frames_storage"]:
                if r["condition"] in {v["condition"] for v in subset}:
                    last[r["lecture_id"], r["condition"]] = r
            plot_rows = (row(lecture, c, r.get(metric), 1) for (lecture, c), r in sorted(last.items()))
        else:
            plot_rows = (row(LABELS[r["condition"]], r["condition"], r["mean"], r["count"]) for r in subset)
        add(f"efficiency/{name}", ko, en, unit, plot_rows, pct=unit == "%")
    add("efficiency/retained-over-time", "질문 시점별 보존 프레임", "Retained frames by question snapshot",
        choose("프레임", "Frames"),
        (row(f"{r['lecture_id']}/{r['question_id']}", r["condition"], r["retained_frames"], 1)
         for r in tables["frames_storage"] if r["condition"] in ("full", "recent_window")), mode="line")
    for metric, path, ko, en in (("exact_pct", "exact", "완전 정답률", "Exact accuracy"),
                                  ("normalized_quality_pct", "quality", "통합 품질", "Normalized quality")):
        add(f"claude/{path}", f"인간과 Claude · 공통 문항 {ko}", f"Human and Claude · matched {en}", "%",
            (row(LABELS[r["condition"]], r["rater"], r[metric], r[QUALITY_SAMPLE[metric]])
             for r in tables["claude_ranking"]), pct=True)
    compared = [r for r in tables["claude_validation"] if r["comparison"] == "consensus" and r["component"] == "score"
                and r["scope"] == preferred_scope]
    pooled = next((r for r in compared if r["group"] == "combined"), None)
    if pooled:
        add("claude/confusion", "인간 합의와 Claude 교차표", "Human consensus and Claude confusion matrix", choose("건", "Count"),
            ({"label": str(i), "series": str(j), "value": pooled["cross_table"][i][j], "n": pooled["n"]}
             for i in range(3) for j in range(3)), mode="heat")
        add("claude/differences", "인간 합의−Claude 점수 차이", "Human consensus minus Claude score",
            choose("건", "Count"),
            (row(k, "claude", v, pooled["n"]) for k, v in pooled["difference_counts"].items()))
    add("claude/type-agreement", "문항 유형별 인간과 Claude 일치율", "Human and Claude agreement by question type", "%",
        (row(titles[r["identity"]], "claude", r["exact_pct"], r["n"]) for r in compared if r["group"] == "question_type"),
        pct=True)
    return charts


def _color(series):
    base, _, detail = series.partition(":")
    color = QColor(COLORS.get(base, "#275e83"))
    return color.lighter(143) if detail in ("p95", "output_tokens", "retained_frames") else color


def plot_font(size, *, bold=False):
    family = "Malgun Gothic"
    if not QFontDatabase.hasFamily(family):
        windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("malgun.ttf", "malgunbd.ttf"):
            path = windows / name
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))
    font = QFont(family)
    font.setPixelSize(size)
    font.setBold(bold)
    return font


def _text(p, text, x, y, w, h, align=Qt.AlignmentFlag.AlignVCenter):
    # Outline text keeps both SVG and PNG independent of the viewer's font installation.
    font = p.font()
    fm = QFontMetricsF(font)
    text = fm.elidedText(text, Qt.TextElideMode.ElideRight, w)
    width = fm.horizontalAdvance(text)
    if align & Qt.AlignmentFlag.AlignHCenter:
        x += (w - width) / 2
    elif align & Qt.AlignmentFlag.AlignRight:
        x += w - width
    baseline = y + (h - fm.height()) / 2 + fm.ascent()
    outline = QPainterPath()
    outline.addText(QPointF(x, baseline), font, text)
    p.fillPath(outline, p.pen().color())


def _fmt(value):
    return f"{value:,.3g}" if abs(value) >= 1000 or 0 < abs(value) < .01 else f"{value:.2f}".rstrip("0").rstrip(".")


def sample_caption(chart, en):
    if chart.mode == "line":
        return "n per series" if en else "계열별 유효 관측 n"
    sizes = {r["n"] for r in chart.rows}
    return f"n={next(iter(sizes))}" if len(sizes) == 1 else ("n per comparison" if en else "비교별 유효 n")


def paint(p, chart, *, language, status):
    w, h = SIZE
    en = language == "en"
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.fillRect(QRectF(0, 0, w, h), QColor("white"))
    title_font = plot_font(28, bold=True)
    if QFontMetricsF(title_font).horizontalAdvance(chart.title) > w - 60:
        title_font.setPixelSize(22)
    p.setFont(title_font)
    p.setPen(QColor("#233b50"))
    _text(p, chart.title, 30, 22, w - 60, 43)
    p.setFont(plot_font(15))
    _text(p, status, 32, 67, w - 72, 22)
    _text(p, " · ".join(filter(None, (chart.unit, sample_caption(chart, en), chart.basis))), 32, 99, w - 68, 22)
    if chart.mode == "heat":
        _heat(p, chart, en)
        return
    labels = list(dict.fromkeys(r["label"] for r in chart.rows))
    series = list(dict.fromkeys(r["series"] for r in chart.rows))
    lookup = {(r["label"], r["series"]): r for r in chart.rows}
    values = [r["value"] for r in chart.rows if r["value"] is not None]
    if not values:
        _text(p, "No valid observations" if en else "유효 관측 없음", 32, 175, w - 70, 35)
        return
    low = min(0, *values)
    high = 100 if chart.percentage else max(1, *values)
    if chart.mode == "box":
        high = max(high, *(r.get("max") or 0 for r in chart.rows))
    if chart.mode == "stack" and not chart.percentage:
        high = max(1, *(sum(lookup.get((label, s), {}).get("value") or 0 for s in series) for label in labels))
    if not chart.percentage:
        high *= 1.12
        low *= 1.12
    if chart.mode == "line":
        _line(p, labels, series, lookup, high, en)
        return
    left, right, top, bottom = 218, 867, 134, 512
    plot_span = max(high - low, 1e-10)
    x_for = lambda value: left + (value - low) * (right - left) / plot_span
    for index in range(6):
        tick = low + plot_span * index / 5
        x = x_for(tick)
        p.setPen(QPen(QColor("#e0e7ed"), 1))
        p.drawLine(QPointF(x, top), QPointF(x, bottom))
        p.setPen(QColor("#34485b"))
        _text(p, _fmt(tick), x - 39, bottom + 5, 78, 26, Qt.AlignmentFlag.AlignCenter)
    band = (bottom - top) / len(labels)
    variable_sizes = len({r["n"] for r in chart.rows}) > 1
    for i, label in enumerate(labels):
        center = top + band * (i + .5)
        p.setPen(QColor("#233b50"))
        p.setFont(plot_font(15 if band >= 15 else 11))
        relevant = [lookup[label, s] for s in series if (label, s) in lookup]
        sizes = {r["n"] for r in relevant}
        series_sizes = variable_sizes and len(sizes) > 1
        category_label = f"{label} · n={next(iter(sizes))}" if variable_sizes and not series_sizes else label
        _text(p, category_label, 18, center - 10, left - 29, 20,
              Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if all(r["value"] is None for r in relevant):
            _text(p, "N/A", x_for(0) + 5, center - 10, 100, 20)
            continue
        stack = 0
        bar_height = min(21, band * .72 / (1 if chart.mode == "stack" else len(relevant)))
        for j, r in enumerate(relevant):
            value = r["value"]
            y = center if chart.mode == "stack" else center + (j - (len(relevant) - 1) / 2) * bar_height
            sample = f" · n={r['n']}" if series_sizes else ""
            if value is None:
                p.setPen(QColor("#233b50"))
                _text(p, "N/A" + sample, x_for(0) + 4, y - 8, 112, 16)
                continue
            color = _color(r["series"])
            if chart.mode == "box":
                p.setPen(QPen(color, 2))
                p.drawLine(QPointF(x_for(r["min"]), y), QPointF(x_for(r["max"]), y))
                p.fillRect(QRectF(x_for(r["q1"]), y - 10, max(1, x_for(r["q3"]) - x_for(r["q1"])), 20), color.lighter(165))
                p.drawLine(QPointF(x_for(value), y - 11), QPointF(x_for(value), y + 11))
            else:
                x0, x1 = x_for(stack), x_for(value + stack)
                if value:
                    p.fillRect(QRectF(min(x0, x1), y - bar_height * .43, abs(x1 - x0), bar_height * .86), color)
                if chart.mode == "stack":
                    if abs(x1 - x0) > 47:
                        p.setPen(QColor("white"))
                        _text(p, _fmt(value), x0, y - 8, x1 - x0, 16, Qt.AlignmentFlag.AlignCenter)
                    stack += value
                elif bar_height >= 10 or series_sizes:
                    if bar_height < 13:
                        p.setFont(plot_font(max(9, int(bar_height))))
                    p.setPen(QColor("#233b50"))
                    _text(p, _fmt(value) + sample, x1 + 4, y - 8, w - x1 - 10, 16)
    _legend(p, series, en)


def _legend(p, series, en, *, sizes=None):
    terms = {"complete": ("완전", "Complete"), "partial": ("부분", "Partial"), "wrong": ("오답", "Wrong"),
             "win": ("승", "Win"), "tie": ("무", "Tie"), "loss": ("패", "Loss"),
             "human": ("인간", "Human"), "claude": ("Claude", "Claude"),
             "mean": ("평균", "Mean"), "p95": ("P95", "P95"), "input_tokens": ("입력", "Input"),
             "output_tokens": ("출력", "Output"), "periodic_capture_count": ("캡처", "Captures"),
             "retained_frames": ("대표", "Retained")}
    p.setFont(plot_font(14))
    for i, value in enumerate(series):
        base, sep, detail = value.partition(":")
        label = LABELS.get(base, terms.get(base, (base, base))[int(en)])
        if sep:
            label = f"{label} · {terms.get(detail, (detail, detail))[int(en)]}"
        if sizes is not None:
            label += f" · n={sizes[value]}"
        x, y = 33 + i % 6 * 156, 552 + i // 6 * 23
        p.fillRect(QRectF(x, y + 6, 10, 10), _color(value))
        p.setPen(QColor("#233b50"))
        _text(p, label, x + 15, y, 141, 22)


def _line(p, labels, series, lookup, high, en):
    left, right, top, bottom = 92, 946, 142, 499
    step = (right - left) / max(1, len(labels) - 1)
    for i in range(5):
        y = bottom - (bottom - top) * i / 4
        p.setPen(QPen(QColor("#e0e7ed"), 1))
        p.drawLine(QPointF(left, y), QPointF(right, y))
        p.setPen(QColor("#233b50"))
        _text(p, _fmt(high * i / 4), 24, y - 10, 63, 20)
    for label_idx, label in enumerate(labels):
        if label_idx % max(1, (len(labels) + 7) // 8) == 0:
            _text(p, label, left + label_idx * step - 40, bottom + 5, 80, 24, Qt.AlignmentFlag.AlignCenter)
    for s in series:
        p.setPen(QPen(_color(s), 2))
        prev = prev_group = None
        for i, label in enumerate(labels):
            value = lookup.get((label, s), {}).get("value")
            group = label.rsplit("/", 1)[0]
            point = QPointF(left + i * step, bottom - value / high * (bottom - top)) if value is not None else None
            if point is not None:
                if prev is not None and group == prev_group:
                    p.drawLine(prev, point)
                p.drawEllipse(point, 3, 3)
            prev, prev_group = point, group
    _legend(p, series, en, sizes={s: sum(r["n"] for (label, series_id), r in lookup.items() if series_id == s)
                                 for s in series})


def _heat(p, chart, en):
    high = max(1, *(r["value"] for r in chart.rows))
    for r in chart.rows:
        i, j, v = int(r["label"]), int(r["series"]), r["value"]
        x, y = 300 + 125 * j, 176 + 102 * i
        shade = int(246 - 175 * v / high)
        p.fillRect(QRectF(x, y, 125, 102), QColor(shade, min(250, shade + 20), min(255, shade + 34)))
        p.setPen(QColor("white" if shade < 115 else "#233b50"))
        _text(p, str(v), x, y, 125, 102, Qt.AlignmentFlag.AlignCenter)
    p.setPen(QColor("#233b50"))
    for i in range(3):
        _text(p, str(i), 260, 176 + 102 * i, 35, 102, Qt.AlignmentFlag.AlignCenter)
        _text(p, str(i), 300 + 125 * i, 482, 125, 30, Qt.AlignmentFlag.AlignCenter)
    _text(p, "Human consensus" if en else "인간 합의", 95, 176, 155, 305, Qt.AlignmentFlag.AlignCenter)
    _text(p, "Claude", 300, 513, 375, 31, Qt.AlignmentFlag.AlignCenter)


def write_chart(chart, root: Path, *, language="ko", status=""):
    from session_analyzer.report import write_csv

    if QGuiApplication.instance() is None:
        raise RuntimeError("그래프를 내보내려면 Qt 애플리케이션이 필요합니다.")
    target = root / chart.path
    target.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(SIZE[0] * 3, SIZE[1] * 3, QImage.Format.Format_RGB32)
    image.setDotsPerMeterX(11811)
    image.setDotsPerMeterY(11811)
    painter = QPainter(image)
    try:
        painter.scale(3, 3)
        paint(painter, chart, language=language, status=status)
    finally:
        painter.end()
    if not image.save(str(target.with_suffix(".png")), "PNG"):
        raise OSError(f"그래프를 저장할 수 없습니다. {target}")
    generator = QSvgGenerator()
    generator.setFileName(str(target.with_suffix(".svg")))
    generator.setSize(QSize(*SIZE))
    generator.setViewBox(QRectF(0, 0, *SIZE))
    generator.setTitle(chart.title)
    generator.setDescription(" · ".join(filter(None, (chart.unit, sample_caption(chart, language == "en"), chart.basis))))
    painter = QPainter(generator)
    try:
        if not painter.isActive():
            raise OSError(f"SVG를 저장할 수 없습니다. {target}")
        paint(painter, chart, language=language, status=status)
    finally:
        painter.end()
    write_csv(target.with_suffix(".csv"), chart.rows)
    return target
