"""Reproducible local report bundles with presentation and machine-readable outputs."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from session_analyzer.report import safe_name, write_csv

from ..dataset import atomic_json
from ..hovie import NOTE_READY
from ..storage import utc_now
from . import VERSION
from .charts import catalogue, write_chart
from .inputs import file_hash, require
from .metrics import LABELS, REPEATS, SUBSCORES, Filters, analyze
from .xlsx import write_xlsx

REFERENCES = (
    ("StreamArena (2026)", "https://arxiv.org/abs/2608.05703"),
    ("Best Practices for the Human Evaluation of Automatically Generated Text (INLG 2019)",
     "https://aclanthology.org/W19-8643/"),
    ("Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (NeurIPS 2023)",
     "https://papers.nips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html"),
)
DEFINITIONS = [
    {"metric": "완전 정답률 (%)", "definition": "일반 2점 수 / 유효 일반 문항 수 × 100"},
    {"metric": "부분·오답률 (%)", "definition": "일반 1·0점 수 / 유효 일반 문항 수 × 100"},
    {"metric": "정규화 품질 (%)", "definition": "문항별 0~2 환산 점수 평균 × 50. 유사 문제 총점은 먼저 3으로 나눔"},
    {"metric": "유사 문제 생성 (%)", "definition": "유효 문항의 세 항목 총점 평균 / 6 × 100"},
    {"metric": "정확도 차이 (%p)", "definition": "두 조건 모두 점수가 유효한 동일 일반 문항에서 완전 정답률 차이"},
    {"metric": "조건 시작 지연 (s)", "definition": "CLUE 내부 조건 실제 시작부터 첫 텍스트 또는 성공 완료"},
    {"metric": "질문 전송 기준 지연 (s)", "definition": "질문 전송부터 첫 텍스트 또는 성공 완료. CLUE 전처리와 스케줄 지연이 이미 포함됨"},
    {"metric": "Hovie 노트 대기 (s)", "definition": "강의 정지부터 정지 시점 맥락 처리로 판단한 노트 생성 완료까지"},
    {"metric": "Hovie 시스템 중심 지연 (s)", "definition": "노트 대기와 질문 후 응답시간의 합. 추가 갱신이 없는 연속 질문에서는 질문 후 응답시간"},
    {"metric": "분포", "definition": "표본 SD(n−1), P95 및 사분위수는 순서 통계량 선형 보간. 공란 또는 N/A는 미계측"},
    {"metric": "토큰·비용", "definition": "저장된 usage / 추정 USD만 사용. 캐시와 추론 토큰은 중복 합산하지 않음"},
    {"metric": "절감률 (%)", "definition": "같은 문항의 비교 값이 모두 유효할 때 (Baseline−Full)/Baseline×100"},
    {"metric": "프레임", "definition": "현재 논리 보존량과 누적 쓰기는 질문 스냅샷 값. 공통 증거 및 FIFO 공유값 별도"},
    {"metric": "Cohen κ", "definition": "동일한 평가자 쌍의 최초 독립 평가. 이차 가중치는 점수 차이²/4"},
    {"metric": "95% CI", "definition": "강의별 층화, 동일 문항 쌍 보존, 고정 시드 백분위 부트스트랩"},
    {"metric": "기술적 답변 생성 실패", "definition": "원본에서 확인한 최종 생성 실패의 시스템 파생 점수만 0"},
]


def banner(data, language="ko"):
    if language == "en":
        status = ("Final analysis" if data["analysis_final"] else
                  "Human scores finalized · analysis pending" if data["human_confirmed"] else "Provisional · blinded")
        return "SYNTHETIC TEST DATA · " + status if data["synthetic"] else status
    return ("합성 테스트 데이터 · " if data["synthetic"] else "") + data["status"]


def _overview(data):
    counts = data["progress"]["totals"]
    return [{"metric": "상태", "value": banner(data)},
            {"metric": "응답시간 해석", "value": data["timing_limitation"]},
            *({"metric": k, "value": v} for k, v in counts.items())]


def _score_view(rows, source):
    keys = (("human_1", "human_2", "human_originals", "consensus", "consensus_method", "consensus_record",
             "system_vector", "system_score", "system_score_reason")
            if source == "human" else ("claude_status", "claude_vote", "claude_result"))
    names = ("human_1", "human_2", "consensus", "system") if source == "human" else ("claude",)
    numeric = tuple(f"{name}_{part}" for name in names for part in ("total", *SUBSCORES))
    return [{k: r.get(k) for k in ("question_id", "answer_id", "condition", "scope", *numeric, *keys)} for r in rows]


def _lecture_sheets(lecture, data):
    run = lecture.original["run"]
    tables = data["tables"]

    def sheet(*names):
        return [r for name in names for r in tables.get(name, []) if r.get("lecture_id") == lecture.lecture_id]

    rows = sheet("raw_results")
    meta = [{"metric": k, "value": v} for k, v in {
        "status": banner(data), "lecture_id": lecture.lecture_id, "title": run["dataset"]["title"],
        "run_id": lecture.run_id, "owner": lecture.owner, "dataset_version": run["dataset"]["version"],
        "run_status": run["status"], "settings": run["settings"] if data["human_confirmed"] else None,
        "응답시간 해석": data["timing_limitation"],
        "code_revision": run["settings"].get("code_revision") if data["human_confirmed"] else None,
        "environment": {key: run["settings"].get(key) for key in ("os", "cpu", "hardware", "python")}
        if data["human_confirmed"] else None,
        "claude_model": lecture.claude["model_name"] if lecture.claude and data["human_confirmed"] else None,
        "claude_prompt_version": lecture.claude["prompt_version"] if lecture.claude and data["human_confirmed"] else None,
    }.items()]
    return {
        "01_Overview": meta, "02_Questions": sheet("questions"), "03_Answers": rows,
        "04_Human_Scores": _score_view(rows, "human"), "05_Claude_Scores": _score_view(rows, "claude"),
        "06_Latency": sheet("latency_rows", "latency"), "07_Tokens_Cost": sheet("token_rows", "tokens_cost"),
        "08_Frames_Storage": sheet("frames_storage"), "09_Errors_Retries": sheet("stability_rows", "attempts", "error_events"),
        "10_Summary": sheet("lectures") + [r for r in tables["reliability"] if r["group"] == "lecture"
                                           and r["identity"] == lecture.lecture_id],
        ("11_Hovie_Note_Ready" if data.get("hovie_condition") == NOTE_READY else "11_Hovie_Additional"):
        [r for r in rows if r["scope"] == "additional"] + sheet(
            "hovie_deltas", "hovie_missing", "hovie_latest_latency", "hovie_latest_latency_rows"),
    }


def _full_sheets(data):
    def sheet(*names):
        return [r for name in names for r in data["tables"].get(name, [])]

    return {
        "01_Overview": _overview(data),
        "02_Experiment1": sheet("experiment1"), "03_Experiment2": sheet("experiment2"),
        "04_Question_Types": sheet("question_types", "question_counts"), "05_Lectures": sheet("lectures"),
        "06_Problem_Generation": sheet("problem_generation"), "07_Paired_Comparison": sheet("paired_comparison"),
        "08_Latency": sheet("latency"), "09_Tokens_Cost": sheet("tokens_cost", "token_savings"),
        "10_Frames_Storage": sheet("frame_summary", "frames_storage"), "11_Reliability": sheet("reliability"),
        "12_Claude_Validation": sheet("claude_validation", "claude_ranking", "claude_coverage"),
        ("13_Hovie_Note_Ready" if data.get("hovie_condition") == NOTE_READY else "13_Hovie_Additional"):
        sheet("hovie_additional", "hovie_deltas", "hovie_missing", "hovie_latest_latency"),
        "14_Statistics": sheet("statistics"), "15_Objectives": sheet("objectives"),
        "16_Errors_Retries": sheet("stability", "attempts", "error_events"),
        "17_Raw_Results": sheet("raw_results"), "18_Consensus_Log": sheet("consensus_log"),
        "19_Data_Quality": sheet("progress", "data_quality", "execution_settings", "execution_environment",
                                 "incomplete_runs"), "20_Metric_Definitions": DEFINITIONS,
    }


def _fmt(value):
    return f"{value:.2f}" if value is not None else "N/A"


def summary(data):
    t = data["tables"]
    p = data["progress"]["totals"]
    modern = data.get("hovie_condition") == NOTE_READY
    old_gaps = "" if modern else f"Hovie 추가 미등록 {p.get('hovie_missing', 0)}건, "
    lines = ["# CLUE 최종 평가 요약", "", f"**{banner(data)}**", "",
             f"강의 {p.get('lectures', 0)}/4개, 등록 문항 {p.get('questions', 0)}/60개, "
             f"기본 답변 {p.get('base_answers', 0)}/360개, 인간 채점 {p.get('human_base', 0)}/720건, "
             f"Claude 유효 기본 채점 {p.get('claude_valid', 0)}/360건.",
             "독립 표본은 문항입니다. 같은 Full 답변을 두 실험에서 참조합니다.", "",
             "## 분석 설정", "", f"- 필터 {data['settings']['filters']}",
             f"- 부트스트랩 시드 {data['settings']['bootstrap_seed']}, 반복 {data['settings']['bootstrap_repetitions']:,}회.",
             "", "## 데이터 검증", "",
             f"- 남은 합의 {p.get('pending_consensus', 0)}건, {old_gaps}"
             f"Claude 평가 불가 {p.get('claude_unscorable', 0)}건, 채점 오류 {p.get('claude_error', 0)}건.",
             *("- " + issue.replace("\n", " ") for issue in data["progress"]["issues"])]
    if data["human_confirmed"]:
        lines.extend(["", "## 실험 1과 실험 2", "",
                      "실험 1은 멀티모달 맥락 활용 효과를 살펴봅니다. Baseline은 StreamArena의 최근 맥락 접근을 "
                      "참고했으며, Hovie는 외부 서비스 비교입니다.", ""])
        for key in ("experiment1", "experiment2"):
            lines += [f"### {'멀티모달 맥락 활용 효과' if key == 'experiment1' else '기존 시스템 대비 성능'}", "",
                      "| 조건 | 일반 완전 정답률 (%) | 일반 n | 유사 문제 품질 (%) | 생성 n | 통합 품질 (%) | 전체 n |",
                      "|---|---:|---:|---:|---:|---:|---:|",
                      *(f"| {LABELS[r['condition']]} | {_fmt(r['exact_pct'])} | {r['qa_n']} | "
                        f"{_fmt(r['generated_quality_pct'])} | {r['generated_n']} | {_fmt(r['normalized_quality_pct'])} | "
                        f"{r['valid_questions']} |" for r in t[key]),
                      "", f"[완전 정답률 그래프](charts/{key}/exact-accuracy.png)", ""]
        lines.extend(f"- Full vs {LABELS[r['right']]} · 정확도 {_fmt(r['accuracy_difference_pp'])} %p "
                     f"(일반 n={r['qa_n']}) · 승/무/패 {r['wins']}/{r['ties']}/{r['losses']} (n={r['n']}) · "
                     f"첫 응답 평균 차이 {_fmt(r['first_response_s_difference'])}초 (n={r['first_response_s_pairs']}) · "
                     f"완료 평균 차이 {_fmt(r['total_response_s_difference'])}초 (n={r['total_response_s_pairs']})"
                     for r in t["paired_comparison"])
        lines += ["", "강의별 층화 95% 신뢰구간", "",
                  *(f"- {r['condition']} · {r['metric']} {_fmt(r['estimate'])} "
                    f"[{_fmt(r['low95'])}, {_fmt(r['high95'])}] (n={r['n']})"
                    for r in t["statistics"] if r["condition"].startswith("full"))]
        title = "최신 맥락 문항" if modern else "최신 맥락 추가 실험"
        description = (f"Full과 Hovie 양쪽에 점수가 있는 문항 {len(t['hovie_deltas'])}개." if modern
                       else f"세 조건의 공통 문항 {len(t['hovie_deltas'])}개. 5초와 30초는 이전 실험의 시간 조건입니다.")
        lines += ["", f"## {title}", "", description, "",
                  *(f"- {LABELS[r['condition']]} · 완전 정답률 {_fmt(r['exact_pct'])}% (n={r['qa_n']}) · "
                    f"품질 {_fmt(r['normalized_quality_pct'])}% (n={r['valid_questions']})" for r in t["hovie_additional"]),
                  *(f"- {LABELS[r['condition']]} · {r['metric']} 중앙값 {_fmt(r['median'])} s "
                    f"(n={r['count']}) · {r['measurement_basis']}" for r in t["hovie_latest_latency"]
                    if "lecture_id" not in r and r["count"]),
                  "", "## 시스템 효율성과 목표", "",
                  *(f"- {LABELS[r['condition']]} · {r['metric']} 중앙값 {_fmt(r['median'])} s, P95 {_fmt(r['p95'])} s "
                    f"(n={r['count']}) · {r['measurement_basis']}" for r in t["latency"]
                    if "lecture_id" not in r and "sample_kind" not in r and "question_flow" not in r
                    and r["metric"] in (("evaluation_submit_to_first_s", "evaluation_submit_to_done_s") if modern
                                        else ("first_response_s", "total_response_s"))),
                  *(f"- {r['metric']} · Full−Baseline 합계 차이 {_fmt(r['full_minus_baseline_sum'])} · "
                    f"절감률 {_fmt(r['savings_pct'])}% (대응 n={r['n']})" for r in t["token_savings"]),
                  *(f"- {LABELS[r['condition']]} · {r['metric']} 스냅샷 평균 {_fmt(r['mean'])} (n={r['count']})"
                    for r in t["frame_summary"] if r["metric"] in
                    ("retained_bytes", "cumulative_written_bytes", "reduction_pct") and r["condition"] in
                    ("full", "recent_window")),
                  *(f"- {r['metric']} · **{r['status']}** · 측정 {_fmt(r['measured'])} {r['unit']} "
                    f"· 목표 {r['target']} {r['unit']} (n={r['n']})" for r in t["objectives"])]
    lines += ["", "## 최초 채점자 신뢰도와 Claude 교차 검증", "",
              *(f"- 인간 {r['identity']} · {r['scope']} · {r['component']} · 일치율 {_fmt(r['exact_pct'])}% · "
                f"κ {_fmt(r['cohen_kappa'])} · 이차 가중 κ {_fmt(r['quadratic_kappa'])} (n={r['n']})"
                for r in t["reliability"] if r["question_type"] == "all" and r["group"] in ("lecture", "overall"))]
    if data["human_confirmed"]:
        lines += [*(f"- {r['comparison']}–Claude · {r['scope']} · {r['component']} · 일치율 {_fmt(r['exact_pct'])}% · "
                    f"κ {_fmt(r['cohen_kappa'])} · 이차 가중 κ {_fmt(r['quadratic_kappa'])} (n={r['n']})"
                    for r in t["claude_validation"] if r["group"] == "combined"),
                  "", "공통 문항 조건별 순위", "",
                  "| 조건 | 평가 | 완전 정답률 순위 | 일반 공통 n | 통합 품질 순위 | 전체 공통 n |",
                  "|---|---|---:|---:|---:|---:|",
                  *(f"| {LABELS[r['condition']]} | {r['rater']} | {_fmt(r['exact_pct_rank'])} | "
                    f"{r['qa_n']} | {_fmt(r['normalized_quality_pct_rank'])} | {r['valid_questions']} |"
                    for r in t["claude_ranking"])]
    lines += ["", "## 평가 한계", "",
              "- 강의 4개와 해당 문항에 대한 결과입니다. 신뢰구간은 새로운 강의로의 일반화를 입증하기에 부족합니다.",
              "- 팀원 채점, 원본 접근 권한, 답변 문체의 단서가 블라인드에 영향을 줄 수 있습니다.",
              "- Claude 판단과 같은 묶음에 들어간 답변 간 영향이 남을 수 있습니다. 외부 Hovie의 내부 구현과 모델은 통제할 수 없습니다.",
              "- 평가 중 동시 실행과 자원 경합, 공통 전처리 및 순차 시작이 발생합니다. 서비스 전송 후 지연과 별도로 해석합니다.",
              f"- {data['timing_limitation']}",
              "- 유의성 검정과 순위 상관은 생략했습니다. 대응 효과 크기와 실제 공통 표본 수를 제시합니다.",
              "", "## 참고문헌", "", *(f"- [{title}]({url})" for title, url in REFERENCES), ""]
    return "\n".join(lines)


def checksum(path):
    with path.open("rb") as stream:
        return file_hash(stream)


def export_bundle(store, revision, output_root: Path, *, language="ko", filters=Filters()):
    require(language in ("ko", "en"), "그래프 언어를 선택하세요.")
    review = store.review(revision)
    data = analyze(review, filters, repetitions=REPEATS)
    synthetic = data["synthetic"]
    data["settings"].update({"language": language, "synthetic": synthetic, "png_dpi": 300})
    generated_at = utc_now()
    export_id = uuid4().hex
    kind = "synthetic" if synthetic else "analysis"
    name = f"{kind}-v{revision:03d}-{datetime.fromisoformat(generated_at):%Y%m%d-%H%M%S}-{export_id[:8]}"
    root = output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    sources = [{k: v for k, v in s.items() if k not in ("payload", "original_path")} for s in review.sources]
    for item, src in zip(sources, review.sources):
        payload = src["payload"]
        if payload.get("manifest"):
            keys = ("package_id", "evaluation_hash", "collection_hash", "dataset_version",
                    "scoring_package", "owner_id", "missing_media")
            item["source_identity"] = {k: payload["manifest"][k] for k in keys}
        else:
            keys = ("package_id", "package_hash", "scoring_id", "evaluator_type", "evaluator_id", "dataset_version",
                    "model_name", "model_version", "settings", "prompt_version", "prompt_hash")
            item["source_identity"] = {k: payload[k] for k in keys if k in payload
                                       and (data["human_confirmed"] or k not in ("settings", "model_name", "model_version"))}
    scope = {k: v for k, v in review.version.items() if k not in ("human_pin", "final_pin")}
    data.update({"schema_version": VERSION, "analysis_run_id": export_id, "created_at": generated_at,
                 "revision": scope, "revision_history": store.versions(), "sources": sources,
                 "source_selections": review.selections,
                 "manual_consensus_history": store.decision_history(revision) if data["human_confirmed"] else [],
                 "metric_definitions": DEFINITIONS, "references": REFERENCES, "export_history": store.exports()})
    with TemporaryDirectory(prefix=".clue-export-", dir=root) as tempdir:
        stage = Path(tempdir) / "bundle"
        stage.mkdir()
        (stage / "lectures").mkdir()
        (stage / "csv").mkdir()
        status = banner(data)
        write_xlsx(stage / "CLUE_Final_Evaluation.xlsx", _full_sheets(data), status)
        for lecture_id, lecture in sorted(review.lectures.items()):
            write_xlsx(stage / "lectures" / f"CLUE_{safe_name(lecture_id)}_Evaluation.xlsx", _lecture_sheets(lecture, data), status)
        for table, rows in data["tables"].items():
            labeled = [{"analysis_status": status, **row} for row in rows]
            write_csv(stage / "csv" / (table + ".csv"), labeled, None if labeled else ["analysis_status"])
        charts = catalogue(data, language)
        for chart in charts:
            write_chart(chart, stage / "charts", language=language, status=banner(data, language))
        data["charts"] = [{"path": chart.path, "title": chart.title, "unit": chart.unit, "mode": chart.mode, "basis": chart.basis,
                           "source": f"charts/{chart.path}.csv", "values": chart.rows} for chart in charts]
        (stage / "CLUE_Evaluation_Summary.md").write_text(summary(data), encoding="utf-8")
        atomic_json(stage / "analysis_results.json", data)
        assets = {p.relative_to(stage).as_posix(): checksum(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {"schema_version": VERSION, "analysis_run_id": export_id, "revision": scope, "status": status,
                    "created_at": generated_at, "sources": sources, "settings": data["settings"],
                    "data_quality": data["progress"], "files": assets}
        atomic_json(stage / "analysis_manifest.json", manifest)
        manifest_hash = checksum(stage / "analysis_manifest.json")
        stage.rename(target)
    store.log_export(revision, target, manifest_hash, data["settings"])
    return target
