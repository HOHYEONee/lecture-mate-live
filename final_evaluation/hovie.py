"""Recorder interchange and Hovie evaluation conditions."""

from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

from .dataset import Dataset, QIDS

NOTE_READY = "hovie_note_ready"
LEGACY_VARIANTS = ("base_5s", "additional_30s")
HOVIE_CONDITIONS = {
    NOTE_READY: NOTE_READY,
    "base_5s": "hovie_5s",
    "additional_30s": "hovie_30s",
}
EVENT_METRICS = {
    "note_start_wait_sec": ("lecture_pause", "note_generation_start"),
    "note_generation_sec": ("note_generation_start", "note_generation_complete"),
    "note_wait_sec": ("lecture_pause", "note_generation_complete"),
    "chat_open_wait_sec": ("note_generation_complete", "chat_open"),
    "question_input_sec": ("chat_open", "question_submit"),
    "ui_operation_sec": ("note_generation_complete", "question_submit"),
    "pre_question_wait_sec": ("lecture_pause", "question_submit"),
    "first_response_sec": ("question_submit", "first_answer"),
    "complete_response_sec": ("question_submit", "answer_complete"),
    "answer_stream_sec": ("first_answer", "answer_complete"),
    "end_to_end_first_sec": ("lecture_pause", "first_answer"),
    "end_to_end_complete_sec": ("lecture_pause", "answer_complete"),
}
METRICS = (*EVENT_METRICS, "system_first_response_sec", "system_complete_response_sec")
COMPARISON_BASIS = (
    "Hovie는 정지 시점의 노트 갱신을 기다린 뒤 질문했습니다. "
    "노트 대기는 관측 가능한 맥락 준비의 대리 지표입니다. "
    "두 서비스의 고유한 절차를 적용한 서비스 수준의 품질 비교입니다."
)


def hovie_variants(run):
    variants = {row["variant"] for row in run["hovie"]}
    return LEGACY_VARIANTS if variants.intersection(LEGACY_VARIANTS) and NOTE_READY not in variants else (NOTE_READY,)


def question_text(value):
    return isinstance(value, str) and value.replace("\r\n", "\n").replace("\r", "\n")


def measured(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 86_400 or not isfinite(value):
        raise ValueError("시간 값은 0~86400초의 유한한 수 또는 null이어야 합니다.")
    return value


def event_time(left, right):
    if not isinstance(left, dict) or not isinstance(right, dict) or left.get("clock_id") != right.get("clock_id"):
        return None
    a, b = (event.get("at_ms") for event in (left, right))
    if type(a) not in (int, float) or type(b) not in (int, float) or not (0 <= a <= b <= 8.64e15):
        return None
    return (b - a) / 1000


@dataclass(frozen=True)
class RecorderPreview:
    records: dict
    missing: tuple[str, ...]
    failed: tuple[str, ...]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    unchanged: tuple[str, ...]

    @property
    def can_import(self):
        return bool(self.records) and not self.errors

    def text(self):
        sections = [
            f"등록 가능 {len(self.records)} / 예상 {len(QIDS)}문항",
            "누락 " + (", ".join(self.missing) or "없음"),
            "기술 실패 " + (", ".join(self.failed) or "없음"),
            "이미 가져온 기록 " + (", ".join(self.unchanged) or "없음"),
        ]
        for title, rows in (("확인이 필요한 기록", self.warnings), ("가져오기 오류", self.errors)):
            if rows:
                sections.append(title + "\n" + "\n".join(rows))
        return "\n\n".join(sections)


def read_recorder_file(path: Path):
    import json

    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Recorder JSON에 중복된 필드가 있습니다.")
        return obj

    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Recorder JSON 크기가 32MB를 초과했습니다.")
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)


def validated_result(row, expected):
    if (row.get("condition") != NOTE_READY or question_text(row.get("question")) != question_text(expected.question)
            or row.get("question_type") != expected.question_type or row.get("is_followup") is not expected.follow_up):
        raise ValueError("평가 조건, 질문 원문, 유형 또는 연속 질문 설정이 다릅니다.")
    failed = row.get("generation_failure")
    if type(failed) is not bool or row.get("outcome") != ("failed" if failed else "saved"):
        raise ValueError("저장 또는 실패 상태를 확인하세요.")
    submitted = row.get("submitted_question")
    if (submitted is not None or not failed) and question_text(submitted) != question_text(expected.question):
        raise ValueError("실제 전송한 질문 원문이 다릅니다.")
    answer = row.get("answer")
    if (answer is not None and not isinstance(answer, str)) or (not failed and not (answer or "").strip()):
        raise ValueError("최종 답변이 없거나 형식이 올바르지 않습니다.")
    if row.get("answer_markdown") is not None and not isinstance(row["answer_markdown"], str):
        raise ValueError("Markdown 답변 형식이 올바르지 않습니다.")
    if type(row.get("note_refresh_required")) is not bool or not expected.follow_up and not row["note_refresh_required"]:
        raise ValueError("노트 갱신 조건을 확인하세요.")
    if row.get("measurement_method") not in {"dom", "manual", "mixed"}:
        raise ValueError("자동·수동 측정 출처를 확인하세요.")
    if not isinstance(row.get("notes"), str) or not isinstance(row.get("warnings"), list) or any(
            not isinstance(item, str) for item in row["warnings"]):
        raise ValueError("특이사항 또는 경고 형식이 올바르지 않습니다.")
    values, events, timeline = row.get("metrics"), row.get("events"), row.get("raw_events")
    if not isinstance(values, dict) or not isinstance(events, dict) or not isinstance(timeline, list):
        raise ValueError("원본 이벤트와 지표가 필요합니다.")
    raw_by_id = {}
    for item in timeline:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str) or item["id"] in raw_by_id
                or type(item.get("at_ms")) not in (int, float) or not 0 <= item["at_ms"] <= 8.64e15
                or not isinstance(item.get("clock_id"), str) or not isinstance(item.get("data"), dict)
                or item.get("method") not in {"dom", "manual", "recorder"}):
            raise ValueError("원본 이벤트 ID, 시각 또는 출처가 올바르지 않습니다.")
        raw_by_id[item["id"]] = item
    for label, item in events.items():
        if item is not None and (not isinstance(item, dict) or item.get("type") != label or
                                 raw_by_id.get(item.get("id")) != item):
            raise ValueError("사용한 측정 이벤트가 원본 이벤트와 일치하지 않습니다.")
    metrics = {key: measured(values.get(key)) for key in METRICS}
    for key, (left, right) in EVENT_METRICS.items():
        value = metrics[key]
        observed = event_time(events.get(left), events.get(right))
        if value is not None and (observed is None or not isclose(value, observed, rel_tol=0, abs_tol=0.000002)):
            raise ValueError(f"{key}가 원본 이벤트 시각과 일치하지 않습니다.")
    refresh = row["note_refresh_required"]
    for key, component in (("system_first_response_sec", "first_response_sec"),
                           ("system_complete_response_sec", "complete_response_sec")):
        wait, response = metrics["note_wait_sec"], metrics[component]
        calculated = response if not refresh else wait + response if wait is not None and response is not None else None
        value = metrics[key]
        if value is not None and (calculated is None or not isclose(value, calculated, rel_tol=0, abs_tol=0.000002)):
            raise ValueError(f"{key}가 대기시간과 응답시간의 합과 일치하지 않습니다.")
    if all(metrics[key] is not None for key in ("first_response_sec", "complete_response_sec")) and (
            metrics["first_response_sec"] > metrics["complete_response_sec"]):
        raise ValueError("첫 답변 표시가 답변 완료보다 늦습니다.")
    measured(row.get("lecture_time_sec"))
    return metrics


def _attempts(payload):
    attempts = payload.get("attempts")
    if not isinstance(attempts, list) or len(attempts) > 1_000:
        raise ValueError("Recorder 시도 이력 형식이 올바르지 않습니다.")
    grouped, ids = {qid: [] for qid in QIDS}, set()
    for attempt in attempts:
        if (not isinstance(attempt, dict) or attempt.get("question_id") not in QIDS
                or not isinstance(attempt.get("attempt_id"), str) or not attempt["attempt_id"]
                or attempt["attempt_id"] in ids or attempt.get("outcome") not in {"pending", "failed", "saved", "mismatch"}):
            raise ValueError("시도 이력에 잘못되거나 중복된 ID가 있습니다.")
        grouped[attempt["question_id"]].append(attempt)
        ids.add(attempt["attempt_id"])
    return grouped


def preview_recorder(dataset: Dataset, payload, existing=None):
    if (not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1
            or payload.get("format") != "hovie_evaluation_recorder" or payload.get("condition") != NOTE_READY):
        raise ValueError("Hovie Evaluation Recorder 스키마 1의 JSON을 선택하세요.")
    if not dataset.version or payload.get("dataset_version") != dataset.version or payload.get("lecture_id") != dataset.lecture_id:
        raise ValueError("현재 CLUE 실행의 강의 ID 또는 확정 데이터셋 버전과 일치하지 않습니다.")
    settings = payload.get("settings")
    if (not isinstance(settings, dict) or settings.get("note_interval_sec") != 30
            or settings.get("scene_selection") != "every_scene_change" or settings.get("playback_rate") != 1
            or any(type(settings.get(key)) is not int or not 15 <= settings[key] <= 3600
                   for key in ("note_max_wait_sec", "answer_max_wait_sec"))):
        raise ValueError("Recorder 설정이 공식 평가 조건과 일치하지 않습니다.")
    rows = payload.get("results")
    if (payload.get("expected_questions") != len(QIDS) or not isinstance(rows, list) or len(rows) > len(QIDS)
            or not all(isinstance(payload.get(key), str) and payload[key].strip()
                       for key in ("recorder_version", "session_id"))):
        raise ValueError("Recorder 세션 ID, 버전 또는 예상 문항 수를 확인하세요.")
    attempts = _attempts(payload)
    existing = existing or {}
    records, seen, failed, warnings, errors, unchanged = {}, set(), [], [], [], []
    for row in rows:
        qid = row.get("question_id") if isinstance(row, dict) else None
        if qid not in QIDS or qid in seen:
            errors.append(f"{qid!r} · 알 수 없거나 중복된 문항 ID")
            continue
        seen.add(qid)
        expected = dataset.questions[QIDS.index(qid)]
        try:
            metrics = validated_result(row, expected)
            trail = attempts[qid]
            saved = [entry for entry in trail if entry["outcome"] == "saved"]
            chosen = saved[0] if len(saved) == 1 else None
            if not saved:
                chosen = next((entry for entry in reversed(trail) if entry["outcome"] == "failed"), None)
            if chosen is None or row != chosen:
                raise ValueError("문항 결과와 시도 이력이 일치하지 않습니다.")
        except (ValueError, TypeError) as exc:
            errors.append(f"{qid} · {exc}")
            continue
        if row["generation_failure"]:
            failed.append(qid)
        key_metrics = ["first_response_sec", "complete_response_sec"]
        if row["note_refresh_required"]:
            key_metrics.extend(("note_wait_sec", "pre_question_wait_sec"))
        missing = [key for key in key_metrics if metrics[key] is None]
        if missing or row["warnings"]:
            warnings.append(f"{qid} · " + ", ".join([*(f"누락 {metric}" for metric in missing), *row["warnings"]]))
        record = {
            "question": expected.question, "question_type": expected.question_type,
            "reference_time": expected.reference_time, "trigger_condition": expected.trigger_condition,
            "answer": row["answer"] or "", "first_response_s": metrics["first_response_sec"],
            "total_response_s": metrics["complete_response_sec"], "question_wait_s": metrics["pre_question_wait_sec"],
            "target_wait_s": None, "notes": row["notes"], "failed": row["generation_failure"], "usage": None,
            "api_cost_usd": None, "api_calls": None, "control_limitation": COMPARISON_BASIS,
            "measurement_method": row["measurement_method"], "is_followup": row["is_followup"], "metrics": metrics,
            "recorder": {
                "session_id": payload["session_id"], "version": payload["recorder_version"],
                "dataset_version": dataset.version, "settings": settings,
                "attempt_id": row["attempt_id"], "result": row, "attempts": trail,
            },
        }
        previous = existing.get(qid)
        if previous:
            old = {key: value for key, value in previous.items() if key not in {"recorded_at", "prior_records"}}
            if old == record:
                unchanged.append(qid)
                continue
            if not previous.get("failed"):
                errors.append(f"{qid} · 저장 완료 답변과 충돌합니다. 기존 답변을 보존했습니다.")
                continue
            record["prior_records"] = [*previous.get("prior_records", ()),
                                       {key: value for key, value in previous.items() if key != "prior_records"}]
        records[qid] = record
    missing = tuple(qid for qid in QIDS if qid not in seen)
    return RecorderPreview(records, missing, tuple(failed), tuple(warnings), tuple(errors), tuple(unchanged))
