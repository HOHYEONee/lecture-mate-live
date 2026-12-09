"""Measurement scopes and unit conversions for the original STEP 1 records."""

from collections import Counter, defaultdict
from datetime import datetime

from session_analyzer.analysis import number

from ..dataset import TYPES
from ..hovie import HOVIE_CONDITIONS, METRICS as HOVIE_TIMINGS, NOTE_READY
from ..storage import CONDITIONS

LATENCY = ("first_response", "total_response", "context", "api", "preprocess", "preprocess_snapshot_delay",
           "snapshot_to_schedule", "planned_delay", "scheduling_lag", "retry", "elapsed_from_first_start",
           "successful_request_first_text", "successful_request_api", "automatic_backoff")
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens", "cache_write_tokens",
                "cache_write_12h_tokens", "reasoning_tokens")
TOKEN_METRICS = (*TOKEN_FIELDS, "api_total_tokens", "input_plus_output_tokens", "total_tokens",
                 "api_calls", "api_cost_usd", "successful_generation_usd", "failed_attempt_usd",
                 "retry_attempt_usd", "auxiliary_api_cost_usd")
ERROR_CODES = {
    "ratelimiterror": "rate_limit", "rate_limit_exceeded": "rate_limit",
    "apiconnectionerror": "network", "connecterror": "network", "connectionerror": "network",
    "apitimeouterror": "timeout", "timeouterror": "timeout", "readtimeout": "timeout", "connecttimeout": "timeout",
    "llm_context_limit": "context", "context_length_exceeded": "context", "context_error": "context",
    "raw_window_finalize_failed": "storage", "storage_error": "storage",
}


def seconds(value):
    n = number(value)
    return n / 1000 if n is not None else None


def elapsed(start, end):
    if not isinstance(start, str) or not isinstance(end, str):
        return None
    try:
        return number((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


def tokens(result, attempts):
    usage = result.get("usage") or {}
    raw = {f: number(usage.get(f)) for f in TOKEN_FIELDS}
    inp, out = raw["input_tokens"], raw["output_tokens"]
    api_total = number(usage.get("total_tokens"))
    subtotal = inp + out if inp is not None and out is not None else None

    def estimate(subset):
        amounts = [number(a.get("api_cost_usd")) for a in subset]
        return sum(amounts) if amounts and None not in amounts else None

    calls = [a for a in attempts if a.get("api_attempt") is True]
    return {**raw, "api_total_tokens": api_total, "input_plus_output_tokens": subtotal,
            "total_tokens": api_total if api_total is not None else subtotal,
            "total_tokens_basis": "API" if api_total is not None else "input + output" if subtotal is not None else None,
            "api_calls": number(result.get("api_calls")), "api_cost_usd": number(result.get("api_cost_usd")),
            "successful_generation_usd": estimate([a for a in calls if a.get("state") == "success"]),
            "failed_attempt_usd": estimate([a for a in calls if a.get("state") == "failed"]),
            "retry_attempt_usd": estimate([a for a in calls if a.get("attempt_no", 1) > 1]),
            "auxiliary_api_cost_usd": number(result.get("auxiliary_api_cost_usd")),
            "price_basis": "저장된 사용량 기준 추정 USD",
            "pricing_source": result.get("pricing_source"), "pricing_date": result.get("pricing_date"),
            "response_models": sorted({a["response_model"] for a in attempts if a.get("response_model")})}


def latency(identity, result, state, submitted, attempts, internal):
    recorder = result.get("recorder") or {}
    note_ready = identity.get("condition") == NOTE_READY
    observed = (recorder.get("result") or {}).get("events") or {}
    external_metrics = result.get("metrics") or {}
    recorded = {k + "_s": seconds(result.get(k + "_ms")) for k in LATENCY} if internal else {}
    if not internal:
        recorded = {k: number(result.get(k)) for k in ("first_response_s", "total_response_s", "question_wait_s")}
        if note_ready:
            recorded.update({key: number(external_metrics.get(key)) for key in HOVIE_TIMINGS
                             if key != "first_response_sec"})
            recorded["first_response_sec"] = recorded["first_response_s"]
            recorded["complete_response_sec"] = recorded["total_response_s"]
            recorded["pre_question_wait_sec"] = recorded["question_wait_s"]
    if state is not False:
        for metric in ("first_response_s", "total_response_s"):
            recorded[metric] = None
        if note_ready:
            for metric in ("first_response_sec", "complete_response_sec", "answer_stream_sec", "end_to_end_first_sec",
                           "end_to_end_complete_sec", "system_first_response_sec", "system_complete_response_sec"):
                recorded[metric] = None
    external_first = recorded.get("first_response_s")
    external_done = recorded.get("total_response_s")
    submitted = submitted if internal else (observed.get("question_submit") or {}).get("timestamp")
    first_at = result.get("first_text_at") if internal else (observed.get("first_answer") or {}).get("timestamp")
    done_at = result.get("generated_at") if internal else (observed.get("answer_complete") or {}).get("timestamp")
    return {**identity, "generation_failed": state, **recorded,
            "sample_kind": ("success_retry" if len(attempts) > 1 else "success_first" if attempts else "retry_unrecorded")
            if state is False and internal else "success_external" if state is False else
            "failed" if state is True else "incomplete",
            "request_start_basis": "조건 실제 시작" if internal else "Hovie 사용자 메시지 제출",
            "measurement_method": result.get("measurement_method") if note_ready else "internal" if internal else "manual",
            "evaluation_submit_to_first_s": (elapsed(submitted, first_at) if internal else external_first)
            if state is False else None,
            "evaluation_submit_to_done_s": (elapsed(submitted, done_at) if internal else external_done)
            if state is False else None,
            "submitted_at": submitted, "condition_started_at": result.get("started_at"),
            "first_text_at": first_at, "generated_at": done_at}


def frame_record(identity, result, snapshot, prompt):
    condition = identity["condition"]
    policies = snapshot.get("storage_metrics") or {}
    policy = result.get("storage_metrics") or policies.get(condition) or {}
    physical = policies.get("physical_shared") or {}
    captured, retained = number(policy.get("captured_count")), number(policy.get("stored_count"))
    comparable = condition == "full" and bool(captured) and retained is not None and retained <= captured
    parts = prompt.get("parts") if prompt else None
    return {**identity, "snapshot_id": snapshot.get("snapshot_id"), "reused_snapshot": snapshot.get("reused"),
            "policy": policy.get("policy"), "scope_basis": "질문 시점 스냅샷의 조건별 논리 저장",
            "periodic_capture_count": captured if condition in ("full", "recent_window", "c") else None,
            "retained_frames": retained, "retained_bytes": number(policy.get("bytes")),
            "cumulative_write_count": number(policy.get("cumulative_write_count")),
            "cumulative_written_bytes": number(policy.get("cumulative_written_bytes")),
            "reduction_pct": (captured - retained) / captured * 100 if comparable else None,
            "question_extra_capture": int(snapshot["submit_frame"] is not None)
            if condition == "full" and "submit_frame" in snapshot and not snapshot.get("reused") else None,
            "ai_input_images": sum(isinstance(part, dict) and "image" in part for part in parts)
            if isinstance(parts, list) else None,
            "shared_archive_bytes": number(physical.get("raw_snapshot_archive_bytes")) if condition == "full" else None,
            "shared_question_jpeg_bytes": number(physical.get("question_jpeg_bytes")) if condition == "full" else None,
            "shared_with": policy.get("shared_with")}


def error_category(code):
    return ERROR_CODES.get(str(code).casefold(), "other")


def performance(review, rows, describe, matched, *, latest_conditions):
    by_identity = {(r["run_id"], r["question_id"], r["condition"]): r for r in rows}
    latency_rows, token_rows, frames, attempts, events, stability_rows = [], [], [], [], [], []
    for lecture in review.lectures.values():
        run = lecture.original["run"]
        questions = {q["question_id"]: q for q in run["questions"]}
        dataset_questions = {q["question_id"]: q for q in run["dataset"]["questions"]}
        submissions = {s["question_id"]: s["metadata"] for s in run["submissions"]}
        aid_to_identity = {}
        by_answer = defaultdict(list)
        for row in run["attempts"]:
            by_answer[row["answer_id"]].append({**row["record"], "attempt_no": row["attempt_no"]})
        hovie = [{**h, "condition_id": HOVIE_CONDITIONS[h["variant"]]}
                 for h in run["hovie"]]
        for r in [*run["conditions"], *hovie]:
            qid, cond, aid = r["question_id"], r["condition_id"], r["answer_id"]
            row = by_identity.get((lecture.run_id, qid, cond))
            if row is None:
                continue
            identity = {key: row[key] for key in ("run_id", "lecture_id", "question_id", "question_type",
                                                  "answer_id", "condition", "scope")}
            if cond == NOTE_READY:
                identity["question_flow"] = "follow_up" if dataset_questions[qid]["follow_up"] else "standalone"
            aid_to_identity[aid] = identity
            result = r.get("result") or r.get("record") or {}
            internal = cond in CONDITIONS
            trail = sorted(by_answer[aid], key=lambda a: a["attempt_no"])
            metadata = questions.get(qid, {}).get("metadata", {})
            submitted = (metadata.get("submitted_at") or submissions.get(qid, {}).get("submitted_at")) if internal else None
            state = row["generation_failed"]
            final_status = r.get("status") or ("failed" if state is True else "saved" if state is False else "missing")
            row["source_status"] = final_status
            row["context_refs"] = r.get("input")
            latency_rows.append(latency(identity, result, state, submitted, trail, internal))
            external_trail = [entry for entry in (result.get("recorder") or {}).get("attempts", ())
                              if entry.get("outcome") in {"saved", "failed"} and entry.get("submitted_question")]
            counted = len(trail) if trail else len(external_trail) or None
            requested = (1 if r.get("started_at") or trail or result.get("started_at") or state is False
                         else None) if internal else counted or 1
            if external_trail:
                row["retried"] = len(external_trail) > 1
            stability_rows.append({
                **identity, "final_status": final_status, "request_count": requested,
                "success": int(state is False), "terminal_failure": int(state is True),
                "missing_outcome": int(state is None),
                "first_attempt_failure": int(trail[0]["state"] == "failed") if trail
                else int(external_trail[0]["outcome"] == "failed") if external_trail else None,
                "attempts_observed": counted, "retried_answers": int(counted > 1) if counted else None,
                "retry_count": max(counted - 1, 0) if counted else None,
                "recovered_after_retry": int(counted > 1 and state is False) if counted else None,
            })
            if not internal and state is True:
                failure = ((result.get("recorder") or {}).get("result") or {}).get("events", {}).get("generation_failure") or {}
                reason = failure.get("data", {}).get("reason")
                events.append({**identity, "event_source": "hovie_recorder" if failure else "manual_hovie",
                               "error_code": reason, "category": "timeout" if reason == "answer_timeout" else "unclassified",
                               "event_at": failure.get("timestamp") or result.get("recorded_at"), "detail": result.get("notes")})
            if not internal:
                continue
            token_rows.append({**identity, **tokens(result, trail)})
            snapshot = questions.get(qid, {}).get("snapshot") or {}
            snapshot = {**snapshot, "snapshot_id": questions.get(qid, {}).get("snapshot_id")}
            frames.append(frame_record(identity, result, snapshot, r.get("input")))
            for attempt in trail:
                item = {**identity, "api_s": seconds(attempt.get("api_ms")), "attempt_duration_s": elapsed(
                    attempt.get("started_at"), attempt.get("ended_at")), **attempt}
                attempts.append(item)
                if attempt.get("state") == "failed":
                    events.append({**identity, "event_source": "attempt", "error_code": attempt.get("error_code"),
                                   "category": error_category(attempt.get("error_code")),
                                   "event_at": attempt.get("ended_at"), "attempt_no": attempt["attempt_no"],
                                   "detail": attempt.get("error_message")})
        for item in run["diagnostics"]:
            record = item["record"]
            identity = aid_to_identity.get(record.get("answer_id"))
            if identity is None and (record.get("answer_id") or record.get("condition_id")):
                continue
            code = record.get("code") or record.get("error")
            events.append({**(identity or {"run_id": lecture.run_id, "lecture_id": lecture.lecture_id}),
                           "event_source": "diagnostic", "error_code": code, "category": error_category(code),
                           "event_at": item.get("occurred_at"), "detail": record})

    def groups(data, *fields):
        indexed = defaultdict(list)
        for row in data:
            indexed[tuple(row.get(f) or "" for f in fields)].append(row)
        return [(dict(zip(fields, key)), items) for key, items in sorted(indexed.items())]

    def summaries(data, dims, metrics):
        return [{**ident, "metric": metric, **describe([r.get(metric) for r in subset])}
                for ident, subset in groups(data, *dims) for metric in metrics]

    normal_metrics = (*(f"{metric}_s" for metric in LATENCY), "evaluation_submit_to_first_s",
                      "evaluation_submit_to_done_s", "question_wait_s")
    modern = NOTE_READY in latest_conditions
    if modern:
        normal_metrics += HOVIE_TIMINGS
    base_latency_rows = [r for r in latency_rows if r["scope"] == "base"]
    latest_latency_rows = [r for r in latency_rows if r["question_type"] == TYPES[-1]
                           and r["condition"] in latest_conditions]

    def measurement_basis(row):
        metric, internal = row["metric"], row["condition"] in CONDITIONS
        if metric in ("first_response_s", "total_response_s"):
            return "내부 조건 실제 시작부터 성공 시 첫 텍스트·완료까지" if internal else "Hovie 질문 전송부터 첫 본문·완료까지"
        if metric == "question_wait_s":
            return None if internal else "Hovie 질문 전 대기"
        if metric in ("evaluation_submit_to_first_s", "evaluation_submit_to_done_s"):
            return "평가 질문 전송부터 첫 텍스트·완료까지"
        if metric in HOVIE_TIMINGS:
            return None if internal else "Hovie DOM 관측 또는 수동 보정 · 노트 갱신 대기는 맥락 준비의 대리 지표"
        if not internal:
            return None
        return f"STEP 1 {metric.removesuffix('_s')}_ms (초 환산)"

    def timing_summary(records, dimensions, metrics, scope):
        return [{**r, "scope": scope, "measurement_basis": measurement_basis(r)}
                for r in summaries(records, dimensions, metrics)]

    latency_stats = timing_summary(base_latency_rows, ("condition",), normal_metrics, "base")
    latency_stats += timing_summary(base_latency_rows, ("lecture_id", "condition"), normal_metrics, "base")
    latency_stats += timing_summary(base_latency_rows, ("condition", "sample_kind"), normal_metrics, "base")
    if modern:
        latency_stats += timing_summary([r for r in base_latency_rows if r.get("question_flow")],
                                        ("condition", "question_flow"), HOVIE_TIMINGS, "base")
    latest_metrics = ("evaluation_submit_to_first_s", "evaluation_submit_to_done_s", *HOVIE_TIMINGS) if modern else (
        "first_response_s", "total_response_s", "question_wait_s")
    latest_latency = timing_summary(latest_latency_rows, ("condition",), latest_metrics, "latest")
    latest_latency += timing_summary(latest_latency_rows, ("lecture_id", "condition"), latest_metrics, "latest")
    failed_attempts = [r for r in attempts if r["state"] == "failed"]
    latency_stats += [{**r, "scope": "base", "measurement_basis": "내부 실패 시도"}
                      for r in summaries(failed_attempts, ("condition",), ("api_s", "attempt_duration_s"))]
    resource_stats = []
    for dimensions in (("condition",), ("lecture_id", "condition")):
        for ident, subset in groups(token_rows, *dimensions):
            for metric in TOKEN_METRICS:
                values = [r[metric] for r in subset if r[metric] is not None]
                resource_stats.append({**ident, "metric": metric, "n": len(values), "expected": len(subset),
                                       "recorded_sum": sum(values) if values else None,
                                       "complete_sum": sum(values) if values and len(values) == len(subset) else None,
                                       "mean": sum(values) / len(values) if values else None})
    reduction = []
    for metric in ("input_tokens", "total_tokens", "api_cost_usd"):
        pairs = matched(token_rows, ("full", "recent_window"), metric)
        n = len(pairs)
        full = sum(a[metric] for a, _ in pairs) if n else None
        baseline = sum(b[metric] for _, b in pairs) if n else None
        reduction.append({"metric": metric, "n": n, "full_sum": full, "baseline_sum": baseline,
                          "full_minus_baseline_sum": full - baseline if n else None,
                          "mean_difference": (full - baseline) / n if n else None,
                          "savings_pct": 100 * (baseline - full) / baseline if baseline else None})
    stability = []
    for dims in (("condition",), ("lecture_id", "condition")):
        for ident, subset in groups(stability_rows, *dims):
            output = {**ident, "answers_expected": len(subset)}
            for name in ("request_count", "success", "terminal_failure", "missing_outcome", "first_attempt_failure",
                         "attempts_observed", "retried_answers", "retry_count", "recovered_after_retry"):
                values = [r[name] for r in subset if r[name] is not None]
                output[name] = sum(values) if values else None
                output[name + "_n"] = len(values)
            observed = output["success"] + output["terminal_failure"]
            output["generation_failure_pct"] = 100 * output["terminal_failure"] / observed if observed else None
            relevant = [e for e in events if all(e.get(k) == value for k, value in ident.items())]
            counts = Counter((e["event_source"], e["category"]) for e in relevant)
            output["error_event_counts_by_source"] = {f"{s}/{c}": v for (s, c), v in sorted(counts.items())}
            stability.append(output)
    frame_stats = summaries(frames, ("condition",), (
        "periodic_capture_count", "retained_frames", "retained_bytes", "cumulative_write_count",
        "cumulative_written_bytes", "reduction_pct", "ai_input_images", "question_extra_capture"))
    return {"latency_rows": base_latency_rows, "latency": latency_stats,
            "hovie_latest_latency_rows": latest_latency_rows, "hovie_latest_latency": latest_latency, "token_rows": token_rows,
            "tokens_cost": resource_stats, "token_savings": reduction, "frames_storage": frames,
            "frame_summary": frame_stats, "attempts": attempts, "error_events": events,
            "stability_rows": stability_rows, "stability": stability}
