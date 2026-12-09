export const CONDITION = "hovie_note_ready";
export const SETTINGS = Object.freeze({ note_interval_sec: 30, scene_selection: "every_scene_change", playback_rate: 1 });
export const MILESTONES = [
  "lecture_pause", "note_generation_start", "note_generation_complete", "chat_open", "question_submit",
  "first_answer", "answer_complete", "chat_close", "generation_failure", "answer_saved", "note_ready_confirmed",
];
export const METRIC_LABELS = {
  note_start_wait_sec: "노트 작성 시작 대기",
  note_generation_sec: "노트 작성 소요",
  note_wait_sec: "노트 갱신 대기",
  chat_open_wait_sec: "채팅창 열기 대기",
  question_input_sec: "질문 입력·전송",
  ui_operation_sec: "전체 UI 조작",
  pre_question_wait_sec: "질문 전 실제 대기",
  first_response_sec: "첫 답변 표시",
  complete_response_sec: "전체 답변 완료",
  answer_stream_sec: "답변 출력 지속",
  end_to_end_first_sec: "사용자 체감 첫 응답",
  end_to_end_complete_sec: "사용자 체감 전체 응답",
  system_first_response_sec: "시스템 중심 첫 응답",
  system_complete_response_sec: "시스템 중심 전체 응답",
};

const clean = text => text.replace(/\r\n?/g, "\n");
const before = (a, b) => a && b && a.clock_id === b.clock_id && a.at_ms <= b.at_ms;
const difference = (a, b) => before(a, b) ? Math.round((b.at_ms - a.at_ms) * 1000) / 1e6 : null;
const sum = (a, b) => a === null || b === null ? null : Math.round((a + b) * 1e6) / 1e6;
const movement = new Set(["lecture_play", "lecture_seek_start", "lecture_seek", "lecture_rate", "active_video_changed",
  "lecture_source", "recorder_rebound"]);
const manualTypes = new Set(["lecture_pause", "note_generation_start", "note_generation_complete",
  "note_ready_confirmed", "question_submit", "first_answer", "answer_complete", "generation_failure"]);

export function localEvent(type, at, clockId, data = {}, method = "recorder") {
  return { id: crypto.randomUUID(), type, at_ms: at, timestamp: new Date(at).toISOString(), clock_id: clockId, method, data };
}

export function createSession(dataset, boundVideo, settings, at) {
  return {
    session_id: crypto.randomUUID(), dataset, video_id: boundVideo,
    settings: { ...SETTINGS, ...settings }, started_at: new Date(at).toISOString(),
    ended_at: null, index: 0, attempts: {},
  };
}

export function currentQuestion(session) {
  return session.dataset.questions[session.index];
}

export function attemptsFor(session, index = session.index) {
  return session.attempts[session.dataset.questions[index].question_id] || [];
}

export function activeAttempt(session) {
  return attemptsFor(session).at(-1);
}

export function arm(session, at, clockId) {
  const qid = currentQuestion(session).question_id;
  (session.attempts[qid] ||= []).push({
    attempt_id: crypto.randomUUID(), armed_at_ms: at, armed_clock_id: clockId,
    outcome: "pending", turn_id: null, notes: "", events: [],
  });
}

function clockOrder(events, clockId) {
  return events.filter(e => e.clock_id === clockId).sort((a, b) => a.at_ms - b.at_ms);
}

function context(attempt, submission) {
  const clockId = submission?.clock_id || attempt.events.at(-1)?.clock_id || attempt.armed_clock_id;
  const events = clockOrder(attempt.events, clockId).filter(e => !submission || before(e, submission));
  const reset = events.findLastIndex(e => movement.has(e.type));
  const pause = events.slice(reset + 1).findLast(e => e.type === "lecture_pause");
  const afterPause = pause ? events.filter(e => before(pause, e)) : [];
  let noteStart = null;
  let noteEnd = null;
  for (const complete of afterPause.filter(e => e.type === "note_generation_complete")) {
    const start = afterPause.findLast(e => e.type === "note_generation_start" && before(e, complete)
      && e.data.generation_id && e.data.generation_id === complete.data.generation_id);
    const manualStart = complete.method === "manual" && afterPause.findLast(
      e => e.type === "note_generation_start" && e.method === "manual" && before(e, complete),
    );
    if (start || complete.method === "manual") {
      noteStart = start || manualStart || null;
      noteEnd = complete;
      break;
    }
  }
  if (!noteEnd) noteStart = afterPause.findLast(e => e.type === "note_generation_start") || null;
  const chat = afterPause.find(e => e.type === "chat_open" && (!noteEnd || before(noteEnd, e))) || null;
  const readinessConfirmation = afterPause.findLast(e => e.type === "note_ready_confirmed") || null;
  return { pause: pause || null, noteStart, noteEnd, chat, readinessConfirmation };
}

export function resultFor(session, index, attempt) {
  const question = session.dataset.questions[index];
  const all = attempt.events;
  const lastOf = type => all.findLast(e => e.type === type && e.method === "manual")
    || all.findLast(e => e.type === type) || null;
  const submit = lastOf("question_submit");
  const { pause, noteStart, noteEnd, chat, readinessConfirmation } = context(attempt, submit);
  const refresh = !question.follow_up || Boolean(pause);
  const first = lastOf("first_answer");
  const complete = lastOf("answer_complete");
  const relevant = {
    lecture_pause: pause, note_generation_start: noteStart, note_generation_complete: noteEnd,
    chat_open: refresh ? chat : null, question_submit: submit, first_answer: first, answer_complete: complete,
    chat_close: all.findLast(e => e.type === "chat_close" && before(submit, e)) || null,
    answer_saved: lastOf("answer_saved"), generation_failure: lastOf("generation_failure"),
    note_ready_confirmed: readinessConfirmation,
  };
  const noteWait = difference(pause, noteEnd);
  const firstResponse = difference(submit, first);
  const total = difference(submit, complete);
  const firstValid = first && complete && !before(first, complete) ? null : firstResponse;
  const metrics = {
    note_start_wait_sec: difference(pause, noteStart),
    note_generation_sec: difference(noteStart, noteEnd),
    note_wait_sec: noteWait,
    chat_open_wait_sec: difference(noteEnd, chat),
    question_input_sec: difference(chat, submit),
    ui_operation_sec: difference(noteEnd, submit),
    pre_question_wait_sec: difference(pause, submit),
    first_response_sec: firstValid, complete_response_sec: total,
    answer_stream_sec: difference(first, complete),
    end_to_end_first_sec: first && complete && !before(first, complete) ? null : difference(pause, first),
    end_to_end_complete_sec: difference(pause, complete),
    system_first_response_sec: refresh ? sum(noteWait, firstValid) : firstValid,
    system_complete_response_sec: refresh ? sum(noteWait, total) : total,
  };
  const warnings = [];
  if (submit && clean(submit.data.submitted_question || "") !== clean(question.question)) warnings.push("question_mismatch");
  if (submit && refresh && !noteEnd && !readinessConfirmation) warnings.push("note_ready_unconfirmed");
  if (submit?.data.invalid_player_state) warnings.push("invalid_player_state");
  if (submit && pause?.data.playback_rate !== 1 && pause?.data.playback_rate != null) warnings.push("nonstandard_playback_rate");
  if (first && !before(submit, first) || complete && !before(submit, complete)
      || first && complete && !before(first, complete)) warnings.push("unusable_event_order_or_clock");
  if (complete && !first) warnings.push("first_answer_unobserved");
  if (!complete && lastOf("answer_completion_unobserved")) warnings.push("answer_completion_unobserved");
  if (all.some(e => e.type === "evaluation_warning" && e.data.reason === "note_timeout")) warnings.push("note_timeout");
  const methods = Object.fromEntries(MILESTONES.map(key => [key, relevant[key]?.method || "unavailable"]));
  return {
    question_id: question.question_id, question_type: question.question_type, question: question.question,
    submitted_question: submit?.data.submitted_question ?? null,
    condition: CONDITION, is_followup: question.follow_up, note_refresh_required: refresh,
    lecture_time_sec: pause?.data.lecture_time_sec ?? submit?.data.lecture_time_sec ?? null,
    answer: complete?.data.answer ?? null, answer_markdown: complete?.data.answer_markdown ?? null,
    answer_candidate: complete ? null : lastOf("answer_completion_unobserved")?.data.answer ?? null,
    events: relevant, raw_events: all, metrics, measurement_sources: methods,
    measurement_method: Object.values(methods).includes("manual")
      ? (Object.values(methods).includes("dom") ? "mixed" : "manual") : "dom",
    generation_failure: Boolean(relevant.generation_failure), outcome: attempt.outcome, warnings,
    notes: attempt.notes, attempt_id: attempt.attempt_id,
  };
}

export function recordEvent(session, event) {
  const attempt = activeAttempt(session);
  if (session.ended_at || !attempt || attempt.events.some(e => e.id === event.id)
      || event.clock_id === attempt.armed_clock_id && event.at_ms < attempt.armed_at_ms) return false;
  const { type, data, method } = event;
  const manual = method === "manual";
  if (manual && !manualTypes.has(type)) throw new Error("수동 기록을 지원하지 않는 이벤트입니다.");
  if (attempt.outcome !== "pending" && !["chat_close", "answer_saved"].includes(type)) return false;
  if (type === "question_submit") {
    if (attempt.events.some(e => e.type === type)) return false;
    attempt.turn_id = data.turn_id;
  } else if (data.turn_id && type !== "question_submit_action" && data.turn_id !== attempt.turn_id) {
    return false;
  }
  if (type === "first_answer" && !attempt.turn_id || type === "answer_complete" && (!attempt.turn_id || !data.answer?.trim())) {
    return false;
  }
  attempt.events.push(event);
  if (type === "answer_complete" || type === "generation_failure") {
    const question = currentQuestion(session);
    const submitted = attempt.events.find(e => e.type === "question_submit")?.data.submitted_question;
    const mismatch = submitted != null && clean(submitted) !== clean(question.question);
    attempt.outcome = mismatch ? "mismatch" : type === "answer_complete" ? "saved" : "failed";
  }
  return true;
}

export function deadlineFor(session) {
  const attempt = activeAttempt(session);
  if (!attempt || attempt.outcome !== "pending" || session.ended_at) return null;
  const submit = attempt.events.find(e => e.type === "question_submit");
  if (submit) return { at: submit.at_ms + session.settings.answer_max_wait_sec * 1000, type: "answer" };
  const { pause, noteEnd, readinessConfirmation } = context(attempt, null);
  if (!pause || noteEnd || readinessConfirmation
      || attempt.events.some(e => e.type === "evaluation_warning" && e.data.pause_id === pause.id)) return null;
  return { at: pause.at_ms + session.settings.note_max_wait_sec * 1000, type: "note", pauseId: pause.id };
}

export function readiness(session, live) {
  if (!live.player || live.player.video_id !== session.video_id || live.player.ad || live.player.playback_rate !== 1
      || live.player.seeking || live.player.paused !== true || !live.hovie || live.chat === "unknown") return "player";
  const attempt = activeAttempt(session);
  if (!attempt || attempt.outcome !== "pending" || attempt.turn_id) return "inactive";
  const { pause, noteEnd, readinessConfirmation } = context(attempt, null);
  if (currentQuestion(session).follow_up && !pause && live.chat === "open") return "follow_up";
  if (noteEnd || readinessConfirmation) return "ready";
  return live.note?.state === "hidden" || live.note?.state === "unknown" ? "unknown" : "waiting";
}

export function serialize(session, recorderVersion) {
  const attempts = session.dataset.questions.flatMap((_, index) => attemptsFor(session, index)
    .map(attempt => resultFor(session, index, attempt)));
  const results = session.dataset.questions.flatMap(q => {
    const entries = attempts.filter(r => r.question_id === q.question_id);
    const final = entries.find(r => r.outcome === "saved") || entries.findLast(r => r.outcome === "failed");
    return final ? [final] : [];
  });
  return {
    schema_version: 1, format: "hovie_evaluation_recorder", condition: CONDITION,
    recorder_version: recorderVersion, dataset_version: session.dataset.version,
    lecture_id: session.dataset.lecture_id, lecture_title: session.dataset.title, video_id: session.video_id,
    session_id: session.session_id, started_at: session.started_at, ended_at: session.ended_at,
    settings: session.settings, expected_questions: session.dataset.questions.length,
    results, attempts,
  };
}

export function csvFor(report) {
  const keys = ["lecture_id", "dataset_version", "session_id", "question_id", "question_type", "is_followup",
    "question", "submitted_question", "answer", "answer_markdown", "lecture_time_sec", "note_refresh_required",
    "outcome", "measurement_method", "generation_failure", ...Object.keys(METRIC_LABELS), "notes", "warnings"];
  const cell = value => {
    const str = value == null ? "" : String(value);
    const safe = typeof value === "string" && /^[\s\uFEFF]*[=+\-@\t\r\n]/.test(str) ? "'" + str : str;
    return '"' + safe.replaceAll('"', '""') + '"';
  };
  return "\uFEFF" + [keys.join(","), ...report.results.map(result => {
    const row = { ...report, ...result, ...result.metrics };
    return keys.map(key => cell(row[key])).join(",");
  })].join("\r\n") + "\r\n";
}
