import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { readDataset, videoId } from "../lib/dataset.mjs";
import { activeAttempt, arm, createSession, csvFor, deadlineFor, readiness, recordEvent, resultFor, serialize }
  from "../lib/session.mjs";

const clockId = "browser";
const testDataset = {
  lecture_id: "trial", title: "테스트", version: "e".repeat(64), video_id: "HnvitMTkXro",
  questions: [
    { question_id: "Q01", question_type: "최신 맥락 및 참조 대상 이해", question: "표를 설명하세요.", follow_up: false },
    { question_id: "Q02", question_type: "과거 맥락 및 연속 대화", question: "이어서 설명하세요.", follow_up: true },
  ],
};
const epoch = 1796770000000;
let sequence = 0;
const event = (type, seconds, data = {}, method = "dom", clock = clockId) => ({
  id: "id-" + ++sequence, type, at_ms: epoch + seconds * 1000, clock_id: clock, data, method,
});
const session = () => {
  const row = createSession(testDataset, testDataset.video_id, { note_max_wait_sec: 120, answer_max_wait_sec: 180 }, epoch);
  arm(row, epoch, clockId);
  return row;
};
const add = (row, ...events) => events.forEach(observation => assert.equal(recordEvent(row, observation), true));
const answer = { answer: "맥락이 부족합니다.", turn_id: "turn" };
const question = { submitted_question: testDataset.questions[0].question, turn_id: "turn" };

test("CLUE 데이터셋 해시를 확인하고 관리용 필드를 버린다", async () => {
  const q = {
    expected_answer: "비공개 답", follow_up: false, question: "질문", question_id: "Q00",
    question_type: "예시 등장 이유 설명", reference_time: "01:02.003", scoring_criteria: [["0", "1", "2"]],
    trigger_condition: "실행 조건",
  };
  const payload = {
    lecture_id: "trial", parent_version: null,
    questions: Array.from({ length: 15 }, (_, i) => ({ ...q, question_id: "Q" + String(i + 1).padStart(2, "0") })),
    schema_version: 1, source: "https://youtu.be/HnvitMTkXro?token=secret", title: "시험",
  };
  const version = createHash("sha256").update(JSON.stringify(payload)).digest("hex");
  const result = await readDataset({ ...payload, version, draft_id: "f".repeat(32) });
  assert.equal(result.video_id, "HnvitMTkXro");
  assert.equal(result.version, version);
  assert.equal(result.questions[0].expected_answer, undefined);
  assert.equal(result.source, undefined);
  assert.equal(videoId("https://www.youtube.com.evil.test/watch?v=HnvitMTkXro"), null);
  await assert.rejects(readDataset({ ...payload, title: "수정됨", version }), /해시/);
});

test("정지 전 시작한 작성 주기를 제외하고 시간 항목을 개별 계산한다", () => {
  const row = session();
  add(row,
    event("note_generation_start", 5, { generation_id: "a" }),
    event("note_generation_complete", 11, { generation_id: "a" }),
    event("lecture_pause", 9, { lecture_time_sec: 50.2, playback_rate: 1 }),
    event("note_generation_start", 20, { generation_id: "b" }),
    event("note_generation_complete", 32, { generation_id: "b" }),
    event("chat_open", 34),
    event("question_submit_action", 35.5, { turn_id: "turn" }),
    event("question_submit", 36, question),
    event("answer_thinking", 36.2, { turn_id: "turn" }),
    event("first_answer", 39, { turn_id: "turn" }),
    event("answer_complete", 43, answer),
    event("chat_close", 45),
  );
  const result = resultFor(row, 0, activeAttempt(row));
  assert.equal(result.outcome, "saved");
  assert.equal(result.lecture_time_sec, 50.2);
  assert.equal(result.answer, answer.answer);
  assert.equal(result.events.note_generation_start.data.generation_id, "b");
  assert.equal(result.events.chat_close.at_ms, epoch + 45000);
  assert.deepEqual(Object.values(result.metrics), [11, 12, 23, 2, 2, 4, 27, 3, 7, 4, 30, 34, 26, 30]);
});

test("연속 질문은 이전 강의 정지·노트를 재사용하지 않는다", () => {
  const row = session();
  row.index = 1;
  arm(row, epoch + 1000, clockId);
  add(row,
    event("chat_close", 3),
    event("question_submit", 4, { ...question, submitted_question: testDataset.questions[1].question }),
    event("first_answer", 5, { turn_id: "turn" }),
    event("answer_complete", 6, answer),
  );
  const result = resultFor(row, 1, activeAttempt(row));
  assert.equal(result.note_refresh_required, false);
  assert.equal(result.metrics.note_wait_sec, null);
  assert.equal(result.events.chat_close, null);
  assert.equal(result.metrics.end_to_end_complete_sec, null);
  assert.equal(result.metrics.system_first_response_sec, 1);
  assert.equal(result.metrics.complete_response_sec, 2);
});

test("시계가 바뀌거나 seek 후 정지 근거가 없으면 지표는 미확인이다", () => {
  const row = session();
  add(row, event("lecture_pause", 5), event("lecture_seek", 8), event("question_submit", 13, question),
    event("first_answer", 15, { turn_id: "turn" }, "dom", "restarted"),
    event("answer_complete", 21, answer, "manual", "restarted"));
  const result = resultFor(row, 0, activeAttempt(row));
  assert.equal(result.events.lecture_pause, null);
  assert.equal(result.metrics.first_response_sec, null);
  assert.equal(result.metrics.complete_response_sec, null);
  assert.equal(result.metrics.answer_stream_sec, 6);
  assert.deepEqual(result.warnings, ["note_ready_unconfirmed", "unusable_event_order_or_clock"]);
  assert.equal(result.measurement_method, "mixed");
});

test("다른 채팅 답변, 중복 메시지, 실패 시도를 구분한다", () => {
  const row = session();
  const submit = event("question_submit", 15, { ...question, submitted_question: "다른 질문" });
  add(row, submit);
  assert.equal(recordEvent(row, submit), false);
  assert.equal(recordEvent(row, event("answer_complete", 19, { ...answer, turn_id: "wrong" })), false);
  add(row, event("answer_complete", 20, answer));
  assert.equal(activeAttempt(row).outcome, "mismatch");
  assert.equal(serialize(row, "0.1.0").results.length, 0);
  arm(row, epoch + 21000, clockId);
  add(row, event("question_submit", 22, question), event("generation_failure", 24, { turn_id: "turn" }));
  arm(row, epoch + 25000, clockId);
  add(row, event("question_submit", 26, question), event("answer_complete", 30, { ...answer, answer: "=2+2" }));
  const report = serialize(row, "0.1.0");
  assert.deepEqual(report.attempts.map(attempt => attempt.outcome), ["mismatch", "failed", "saved"]);
  assert.equal(report.results[0].answer, "=2+2");
  assert.match(csvFor(report), /"'=2\+2"/);
});

test("가려진 노트나 완성 답변 재렌더링으로 종료 시각을 산출하지 않는다", () => {
  const row = session();
  add(row, event("lecture_pause", 5), event("note_generation_start", 8, { generation_id: "a" }),
    event("note_state", 9, { state: "hidden" }));
  const live = { player: { video_id: row.video_id, paused: true, playback_rate: 1 }, hovie: true,
    chat: "open", note: { state: "hidden" } };
  assert.equal(readiness(row, live), "unknown");
  assert.deepEqual(deadlineFor(row).at, epoch + 125000);
  add(row, event("question_submit", 15, question), event("answer_completion_unobserved", 20, answer));
  const result = resultFor(row, 0, activeAttempt(row));
  assert.equal(result.answer, null);
  assert.equal(result.answer_candidate, answer.answer);
  assert.equal(result.metrics.note_start_wait_sec, 3);
  assert.equal(result.metrics.note_wait_sec, null);
  assert.equal(result.metrics.complete_response_sec, null);
  assert.ok(result.warnings.includes("answer_completion_unobserved"));
});

test("이미 반영된 맥락을 확인해도 관측하지 않은 노트 완료 시간은 채우지 않는다", () => {
  const row = session();
  add(row, event("lecture_pause", 5),
    event("note_ready_confirmed", 6, { reason: "정지 화면의 근거가 노트에 있음" }, "manual"),
    event("question_submit", 8, question), event("first_answer", 9, { turn_id: "turn" }),
    event("answer_complete", 11, answer));
  const result = resultFor(row, 0, activeAttempt(row));
  assert.equal(result.metrics.note_wait_sec, null);
  assert.equal(result.metrics.pre_question_wait_sec, 3);
  assert.equal(result.measurement_sources.note_ready_confirmed, "manual");
  assert.ok(!result.warnings.includes("note_ready_unconfirmed"));
});
