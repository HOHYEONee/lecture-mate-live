import { activeAttempt, attemptsFor, csvFor, METRIC_LABELS, resultFor } from "../lib/session.mjs";

const $ = id => document.getElementById(id);
const tabId = Number(new URL(location.href).searchParams.get("tab"));
const stateLabels = { pending: "기록 대기", failed: "기술 실패", saved: "답변 저장 완료", mismatch: "질문 불일치" };
const noteLabels = { watching: "영상 관측 중", writing: "노트 작성 중", hidden: "채팅창에 가려짐", unknown: "확인 불가" };
const guidance = { ready: "노트 갱신 확인 · 질문 가능", follow_up: "연속 질문 · 질문 가능",
  waiting: "일시정지 및 해당 노트 갱신을 기다리세요", unknown: "노트 상태를 확인하세요",
  player: "강의 탭 · Hovie 연결 · 일시정지 · 1.0배속을 확인하세요", inactive: "문항 상태를 확인하세요" };
const warningLabels = {
  question_mismatch: "실제 전송 질문이 데이터셋과 다릅니다.",
  note_ready_unconfirmed: "정지 시점의 노트 갱신 완료 기록이 없습니다.",
  note_timeout: "노트 최대 대기시간을 넘겼습니다.",
  nonstandard_playback_rate: "1.0배속 조건을 확인하세요.",
  invalid_player_state: "질문 전송 당시 플레이어 상태가 평가 조건과 다릅니다.",
  unusable_event_order_or_clock: "일부 시각의 순서 또는 기준이 달라 해당 지표가 비어 있습니다.",
  first_answer_unobserved: "첫 답변 표시 시각을 개별적으로 확인하지 못했습니다.",
  answer_completion_unobserved: "채팅을 다시 열었을 때 답변이 끝난 상태였습니다. 필요하면 수동으로 답변과 관측 시각을 등록하세요.",
};
let model;
let sessionId;
let index;
let attemptId;
let notesKey;
let busy = false;
let renderedRevision = 0;

function message(text) {
  $("message").textContent = text;
  $("message").hidden = !text;
}

async function send(command, fields = {}) {
  const response = await chrome.runtime.sendMessage({ command, sessionId, tabId, ...fields });
  if (!response?.ok) throw new Error(response?.error || "Recorder와 연결이 끊겼습니다. 이 탭을 새로 고치세요.");
  return response.value;
}

function options(select, entries, value) {
  const current = Array.from(select.options, entry => [entry.value, entry.textContent]);
  if (JSON.stringify(current) !== JSON.stringify(entries)) {
    select.replaceChildren(...entries.map(([id, label]) => new Option(label, id)));
  }
  select.value = value ?? "";
}

function renderRows(container, values) {
  container.replaceChildren(...values.map(([label, value]) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = label;
    const detail = document.createElement("dd");
    detail.textContent = value;
    row.append(term, detail);
    return row;
  }));
}

function seconds(value) {
  return value == null ? "—" : value.toFixed(3) + "초";
}
function videoTime(value) {
  if (!Number.isFinite(value)) return "—";
  return Math.floor(value / 60) + ":" + (value % 60).toFixed(3).padStart(6, "0");
}

function render() {
  const { session, sessions, live, linked, candidate, readiness } = model;
  sessionId ||= session?.session_id;
  options($("sessions"), sessions.length ? sessions.map(row =>
    [row.id, row.title + (row.ended_at ? " · 종료" : "")]) : [["", "저장된 세션 없음"]], sessionId);
  $("sessions").disabled = !sessions.length;
  $("connection").textContent = linked ? "이 강의의 기록을 수집하고 있습니다."
    : candidate ? "YouTube 강의 탭을 확인했습니다." : "강의의 YouTube 탭에서 Recorder 아이콘을 눌러 주세요.";
  $("start").disabled = !candidate || busy;
  $("resume").disabled = !candidate || !session || linked || busy;
  $("end").disabled = !session || Boolean(session.ended_at) || busy;
  $("evaluation").hidden = !session;
  if (!session) return;
  index ??= session.index;
  const dataset = session.dataset;
  const question = dataset.questions[index];
  const attempts = attemptsFor(session, index);
  const active = activeAttempt(session);
  const attempt = attempts.find(row => row.attempt_id === attemptId) || attempts.at(-1);
  const result = attempt ? resultFor(session, index, attempt) : null;
  const current = linked && index === session.index && attempt === active;
  const completed = dataset.questions.filter((_, i) => attemptsFor(session, i).some(row => row.outcome === "saved")).length;
  $("lecture").textContent = dataset.title + " · " + dataset.lecture_id;
  $("progress").textContent = "답변 저장 " + completed + " / " + dataset.questions.length;
  options($("questions"), dataset.questions.map((q, i) => {
    const last = attemptsFor(session, i).at(-1);
    const label = last?.outcome === "pending" && last.turn_id ? "답변 대기" : stateLabels[last?.outcome] || "미시작";
    return [String(i), q.question_id + " · " + label];
  }), String(index));
  $("meta").textContent = question.question_id + " · " + question.question_type + " · " + question.reference_time
    + (question.follow_up ? " · 연속 질문" : "");
  $("trigger").textContent = question.trigger_condition;
  $("question").textContent = question.question;
  $("previous").disabled = index === 0 || busy;
  $("next").disabled = index === dataset.questions.length - 1 || busy
    || Boolean(index === session.index && active?.turn_id && active.outcome === "pending");
  $("activate").disabled = !linked || index === session.index || busy
    || Boolean(active?.turn_id && active.outcome === "pending");
  $("readiness").textContent = linked ? guidance[readiness] : "강의 탭에 연결되지 않았습니다";
  const player = live.player;
  const note = live.note;
  renderRows($("monitor"), [
    ["플레이어", player?.paused == null ? "확인 불가" : player.paused ? "일시정지" : "재생 중"],
    ["강의 시점", videoTime(player?.lecture_time_sec)],
    ["배속", player?.playback_rate == null ? "—" : player.playback_rate.toFixed(2) + "×"],
    ["노트", (noteLabels[note?.state] || "확인 불가") + (note?.countdown != null ? " · " + note.countdown + "초" : "")],
    ["채팅창", live.chat === "open" ? "열림" : live.chat === "closed" ? "닫힘" : "확인 불가"],
    ["계측 중인 문항", dataset.questions[session.index].question_id],
  ]);
  options($("attempts"), attempts.length ? attempts.map((row, i) =>
    [row.attempt_id, String(i + 1) + "회 · " + stateLabels[row.outcome]]) : [["", "기록 없음"]], attempt?.attempt_id);
  $("attempts").disabled = attempts.length <= 1;
  $("outcome").textContent = result?.outcome === "pending" && result.submitted_question ? "답변 수신 대기"
    : stateLabels[result?.outcome] || "미시작";
  const warnings = (result?.warnings || []).map(key => warningLabels[key] || key);
  if (result?.events.generation_failure?.data.reason === "answer_timeout") warnings.push("답변 최대 대기시간을 넘겼습니다.");
  $("warnings").textContent = warnings.join(" ");
  $("warnings").hidden = !warnings.length;
  renderRows($("timings"), Object.entries(METRIC_LABELS).map(([key, label]) => [label, seconds(result?.metrics[key])]));
  $("answer").textContent = result?.answer || result?.answer_candidate || "—";
  $("annotations").hidden = !attempt;
  $("manual").hidden = !current || !attempt;
  const key = attempt?.attempt_id;
  if (key !== notesKey || document.activeElement !== $("notes") && $("notes").value === $("notes").dataset.saved) {
    $("notes").value = attempt?.notes || "";
    notesKey = key;
  }
  $("notes").dataset.saved = attempt?.notes || "";
  $("notes").readOnly = !current;
  $("save-notes").disabled = !current || busy;
  $("retry").disabled = !current || !["mismatch", "failed"].includes(attempt?.outcome) || busy;
}

async function refresh() {
  const revision = ++renderedRevision;
  try {
    const view = await send("view");
    if (revision !== renderedRevision) return;
    model = view;
    render();
  } catch (error) {
    message(error.message);
  }
}

async function perform(command, fields, success, then) {
  if (busy) return;
  busy = true;
  await refresh();
  try {
    const result = await send(command, fields);
    then?.(result);
    message(success || "");
  } catch (error) {
    message(error.message);
  } finally {
    busy = false;
    await refresh();
  }
}

function review(i) {
  index = i;
  attemptId = undefined;
  render();
}

$("start-form").addEventListener("submit", async event => {
  event.preventDefault();
  try {
    const dataset = JSON.parse(await $("dataset").files[0].text());
    await perform("start", { dataset, noteWait: $("note-wait").value, answerWait: $("answer-wait").value },
      "평가 세션을 시작했습니다.", ({ id }) => {
        sessionId = id;
        index = undefined;
        attemptId = undefined;
        $("start-form").reset();
      });
  } catch (error) {
    message("데이터셋 JSON을 읽지 못했습니다. " + error.message);
  }
});
$("sessions").addEventListener("change", () => {
  sessionId = $("sessions").value;
  index = undefined;
  attemptId = undefined;
  refresh();
});
$("resume").addEventListener("click", () => perform("resume", {}, "강의 탭에 연결했습니다."));
$("end").addEventListener("click", () => perform("end", {}, "세션을 종료했습니다. 기록을 내보내거나 다시 이어갈 수 있습니다."));
$("questions").addEventListener("change", () => review(Number($("questions").value)));
$("attempts").addEventListener("change", () => {
  attemptId = $("attempts").value;
  render();
});
$("previous").addEventListener("click", () => review(index - 1));
$("next").addEventListener("click", () => {
  const next = index + 1;
  if (index === model.session.index && model.linked) {
    perform("activate", { index: next }, "", () => {
      index = next;
      attemptId = undefined;
    });
  } else review(next);
});
$("activate").addEventListener("click", () => perform("activate", { index }, "선택한 문항에 계측을 시작했습니다."));
$("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(model.session.dataset.questions[index].question);
    message("질문을 복사했습니다.");
  } catch (error) {
    message(error.message);
  }
});
$("save-notes").addEventListener("click", () => perform("notes", { notes: $("notes").value }, "특이사항을 저장했습니다."));
$("retry").addEventListener("click", () => perform("retry", {}, "이전 시도를 보존하고 새 시도를 시작했습니다.", () => {
  attemptId = undefined;
}));
$("manual-type").addEventListener("change", () => {
  $("manual-text-label").hidden = !["question_submit", "answer_complete"].includes($("manual-type").value);
  $("manual-text").required = !$("manual-text-label").hidden;
});
$("manual-form").addEventListener("submit", event => {
  event.preventDefault();
  const time = $("manual-time").value;
  perform("manual", {
    type: $("manual-type").value, at: time ? new Date(time).getTime() : null, reason: $("manual-reason").value,
    text: $("manual-text").value,
  }, "수동 관측 및 근거를 저장했습니다.", () => {
    $("manual-form").reset();
    $("manual-type").dispatchEvent(new Event("change"));
  });
});

async function saveReport(format) {
  try {
    const report = await send("export");
    const contents = format === "json" ? JSON.stringify(report, null, 2) + "\n" : csvFor(report);
    const url = URL.createObjectURL(new Blob([contents], {
      type: format === "json" ? "application/json;charset=utf-8" : "text/csv;charset=utf-8",
    }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "hovie_" + report.lecture_id.replace(/[<>:"/\\|?*]/g, "_") + "_" + report.session_id.slice(0, 8) + "." + format;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    message(format.toUpperCase() + " 결과를 내보냈습니다.");
  } catch (error) {
    message(error.message);
  }
}
$("json").addEventListener("click", () => saveReport("json"));
$("csv").addEventListener("click", () => saveReport("csv"));
chrome.storage.onChanged.addListener(() => refresh());
setInterval(refresh, 2000);
refresh();
