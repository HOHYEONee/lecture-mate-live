import { readDataset, videoId } from "./lib/dataset.mjs";
import {
  activeAttempt, arm, attemptsFor, createSession, currentQuestion, deadlineFor, localEvent, readiness, recordEvent,
  resultFor, serialize,
} from "./lib/session.mjs";

const LOCAL = "hovieRecorderSessions";
const LIVE = "hovieRecorderLive";
const ALARM = "hovieRecorderDeadline";
const version = chrome.runtime.getManifest().version;
const clock = () => performance.timeOrigin + performance.now();
const youtubeTypes = new Set(["player_state", "player_sample", "lecture_source", "active_video_changed",
  "lecture_play", "lecture_pause", "lecture_seek_start", "lecture_seek", "lecture_rate"]);
const hovieTypes = new Set(["iframe_reconnected", "chat_state", "chat_open", "chat_close", "note_state",
  "note_generation_start", "note_generation_complete", "note_generation_unknown", "question_submit_action",
  "question_submit", "answer_thinking", "first_answer", "answer_complete", "answer_completion_unobserved", "generation_failure"]);
const auxiliary = new Set(["player_sample", "player_state", "chat_state"]);
let queue = Promise.resolve();

function serial(operation) {
  const task = queue.then(operation);
  queue = task.catch(() => {});
  return task;
}

async function load() {
  const [stored, temporary] = await Promise.all([chrome.storage.local.get(LOCAL), chrome.storage.session.get(LIVE)]);
  return {
    local: stored[LOCAL] || { sessions: {}, latest: null },
    live: temporary[LIVE] || { clockId: crypto.randomUUID(), binding: null, tabs: {} },
  };
}
const persist = local => chrome.storage.local.set({ [LOCAL]: local });
const persistLive = live => chrome.storage.session.set({ [LIVE]: live });
const extensionPage = sender => sender.url === chrome.runtime.getURL("dashboard/index.html")
  || sender.url?.startsWith(chrome.runtime.getURL("dashboard/index.html") + "?");

function typeFromSender(sender, event) {
  if (sender.id !== chrome.runtime.id || !sender.tab?.id || !sender.documentId
      || !event || typeof event.id !== "string" || !Number.isFinite(event.at_ms)
      || event.at_ms < 0 || event.at_ms > 8.64e15 || !event.data || typeof event.data !== "object") return null;
  if (sender.frameId === 0 && sender.origin === "https://www.youtube.com" && youtubeTypes.has(event.type)) return "player";
  if (sender.frameId > 0 && sender.origin === "https://hovernotes.io" && hovieTypes.has(event.type)
      && new URL(sender.url).pathname === "/extension/new") return "hovie";
  return null;
}

function resample(tabId, recording = undefined) {
  if (!Number.isInteger(tabId) || tabId <= 0) return;
  const message = recording === undefined ? { command: "resample" } : { command: "resample", recording };
  chrome.tabs.sendMessage(tabId, message).catch(() => {});
}

function syncAlarm(session) {
  const deadline = session && deadlineFor(session);
  return deadline ? chrome.alarms.get(ALARM).then(alarm => {
    if (alarm?.scheduledTime !== deadline.at) return chrome.alarms.create(ALARM, { when: deadline.at });
  }) : chrome.alarms.clear(ALARM);
}

async function storeRecord(local, session, event) {
  if (!recordEvent(session, event)) return;
  await persist(local);
  if (activeAttempt(session).outcome === "saved" && event.type === "answer_complete") {
    recordEvent(session, localEvent("answer_saved", clock(), event.clock_id));
    await persist(local);
  }
}

async function applyTimeout(local, session, runtimeClock, asOf) {
  const deadline = session && deadlineFor(session);
  if (!deadline || asOf < deadline.at) return;
  const answer = deadline.type === "answer";
  const anchor = answer ? activeAttempt(session).events.find(e => e.type === "question_submit")
    : activeAttempt(session).events.find(e => e.id === deadline.pauseId);
  if (anchor.clock_id !== runtimeClock) return;
  const type = answer ? "generation_failure" : "evaluation_warning";
  await storeRecord(local, session, localEvent(type, clock(), runtimeClock, {
    reason: answer ? "answer_timeout" : "note_timeout", pause_id: deadline.pauseId ?? null, deadline_ms: deadline.at,
  }));
}

async function receive(event, sender) {
  const role = typeFromSender(sender, event);
  if (!role) return;
  const { local, live } = await load();
  const tabId = sender.tab.id;
  const tab = live.tabs[tabId] ||= {};
  const previousDoc = tab[role + "Doc"];
  const canReconnect = role === "player" ? ["lecture_source", "player_state"].includes(event.type)
    : ["iframe_reconnected", "chat_state"].includes(event.type);
  if (previousDoc !== sender.documentId && (!canReconnect || event.at_ms < (tab[role + "At"] || 0))) return;
  tab[role + "Doc"] = sender.documentId;
  tab[role + "At"] = Math.max(event.at_ms, tab[role + "At"] || 0);
  if (role === "player") tab.player = event.data;
  else {
    if (previousDoc !== sender.documentId) {
      tab.chat = "unknown";
      tab.note = { state: "unknown", countdown: null };
    }
    tab.hovie = true;
    if (event.type === "note_state") tab.note = event.data;
    if (event.type === "chat_state") tab.chat = event.data.state;
  }
  if (role === "player" && event.data.hovie_present === false) {
    tab.hovie = false;
    tab.chat = "unknown";
    tab.note = { state: "unknown", countdown: null };
  }
  await persistLive(live);
  if (live.binding?.tabId !== tabId) return;
  const session = local.sessions[live.binding.sessionId];
  if (!session || session.ended_at) return;
  if (tab.player?.video_id !== session.video_id || tab.player?.ad || (role === "hovie" && !tab.player?.hovie_present)) {
    if (role === "player" && ["lecture_source", "active_video_changed", "player_state"].includes(event.type)) {
      await storeRecord(local, session, localEvent("recorder_rebound", event.at_ms, live.clockId, { reason: "video_unavailable" }));
    }
    return;
  }
  if (event.type === "question_submit") {
    event.data.lecture_time_sec = tab.player.lecture_time_sec ?? null;
    if (tab.player.paused !== true || tab.player.seeking || tab.player.playback_rate !== 1) {
      event.data.invalid_player_state = true;
    }
  }
  await applyTimeout(local, session, live.clockId, event.at_ms);
  if (!auxiliary.has(event.type) && (event.type !== "note_state" || !activeAttempt(session).events.some(
    e => e.type === "note_state" && e.data.state === event.data.state && e.data.countdown === event.data.countdown,
  ))) {
    await storeRecord(local, session, {
      ...event, timestamp: new Date(event.at_ms).toISOString(), clock_id: live.clockId, method: "dom",
      frame_id: sender.frameId, document_id: sender.documentId,
    });
  }
  await syncAlarm(session);
}

function settingsOf(message) {
  const note = Number(message.noteWait);
  const answer = Number(message.answerWait);
  if (![note, answer].every(v => Number.isInteger(v) && v >= 15 && v <= 3600)) {
    throw new Error("최대 대기시간은 15~3600초 범위의 정수로 입력하세요.");
  }
  return { note_max_wait_sec: note, answer_max_wait_sec: answer };
}

async function bind(local, live, session, tabId) {
  const tab = live.tabs[tabId];
  if (!tab?.player?.video_id || tab.player.video_id !== session.video_id) {
    resample(tabId);
    throw new Error("해당 강의의 YouTube 탭에서 확장 아이콘을 눌러 Recorder를 열어 주세요.");
  }
  const old = live.binding;
  const bound = old?.sessionId === session.session_id && old.tabId === tabId;
  session.ended_at = null;
  if (!bound) {
    recordEvent(session, localEvent("recorder_rebound", clock(), live.clockId, { reason: "bound_to_tab" }));
  }
  local.latest = session.session_id;
  live.binding = { sessionId: session.session_id, tabId };
  await persist(local);
  await persistLive(live);
  if (old?.tabId != null && old.tabId !== tabId) resample(old.tabId, null);
  resample(tabId, session.session_id);
}

async function command(message) {
  const { local, live } = await load();
  const hint = Number.isInteger(message.tabId) ? message.tabId : null;
  let session = local.sessions[message.sessionId || local.latest];
  const active = local.sessions[live.binding?.sessionId];
  const tab = live.binding && live.binding.sessionId === session?.session_id ? live.tabs[live.binding.tabId] || {} : {};
  if (message.command === "view") {
    await applyTimeout(local, active, live.clockId, clock());
    const sessions = Object.values(local.sessions).map(row =>
      ({ id: row.session_id, title: row.dataset.title, ended_at: row.ended_at }));
    const linked = live.binding?.sessionId === session?.session_id && live.binding != null;
    return {
      sessions, session: session || null, live: linked ? tab : {}, linked,
      readiness: session && linked ? readiness(session, tab) : "player",
      candidate: live.tabs[hint]?.player?.video_id || null,
    };
  }
  if (message.command === "start") {
    const dataset = await readDataset(message.dataset);
    const boundVideo = live.tabs[hint]?.player?.video_id;
    if (!boundVideo || dataset.video_id && dataset.video_id !== boundVideo) {
      resample(hint);
      throw new Error("평가 강의 탭에서 Recorder를 여세요. 데이터셋의 YouTube 영상과 일치해야 합니다.");
    }
    const old = Object.values(local.sessions).find(row => row.dataset.version === dataset.version && row.video_id === boundVideo);
    if (old) throw new Error("이 강의의 평가 세션이 있습니다. 목록에서 선택해 이어가세요.");
    session = createSession(dataset, boundVideo, settingsOf(message), clock());
    arm(session, clock(), live.clockId);
    local.sessions[session.session_id] = session;
    await bind(local, live, session, hint);
    return { id: session.session_id };
  }
  if (!session) throw new Error("평가 세션을 선택하세요.");
  if (message.command === "resume") {
    await bind(local, live, session, hint);
    await syncAlarm(session);
    return {};
  }
  if (message.command === "export") return serialize(session, version);
  if (message.command === "end") {
    session.ended_at = new Date().toISOString();
    if (live.binding?.sessionId === session.session_id) {
      const recordedTab = live.binding.tabId;
      live.binding = null;
      await persistLive(live);
      resample(recordedTab, null);
      await syncAlarm(null);
    }
    await persist(local);
    return {};
  }
  if (session.ended_at || live.binding?.sessionId !== session.session_id) throw new Error("강의 탭에 평가를 먼저 연결하세요.");
  const attempt = activeAttempt(session);
  if (message.command === "activate") {
    const index = message.index;
    if (!Number.isInteger(index) || index < 0 || index >= session.dataset.questions.length) throw new Error("문항을 확인하세요.");
    if (attempt?.outcome === "pending" && attempt.turn_id && index !== session.index) throw new Error("현재 문항의 답변 완료 또는 기술 실패를 먼저 기록하세요.");
    const oldIndex = session.index;
    session.index = index;
    if (!activeAttempt(session)) arm(session, clock(), live.clockId);
    else if (index !== oldIndex) recordEvent(session,
      localEvent("recorder_rebound", clock(), live.clockId, { reason: "reselected_question" }));
  } else if (message.command === "retry") {
    if (!["failed", "mismatch"].includes(attempt?.outcome)) throw new Error("기술 실패 또는 질문 불일치 기록만 재시도할 수 있습니다.");
    arm(session, clock(), live.clockId);
  } else if (message.command === "notes") {
    if (typeof message.notes !== "string") throw new Error("특이사항을 입력하세요.");
    attempt.notes = message.notes.slice(0, 12000);
  } else if (message.command === "manual") {
    const reason = message.reason?.trim();
    if (!reason || !attempt) throw new Error("수동 기록의 근거를 입력하세요.");
    const at = message.at === null ? clock() : message.at;
    if (!Number.isFinite(at) || at <= 0 || at > clock() + 500 || at < attempt.armed_at_ms) {
      throw new Error("문항 시작 이후부터 현재까지의 관측 시각을 입력하세요.");
    }
    const type = message.type;
    const data = { reason, turn_id: attempt.turn_id ?? undefined };
    if (type === "lecture_pause") {
      data.lecture_time_sec = tab.player?.lecture_time_sec ?? null;
      data.playback_rate = tab.player?.playback_rate ?? null;
    } else if (type === "question_submit") {
      if (!message.text?.trim()) throw new Error("실제 제출한 질문 원문을 입력하세요.");
      data.turn_id ||= crypto.randomUUID();
      data.submitted_question = message.text;
      data.lecture_time_sec = tab.player?.lecture_time_sec ?? null;
    } else if (type === "answer_complete") {
      if (!message.text?.trim()) throw new Error("실제 최종 답변 원문을 붙여넣으세요.");
      data.answer = message.text;
    }
    const event = localEvent(type, at, live.clockId, data, "manual");
    if (attempt.outcome !== "pending" && ["saved", "failed"].includes(attempt.outcome)) {
      if (type === "answer_complete" && attempt.outcome !== "saved" || type === "generation_failure") {
        throw new Error("저장한 시도의 결과를 바꾸려면 재시도를 사용하세요.");
      }
      // Preserve the original DOM events and the question association when correcting a stored timestamp.
      if (type === "question_submit" && data.submitted_question.replace(/\r\n?/g, "\n").trim()
          !== currentQuestion(session).question.replace(/\r\n?/g, "\n").trim()) {
        throw new Error("저장된 결과의 질문 원문과 일치해야 합니다.");
      }
      if (!["lecture_pause", "note_generation_start", "note_generation_complete", "note_ready_confirmed",
        "question_submit", "first_answer", "answer_complete"].includes(type)) {
        throw new Error("수동 보정할 수 없는 이벤트입니다.");
      }
      attempt.events.push(event);
    } else {
      if (type === "question_submit" && attempt.turn_id) {
        if (data.submitted_question !== resultFor(session, session.index, attempt).submitted_question) {
          throw new Error("자동 수집한 질문 원문과 일치해야 합니다.");
        }
        attempt.events.push(event);
      } else if (type === "first_answer" && attempt.events.some(e => e.type === type)) {
        attempt.events.push(event);
      } else {
        const count = attempt.events.length;
        await storeRecord(local, session, event);
        if (attempt.events.length === count) throw new Error("이벤트 순서 또는 현재 문항 상태를 확인하세요.");
      }
    }
  } else {
    throw new Error("지원하지 않는 동작입니다.");
  }
  await persist(local);
  await syncAlarm(session);
  return {};
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  const observed = message?.command === "observe";
  if (message?.command === "capture_status" && sender.id === chrome.runtime.id && sender.tab?.id
      && sender.frameId > 0 && sender.origin === "https://hovernotes.io"
      && new URL(sender.url).pathname === "/extension/new") {
    serial(async () => {
      const { live } = await load();
      return live.binding?.tabId === sender.tab.id ? live.binding.sessionId : null;
    }).then(value => sendResponse({ ok: true, value }), () => sendResponse({ ok: false }));
    return true;
  }
  if (!observed && !extensionPage(sender)) return false;
  serial(async () => observed ? receive(message.event, sender) : command(message))
    .then(value => sendResponse({ ok: true, value }), error => sendResponse({ ok: false, error: error.message }));
  return true;
});

chrome.action.onClicked.addListener(tab => {
  if (tab.id) {
    resample(tab.id);
    chrome.tabs.create({ url: chrome.runtime.getURL("dashboard/index.html") + "?tab=" + tab.id }).catch(() => {});
  }
});

chrome.alarms.onAlarm.addListener(alarm => {
  if (alarm.name !== ALARM) return;
  serial(async () => {
    const { local, live } = await load();
    const session = local.sessions[live.binding?.sessionId];
    await applyTimeout(local, session, live.clockId, clock());
    const deadline = session && deadlineFor(session);
    if (deadline && deadline.at > clock()) await syncAlarm(session);
  }).catch(console.error);
});

chrome.tabs.onRemoved.addListener(tabId => {
  serial(async () => {
    const { live } = await load();
    if (!live.tabs[tabId] && live.binding?.tabId !== tabId) return;
    delete live.tabs[tabId];
    if (live.binding?.tabId === tabId) {
      live.binding = null;
      await syncAlarm(null);
    }
    await persistLive(live);
  }).catch(console.error);
});
