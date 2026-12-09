(() => {
  if (window === window.top || location.pathname !== "/extension/new") return;
  const { clock, emit } = globalThis.hovieRecorderEvents;
  const { hasAnswer, extract } = globalThis.hovieAnswer;
  const launcherSelector = 'button[aria-label="Ask Hovie about your open note or video"]';
  const listSelector = ".overflow-y-auto.space-y-3";
  const userSelector = "div.bg-primary > p.whitespace-pre-wrap";
  const noteSelector = '.transcription-block[data-lexical-decorator="true"] .ai-notes-shimmer-label-neutral';
  const sendSelector = 'form button[type="submit"][aria-label="보내기"], form button[type="submit"][aria-label="Send"]';
  const stopSelector = 'form button[aria-label="중지"], form button[aria-label="Stop"], form button[aria-label="Stop generating"]';
  const addedSelector = 'button[title="노트 끝에 추가"], button[title="Add to end of note"]';
  const visible = el => Boolean(el?.getClientRects().length) && el.checkVisibility({ checkVisibilityCSS: true });
  const clean = text => text.replace(/\r\n?/g, "\n").trim();

  let dialog;
  let list;
  let chatState;
  let knownChatState;
  let noteState;
  let lastCountdown;
  let cycle;
  let pendingAction;
  let turn;
  let chatObserver;
  let noteObserver;
  let editor;
  let recording;

  function setRecording(sessionId) {
    if (sessionId === recording) return;
    recording = sessionId;
    pendingAction = null;
    turn = null;
  }

  function takeIntent(mode, form) {
    if (!recording || !form || form.closest('[role="dialog"]') !== dialog) return;
    const box = form.querySelector("textarea");
    const value = clean(box?.value || "");
    if (!value || !form.querySelector('button[type="submit"]:not([disabled])') || !list) return;
    const at = clock();
    if (pendingAction?.value === value && at - pendingAction.at < 400) return;
    pendingAction = { value, at, mode, previousCount: list.querySelectorAll(userSelector).length };
  }

  function sampleChat() {
    if (!recording || !dialog || !list || !pendingAction && !turn) return;
    const questions = Array.from(list.querySelectorAll(userSelector)).filter(visible);
    const latest = questions.at(-1);
    const text = latest && clean(latest.innerText);
    const action = pendingAction;
    const renderedCount = questions.length;
    if (action && renderedCount > action.previousCount && text === action.value) {
      const at = clock();
      turn = { id: crypto.randomUUID(), text, position: renderedCount, generating: false, first: false, done: false };
      pendingAction = null;
      emit("question_submit_action", { turn_id: turn.id, mode: action.mode }, action.at);
      emit("question_submit", { turn_id: turn.id, submitted_question: latest.innerText }, at);
    }
    if (!turn || turn.done || renderedCount !== turn.position || text !== turn.text) return;
    const userRow = latest.closest(".flex.justify-end");
    const answerRow = userRow?.nextElementSibling;
    const stop = dialog.querySelector(stopSelector);
    const thinking = answerRow && Array.from(answerRow.querySelectorAll("span,div")).some(
      el => el.childElementCount === 0 && visible(el) && /^(생각 중|Thinking)[.…]*$/i.test(el.textContent.trim()),
    );
    const busy = visible(stop) || thinking || Boolean(answerRow?.querySelector('[aria-busy="true"]'));
    if (busy && !turn.generating) {
      turn.generating = true;
      emit("answer_thinking", { turn_id: turn.id });
    }
    if (busy) turn.suspended = false;
    const alert = Array.from(answerRow?.querySelectorAll('[role="alert"]') || []).find(visible);
    if (alert && /^(네트워크 오류|응답 생성 실패|오류가 발생했습니다|network error|failed to generate)(?:[.!…]|$)/i.test(alert.textContent.trim())) {
      turn.done = true;
      emit("generation_failure", { turn_id: turn.id, reason: "hovie_error" });
      return;
    }
    const bodies = Array.from(answerRow?.querySelectorAll(".hovie-markdown") || []).filter(visible);
    const answered = hasAnswer(bodies);
    const actions = visible(answerRow?.querySelector('button[aria-label="Copy answer"]'))
      && visible(answerRow?.querySelector(addedSelector)) && visible(dialog.querySelector(sendSelector));
    if (answered && !turn.first) {
      turn.first = true;
      // A first observation of an already finished answer provides no first-display time.
      if (!actions || busy) emit("first_answer", { turn_id: turn.id });
    }
    if (answered && actions && !busy) {
      turn.done = true;
      emit(turn.suspended ? "answer_completion_unobserved" : "answer_complete",
        { turn_id: turn.id, ...extract(bodies) });
    }
  }

  function sampleNotes() {
    const markers = Array.from(editor?.querySelectorAll(noteSelector) || []).filter(visible);
    const visibleEditor = visible(editor) && !dialog && !editor.closest('[aria-hidden="true"]');
    const watches = markers.filter(el => /^(HoverNotes가 비디오를 보고 있습니다|HoverNotes is watching (?:the|this) video)$/i
      .test(el.textContent.trim()));
    const writing = markers.filter(el => /^(노트를 작성하고 있습니다|(?:Writing|Generating) (?:your )?notes)[.…]*$/i
      .test(el.textContent.trim()));
    const state = !visibleEditor ? (dialog ? "hidden" : "unknown")
      : writing.length ? "writing" : watches.length ? "watching" : "unknown";
    if (state === "hidden" || state === "unknown") cycle = null;
    if (state === "writing" && !cycle && noteState === "watching" && writing.length === 1) {
      cycle = { key: crypto.randomUUID(), editor, before: new Set(editor.children), inserted: false };
      emit("note_generation_start", { generation_id: cycle.key });
    }

    if (cycle && visibleEditor && editor === cycle.editor) {
      // New transcript markers and the autosave toast can appear during generation.
      cycle.inserted ||= Array.from(editor.children).some(child =>
        !cycle.before.has(child)
        && child.matches("h1,h2,h3,h4,h5,h6,p,ul,ol,blockquote,table")
        && !child.closest(".transcription-block") && Boolean(child.textContent.trim()),
      );
      if (state === "watching" && cycle.inserted) {
        emit("note_generation_complete", { generation_id: cycle.key, evidence: "note_blocks_inserted" });
        cycle = null;
      } else if (writing.length > 1 || (cycle.confirmBy && clock() >= cycle.confirmBy)) {
        emit("note_generation_unknown", { reason: "no_unambiguous_note_insertion" });
        cycle = null;
      } else if (state === "watching" && !cycle.confirmBy) {
        cycle.confirmBy = clock() + 1200;
        setTimeout(sampleNotes, 1250);
      }
    }
    const timer = watches.at(-1)?.parentElement.parentElement.querySelector("span.font-mono");
    const countdown = visibleEditor && /^\d{1,2}$/.test(timer?.textContent.trim() || "") ? Number(timer.textContent) : null;
    if (noteState !== state || lastCountdown !== countdown) {
      noteState = state;
      lastCountdown = countdown;
      emit("note_state", { state, countdown });
    }
  }

  function refresh(force = false) {
    const next = Array.from(document.querySelectorAll('[role="dialog"]')).find(
      el => visible(el) && el.querySelector("h2")?.textContent.trim() === "Hovie",
    ) || null;
    const nextList = next?.querySelector(listSelector);
    if (next !== dialog || nextList !== list) {
      if (dialog && !next && turn && !turn.done) turn.suspended = true;
      dialog = next;
      list = nextList;
      pendingAction = null;
      chatObserver?.disconnect();
      if (dialog) {
        chatObserver = new MutationObserver(sampleChat);
        chatObserver.observe(dialog, {
          childList: true, subtree: true, characterData: true, attributes: true,
          attributeFilter: ["class", "aria-label", "aria-busy", "hidden", "disabled"],
        });
      }
    }
    const current = dialog ? "open" : visible(document.querySelector(launcherSelector)) ? "closed" : "unknown";
    if (current !== chatState) {
      if (current === "open" && knownChatState === "closed") emit("chat_open");
      if (current === "closed" && knownChatState === "open") emit("chat_close");
      if (current !== "unknown") knownChatState = current;
      chatState = current;
      emit("chat_state", { state: current });
    } else if (force) emit("chat_state", { state: current });
    const nextEditor = document.querySelector('main#your-scrollable-element-id [contenteditable="true"][data-lexical-editor="true"]');
    if (nextEditor !== editor) {
      noteObserver?.disconnect();
      editor = nextEditor;
      cycle = null;
      if (editor) {
        noteObserver = new MutationObserver(sampleNotes);
        noteObserver.observe(editor, {
          childList: true, subtree: true, characterData: true, attributes: true,
          attributeFilter: ["class", "hidden"],
        });
      }
    }
    if (force) noteState = undefined;
    sampleNotes();
    sampleChat();
  }

  document.addEventListener("click", event => {
    if (!event.isTrusted || !(event.target instanceof Element)) return;
    if (turn && !turn.done && dialog?.contains(event.target) && event.target.closest(stopSelector)) {
      turn.done = true;
      emit("generation_failure", { turn_id: turn.id, reason: "stopped_in_hovie" });
      return;
    }
    takeIntent("click", event.target.closest('button[type="submit"]')?.form);
  }, true);
  document.addEventListener("keydown", event => {
    if (!event.isTrusted || event.key !== "Enter" || event.isComposing || event.keyCode === 229 || event.shiftKey
        || !(event.target instanceof HTMLTextAreaElement)) return;
    takeIntent("enter", event.target.form);
  }, true);
  document.addEventListener("submit", event => {
    if (event.isTrusted) takeIntent("submit", event.target);
  }, true);
  new MutationObserver(records => {
    if (records.some(row => !dialog?.contains(row.target) && !editor?.contains(row.target)
        || row.type === "childList" && (row.target === dialog || row.target === editor))) refresh();
  }).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-state", "hidden"] });
  chrome.runtime.onMessage.addListener(message => {
    if (message?.command === "resample") {
      if ("recording" in message) setRecording(message.recording);
      refresh(true);
    }
  });
  chrome.runtime.sendMessage({ command: "capture_status" }).then(reply => {
    if (reply?.ok && recording === undefined) setRecording(reply.value || null);
  }).catch(() => {});
  emit("iframe_reconnected");
  refresh();
})();
