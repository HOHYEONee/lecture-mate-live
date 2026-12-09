// Run in the DevTools Console context for the HoverNotes iframe.
(() => {
  if (location.origin !== "https://hovernotes.io" || location.pathname !== "/extension/new" || window === window.top) {
    throw new Error("DevTools의 실행 컨텍스트에서 HoverNotes iframe을 선택하세요.");
  }
  window.stopHovieProbe?.();
  const rows = [];
  const t0 = performance.now();
  const labels = /^(HoverNotes가 비디오를 보고 있습니다|HoverNotes is watching (?:the|this) video|노트를 작성하고 있습니다[.…]*|(?:Writing|Generating) (?:your )?notes[.…]*|저장됨|saved|생각 중[.…]*|thinking[.…]*|사고 과정|reasoning|보내기|send(?: message)?|중지|stop(?: generating)?|응답 중지|Copy answer|노트에 추가|Add to note|네트워크 오류|network error|다시 시도|retry)$/i;
  const safe = text => labels.test(text || "") ? text : null;
  const visible = e => Boolean(e?.getClientRects().length) && e.checkVisibility();
  const shape = e => {
    const nodes = [];
    for (let n = e; n && n !== document.body && nodes.length < 4; n = n.parentElement) {
      nodes.push({
        tag: n.localName,
        id: ["your-scrollable-element-id"].includes(n.id) ? n.id : null,
        classes: Array.from(n.classList).slice(0, 28),
        role: n.getAttribute("role"),
        busy: n.getAttribute("aria-busy"),
        state: n.getAttribute("data-state"),
      });
    }
    return nodes;
  };
  let previous;
  function sample() {
    const dialog = Array.from(document.querySelectorAll('[role="dialog"]')).find(
      e => visible(e) && e.querySelector("h2")?.textContent.trim() === "Hovie",
    );
    const noteControls = Array.from(document.querySelectorAll(
      ".transcription-block .ai-notes-shimmer-label-neutral,.transcription-block span.font-mono,[role=status],[role=alert],.fixed.bottom-16.right-4 span",
    )).filter(visible).flatMap(e => {
      const text = e.textContent.trim();
      const label = safe(text) || safe(e.getAttribute("aria-label")) || safe(e.getAttribute("title"));
      const number = /^\d{1,2}$/.test(text);
      return label || number ? [{ label: label || text, path: shape(e) }] : [];
    });
    const chat = dialog ? {
      controls: Array.from(dialog.querySelectorAll("button,[role=status],[role=alert]")).filter(visible).flatMap(e => {
        const label = safe(e.getAttribute("aria-label")) || safe(e.textContent.trim()) || safe(e.getAttribute("title"));
        return label || e.type === "submit" ? [{ label, type: e.type, disabled: e.disabled === true, icon: e.querySelector("svg")?.getAttribute("class"), path: shape(e) }] : [];
      }),
      latestQuestion: Boolean(dialog.querySelector("div.bg-primary > p.whitespace-pre-wrap")),
      answers: Array.from(dialog.querySelectorAll(".hovie-markdown")).filter(visible).map(e => ({
        characters: e.textContent.trim().length,
        tags: Array.from(e.children).map(n => n.localName),
        path: shape(e),
      })),
    } : null;
    const state = JSON.stringify({ noteControls, chat });
    if (state === previous) return;
    previous = state;
    if (rows.length < 750) rows.push({ ms: Math.round(performance.now() - t0), ...JSON.parse(state) });
  }
  const observer = new MutationObserver(sample);
  observer.observe(document.body, {
    childList: true, subtree: true, characterData: true,
    attributes: true, attributeFilter: ["class", "hidden", "data-state", "aria-label", "aria-busy", "disabled"],
  });
  sample();
  window.stopHovieProbe = () => {
    observer.disconnect();
    delete window.stopHovieProbe;
    return JSON.stringify(rows);
  };
  console.info("계측 시작. 종료 후 copy(stopHovieProbe())를 실행하세요.");
})();
