(() => {
  const clock = () => performance.timeOrigin + performance.now();
  const instance = crypto.randomUUID();
  let sequence = 0;
  let pending = Promise.resolve();
  function emit(type, data = {}, at = clock()) {
    const event = { id: instance + ":" + ++sequence, type, at_ms: at, timestamp: new Date(at).toISOString(), data };
    pending = pending.then(async () => {
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          const result = await chrome.runtime.sendMessage({ command: "observe", event });
          if (result?.ok) return;
        } catch {
          // The service worker can restart while a content script is still active.
        }
        if (attempt < 2) await new Promise(resolve => setTimeout(resolve, 250 * (attempt + 1)));
      }
      console.warn("Hovie Evaluation Recorder: 이벤트를 전달하지 못했습니다.", type);
    });
  }
  globalThis.hovieRecorderEvents = { clock, emit };
})();
