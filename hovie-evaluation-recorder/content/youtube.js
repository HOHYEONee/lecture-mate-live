(() => {
  const { clock, emit } = globalThis.hovieRecorderEvents;
  let active;
  let videoId;
  let previous;
  let dirty = true;
  let sequence = 0;
  let seeking = false;
  let lastSample = -Infinity;
  const videos = new Map();
  const mediaEvents = ["play", "pause", "seeking", "seeked", "ratechange", "ended", "loadedmetadata"];

  function currentId() {
    const value = location.pathname === "/watch" && new URLSearchParams(location.search).get("v");
    return /^[\w-]{11}$/.test(value || "") ? value : null;
  }

  function data(video = active) {
    return {
      video_id: videoId, player_id: videos.get(video)?.id ?? null,
      lecture_time_sec: Number.isFinite(video?.currentTime) ? video.currentTime : null,
      paused: video?.paused ?? null, playback_rate: video?.playbackRate ?? null,
      seeking: video?.seeking ?? null, ad: Boolean(video?.closest(".ad-showing")),
      hovie_present: Boolean(document.querySelector('iframe[src^="https://hovernotes.io/extension/new"]')),
    };
  }

  function area(video) {
    if (!video.isConnected || !video.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) return 0;
    const rect = video.getBoundingClientRect();
    return Math.max(0, Math.min(innerWidth, rect.right) - Math.max(0, rect.left))
      * Math.max(0, Math.min(innerHeight, rect.bottom) - Math.max(0, rect.top));
  }

  function choose(at) {
    const ranked = [...videos].map(([video, state]) => {
      const size = area(video);
      const recently = stamp => at - stamp < 2200;
      const score = Math.log2(Math.max(size, 1)) * 3
        + (video.paused ? 0 : 35) + (recently(state.played) ? 25 : 0)
        + (recently(state.moved) ? 18 : 0) + (recently(state.interacted) ? 30 : 0)
        + (video === active ? 6 : 0);
      return { video, size, score };
    }).filter(row => row.size > 64)
      .sort((a, b) => b.score - a.score);
    return ranked[0]?.video ?? null;
  }

  function update(at, event = null) {
    const selected = choose(at);
    if (selected !== active) {
      active = selected;
      previous = data();
      seeking = previous.seeking === true;
      emit("active_video_changed", previous, at);
      if (event?.target === active && event.type === "play") emit("lecture_play", previous, at);
      return;
    }
    if (!active) return;
    const state = data();
    if (state.ad || previous.ad) {
      if (state.ad !== previous.ad) emit("player_state", state, at);
      previous = state;
      return;
    }
    if (state.seeking && !seeking) emit("lecture_seek_start", state, at);
    if (!state.seeking && (seeking || event?.type === "seeked" && event.target === active)) {
      emit("lecture_seek", state, at);
    }
    seeking = state.seeking;
    if (state.paused !== previous.paused) emit(state.paused ? "lecture_pause" : "lecture_play", state, at);
    if (state.playback_rate !== previous.playback_rate) emit("lecture_rate", state, at);
    if (state.hovie_present !== previous.hovie_present) emit("player_state", state, at);
    previous = state;
    if (at - lastSample >= 1500 && !state.paused) {
      lastSample = at;
      emit("player_sample", state, at);
    }
  }

  function tick(event = null) {
    const at = clock();
    const id = currentId();
    if (id !== videoId) {
      videoId = id;
      active = null;
      previous = null;
      dirty = true;
      emit("lecture_source", data(null), at);
    }
    if (!videoId) return;
    if (dirty) {
      dirty = false;
      const current = new Set(document.querySelectorAll("video"));
      for (const video of videos.keys()) if (!current.has(video)) videos.delete(video);
      for (const video of current) {
        if (!videos.has(video)) videos.set(video, {
          id: "video-" + ++sequence, time: video.currentTime, moved: -Infinity,
          played: -Infinity, interacted: -Infinity,
        });
      }
    }
    if (event?.target instanceof HTMLVideoElement && !videos.has(event.target)) return;
    if (event?.type === "play") videos.get(event.target).played = at;
    for (const [video, state] of videos) {
      if (!video.paused && !video.seeking && Math.abs(video.currentTime - state.time) >= 0.025) state.moved = at;
      state.time = video.currentTime;
    }
    update(at, event);
  }

  for (const type of mediaEvents) document.addEventListener(type, event => {
    if (event.target instanceof HTMLVideoElement) tick(event);
  }, true);
  document.addEventListener("pointerdown", event => {
    const target = event.target instanceof Element && event.target;
    if (!target) return;
    const player = target.closest("#movie_player");
    const direct = target.closest("video");
    const video = direct || (player && [...videos.keys()].find(entry => player.contains(entry) && area(entry) > 64));
    if (videos.has(video)) videos.get(video).interacted = clock();
  }, true);
  new MutationObserver(records => {
    dirty ||= records.some(record => [...record.addedNodes, ...record.removedNodes].some(
      n => n instanceof Element && (n.matches("video") || n.querySelector("video")),
    ));
  }).observe(document.documentElement, { childList: true, subtree: true });
  document.addEventListener("yt-navigate-finish", () => tick());
  chrome.runtime.onMessage.addListener(message => {
    if (message?.command === "resample") {
      tick();
      emit("player_state", data());
    }
  });
  tick();
  setInterval(() => tick(), 100);
})();
