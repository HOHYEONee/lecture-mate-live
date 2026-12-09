const isText = value => typeof value === "string" && Boolean(value.trim());
const versionPattern = /^[a-f0-9]{64}$/;

export function videoId(value) {
  try {
    const url = new URL(value);
    if (url.protocol !== "https:") return null;
    const id = url.hostname === "youtu.be" ? url.pathname.slice(1)
      : ["youtube.com", "www.youtube.com", "m.youtube.com"].includes(url.hostname) && url.pathname === "/watch"
        ? url.searchParams.get("v") : null;
    return /^[\w-]{11}$/.test(id || "") ? id : null;
  } catch {
    return null;
  }
}

function canonical(value) {
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  if (value && typeof value === "object") {
    return "{" + Object.keys(value).sort().map(key => JSON.stringify(key) + ":" + canonical(value[key])).join(",") + "}";
  }
  return JSON.stringify(value);
}

export async function readDataset(raw) {
  if (raw?.schema_version !== 1 || !versionPattern.test(raw.version || "")
      || !isText(raw.lecture_id) || !isText(raw.title) || typeof raw.source !== "string"
      || !Array.isArray(raw.questions) || raw.questions.length !== 15) {
    throw new Error("CLUE에서 확정한 Q01~Q15 데이터셋 JSON을 선택하세요.");
  }
  const questions = raw.questions.map((q, i) => {
    if (!q || q.question_id !== "Q" + String(i + 1).padStart(2, "0")
        || ![q.question_type, q.reference_time, q.trigger_condition, q.question].every(isText)
        || typeof q.follow_up !== "boolean" || (i === 0 && q.follow_up)) {
      throw new Error("문항 정보 또는 연속 질문 지정을 확인하세요.");
    }
    const { question_id, question_type, reference_time, trigger_condition, question, follow_up } = q;
    return { question_id, question_type, reference_time, trigger_condition, question, follow_up };
  });
  const { version, draft_id: _draft, ...payload } = raw;
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(canonical(payload)));
  const actual = Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, "0")).join("");
  if (actual !== version) throw new Error("데이터셋 해시가 다릅니다. CLUE에서 확정본을 다시 내보내세요.");
  return { lecture_id: raw.lecture_id, title: raw.title, version, video_id: videoId(raw.source), questions };
}
