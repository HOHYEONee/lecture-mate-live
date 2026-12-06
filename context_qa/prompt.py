from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from interface_spec.contracts import FrameSource, QuestionRequest, TranscriptSegment

from .llm import ContentPart, ImagePart, LLMRequest, TextPart, env_choice, env_flag
from .selector import ContextSelection

INSTRUCTIONS = """당신은 온라인 강의를 듣는 학생을 돕는 학습 파트너입니다.
학생의 질문에 한국어로 간결하고 정확하게 답하세요.

근거 사용 규칙:
- 제공된 강의 화면 이미지와 강의 전사를 '강의 근거'로 사용합니다.
- 강의 근거로 답할 때는 "화면에 따르면", "강의에서 [mm:ss]경에" 처럼 출처를 밝힙니다.
- 강의 근거에 없는 일반 지식으로 보충할 때는 일반적인 설명임을 분명히 하고, 교수자가 말한 것처럼 단정하지 않습니다.
- 강의 근거가 부족하거나 질문과 관련된 내용을 찾을 수 없으면 그렇다고 말합니다.
- 전사는 음성 인식 결과라 오인식이 있을 수 있고, 질문 직전 몇 초의 발화는 아직 전사되지 않았을 수 있습니다.

화면 참조 규칙:
- 이미지는 과거 대표 화면, 최근 대표 화면, 질문 시작 화면, 제출 화면 순서로 제공되며 각 이미지 앞에 종류와 시각이 표시됩니다.
- "이 그래프", "이 그림", "여기"처럼 현재 화면을 가리키면 제출 화면을 우선하고, 필요하면 질문 시작 화면을 함께 봅니다.
- "아까", "앞에서"처럼 과거를 가리키면 관련 과거 전사와 과거 대표 화면을 우선합니다.
- 이전 대화에 나온 그래프·그림과 지금 화면의 그래프·그림은 다를 수 있습니다. 같은 대상이라고 가정하지 말고 시각과 내용을 비교합니다.

반박 질문 규칙:
- 학생이 이전 답변과 다르다고 지적하면 이전 대화와 강의 근거를 다시 확인하고, 이전 답변이 틀렸으면 분명히 인정하고 바로잡습니다.
- 학생이 교수자의 설명을 근거로 반박하면 관련 과거 전사에서 교수자가 실제로 한 말을 먼저 확인하고, 교수자 설명과 일반 지식을 구분해 답합니다.

대화 태그 규칙:
- 이전 대화는 [대화 N]으로 주제 번호가 붙어 있습니다.
- 이번 질문이 이전 대화 N의 후속 질문이면 그 대화를 이어서 답합니다. 다른 주제의 이전 대화는 참고만 합니다.
- 답변 맨 끝에 주제 번호를 <tag>N</tag> 형식으로 한 번만 붙입니다. 이전 대화의 후속이면 그 번호, 새 주제면 질문 아래에 안내된 새 번호를 씁니다."""

OVERVIEW_RULE = """

강의 전체 질문 규칙:
- 강의 전체를 묻는 질문은 강의 처음부터 질문 시점까지 '강의 전체 전사'의 구간 순서대로 다룹니다.
- 이전 대화의 정리를 근거로 삼지 않고, 강의 전사와 화면을 근거로 씁니다."""

PLAIN_MATH_RULE = """

수식 표기 규칙:
- 수식은 LaTeX 대신 Σ, ×, ᵀ, ² 같은 일반 기호로 씁니다.
- 답변 첫 줄에 #로 시작하는 제목을 쓰지 않습니다."""

TIME_STYLES = ("absolute", "relative", "collected")
CITE_ABSOLUTE = '"강의에서 [mm:ss]경에"'
CITE_BY_STYLE = {
    "absolute": CITE_ABSOLUTE,
    "relative": '"강의에서 약 N분 전에"',
    "collected": '"수집 시작 후 [mm:ss]경에"',
}

QA_SUMMARY_CHARS = 400


@dataclass(frozen=True, slots=True)
class PromptBundle:
    request: LLMRequest
    frame_ids: tuple[str, ...]
    segment_ids: tuple[str, ...]


def format_ms(ms: int) -> str:
    seconds = max(ms, 0) // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def build_prompt(
    request: QuestionRequest,
    selection: ContextSelection,
    session_dir: str | Path,
    *,
    time_style: str | None = None,
    plain_math: bool | None = None,
) -> PromptBundle:
    session_dir = Path(session_dir)
    style = time_style or env_choice("CLUE_TIME_STYLE", TIME_STYLES, "absolute")
    plain = env_flag("CLUE_PLAIN_MATH") if plain_math is None else plain_math

    def stamp(ms: int) -> str:
        if style != "relative":
            return format_ms(ms)
        minutes = round((request.submitted_ms - ms) / 60_000)
        return f"약 {minutes}분 전" if minutes >= 1 else "1분 이내"
    parts: list[ContentPart] = []
    frame_ids: list[str] = []
    segment_ids: list[str] = []

    def add_image(label: str, frame_id: str, image_path: str, timestamp_ms: int, suffix: str = "") -> None:
        if frame_id in frame_ids:
            return
        head = f"[{label}, {stamp(timestamp_ms)}{suffix}]"
        path = _resolve(session_dir, image_path)
        if path is None:
            parts.append(TextPart(f"{head} (이미지 없음)"))
            return
        parts.append(TextPart(head))
        parts.append(ImagePart(path))
        frame_ids.append(frame_id)

    if selection.overview_bins:
        blocks = [
            f"[구간 {i}: {stamp(b.start_ms)}~{stamp(b.end_ms)}]\n" + _transcript_lines(b.segments, stamp)
            for i, b in enumerate(selection.overview_bins, 1)
        ]
        parts.append(TextPart("## 강의 전체 전사 (구간별 발췌)\n" + "\n\n".join(blocks)))
        segment_ids.extend(s.segment_id for b in selection.overview_bins for s in b.segments)
    elif selection.t_star_ms is not None and selection.past_transcripts:
        parts.append(
            TextPart(
                f"## 관련 과거 전사 ({stamp(selection.t_star_ms)} 전후)\n"
                + _transcript_lines(selection.past_transcripts, stamp)
            )
        )
        segment_ids.extend(s.segment_id for s in selection.past_transcripts)
    for frame in selection.past_frames:
        add_image("과거 대표 화면", frame.frame_id, frame.image_path, frame.first_timestamp_ms, f", {frame.frame_type.value}")

    if selection.recent_transcripts:
        parts.append(TextPart("## 최근 강의 전사\n" + _transcript_lines(selection.recent_transcripts, stamp)))
        segment_ids.extend(s.segment_id for s in selection.recent_transcripts)
    else:
        parts.append(TextPart("## 최근 강의 전사\n(확정된 전사 없음)"))
    for frame in selection.recent_frames:
        add_image("최근 대표 화면", frame.frame_id, frame.image_path, frame.first_timestamp_ms, f", {frame.frame_type.value}")

    for snapshot in selection.snapshots:
        label = "질문 시작 화면" if snapshot.source == FrameSource.QUESTION_START else "제출 화면"
        add_image(label, snapshot.frame_id, snapshot.image_path, snapshot.timestamp_ms)

    if selection.qa_history:
        lines = []
        for pair in selection.qa_history:
            tag = f"[대화 {pair.context_tag}] " if pair.context_tag is not None else ""
            lines.append(f"{tag}[{stamp(pair.submitted_ms)}] 질문: {pair.question.strip()}")
            lines.append(f"답변: {_truncate(pair.answer.strip(), QA_SUMMARY_CHARS)}")
        parts.append(TextPart("## 이전 대화\n" + "\n".join(lines)))

    parts.append(
        TextPart(
            f"## 학생 질문 ({'지금' if style == 'relative' else '제출 시각 ' + format_ms(request.submitted_ms)})\n"
            f"{request.text.strip()}\n\n"
            f"(새 주제 번호: {selection.next_tag})"
        )
    )
    return PromptBundle(
        request=LLMRequest(
            instructions=(
                INSTRUCTIONS.replace(CITE_ABSOLUTE, CITE_BY_STYLE[style])
                + (PLAIN_MATH_RULE if plain else "")
                + (OVERVIEW_RULE if selection.overview_bins else "")
            ),
            parts=tuple(parts),
        ),
        frame_ids=tuple(frame_ids),
        segment_ids=tuple(dict.fromkeys(segment_ids)),
    )


def _transcript_lines(segments: Sequence[TranscriptSegment], stamp: Callable[[int], str] = format_ms) -> str:
    return "\n".join(f"[{stamp(s.start_ms)}] {s.text.strip()}" for s in segments)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _resolve(session_dir: Path, image_path: str) -> Path | None:
    path = session_dir.joinpath(*image_path.split("/"))
    return path if path.is_file() else None
