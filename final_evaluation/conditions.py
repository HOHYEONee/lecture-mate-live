"""Condition-specific evidence access and human-readable input records."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic_ns

from context_qa.classifier import QuestionType, classify
from context_qa.llm import ImagePart
from context_qa.prompt import PromptBundle, build_prompt, build_restricted_prompt
from context_qa.recent_window import select_recent_window
from context_qa.selector import ContextSelection, PAST_WINDOW_MS, RAG_TYPES, _past_hit, select
from interface_spec.contracts import QuestionRequest

from .snapshot import Snapshot, stored


class TracedSearch:
    def __init__(self, index) -> None:
        self.index = index
        self.searches = []

    def search(self, query, **kwargs):
        try:
            hits = self.index.search(query, **kwargs)
        except Exception as exc:
            self.searches.append({"error": type(exc).__name__})
            raise
        self.searches.append({
            "hits": [{"chunk_id": h.chunk_id, "start_ms": h.start_ms, "end_ms": h.end_ms,
                      "segment_ids": h.segment_ids, "score": h.score} for h in hits]
        })
        return hits


@dataclass(frozen=True)
class Prepared:
    prompt: PromptBundle
    selection: ContextSelection
    searches: tuple[dict, ...]

    def record(self, folder: Path) -> dict:
        parts = [
            {"image": part.path.relative_to(folder).as_posix()} if isinstance(part, ImagePart)
            else {"text": part.text} for part in self.prompt.request.parts
        ]
        return {
            "instructions": self.prompt.request.instructions, "parts": parts,
            "frame_ids": self.prompt.frame_ids, "segment_ids": self.prompt.segment_ids,
            "qa_ids": self.prompt.qa_ids, "transcript_start_ms": self.prompt.transcript_start_ms,
            "transcript_end_ms": self.prompt.transcript_end_ms,
            "selection": asdict(self.selection), "rag_searches": self.searches,
            "auxiliary_services": {"intent_classifier": "local_rules" if self.selection.question_type else None,
                                   "rag_search": "local_hybrid" if self.searches else None, "api_calls": 0},
        }


def prepare(condition: str, snapshot: Snapshot, qid: str, text: str, folder: Path,
            settings: dict, history=(), rag_template=None) -> Prepared:
    until = snapshot.session_ns // 1_000_000
    request = QuestionRequest(snapshot.session_id, qid, text, until, until, submitted_ns=snapshot.session_ns)
    style = settings["prompt_style"]
    rag = None
    if condition == "a":
        selection = ContextSelection(None, (), (), (), (), (), None, ())
    elif condition in {"recent_window", "c"}:
        baseline = condition == "recent_window"
        view = snapshot.view(transcripts=baseline, history=history if baseline else ())
        candidates = snapshot.raw
        if snapshot.submit_frame is not None:
            candidates += (replace(stored(snapshot.submit_frame), first_timestamp_ns=snapshot.session_ns),)
        selection = select_recent_window(request, view, frames=candidates)
    elif condition in {"full", "b"}:
        full = condition == "full"
        view = snapshot.view(frames=full, transcripts=True, history=history if full else ())
        intent = classify(text)
        uses_rag = intent in RAG_TYPES or not full and intent == QuestionType.OVERVIEW
        if uses_rag and rag_template is not None:
            rag = TracedSearch(rag_template.frozen_search_index(snapshot.session_id, snapshot.chunks))
        try:
            if full:
                request = replace(request, submit_frame=snapshot.submit_frame)
                selection = select(request, intent, view, rag, max_frames=settings["max_frames"],
                                   recent_window_ms=settings["transcript_window_ms"])
            else:
                selection = select_text(request, intent, view, rag, uses_rag)
        finally:
            if rag is not None:
                rag.index.stop()
    else:
        raise ValueError(f"unknown evaluation condition: {condition}")
    if condition in {"a", "b", "c"}:
        bundle = build_restricted_prompt(request, selection, folder, condition=condition, **style)
    else:
        bundle = build_prompt(request, selection, folder, recent_window=condition == "recent_window",
                              verbatim_question=True, **style)
        if len(bundle.frame_ids) != len(selection.frames) + len(selection.snapshots):
            raise FileNotFoundError("스냅샷의 화면 파일이 누락되었습니다.")
    return Prepared(bundle, selection, () if rag is None else tuple(rag.searches))


def select_text(request, intent, view, rag, uses_rag: bool) -> ContextSelection:
    until = request.submitted_ms
    recent = view.transcripts_between(until - 600_000, until, cutoff_source_audio=True)
    notes = []
    past = ()
    center = search_ms = None
    if uses_rag:
        started = monotonic_ns()
        hit = _past_hit(request.text, rag, view, until, notes)
        if rag is not None:
            search_ms = (monotonic_ns() - started) // 1_000_000
        if hit is not None:
            center = (hit.start_ms + hit.end_ms) // 2
            recent_ids = {s.segment_id for s in recent}
            past = tuple(s for s in view.transcripts_between(
                center - PAST_WINDOW_MS, min(center + PAST_WINDOW_MS, until)
            ) if s.segment_id not in recent_ids and (s.source_audio_end_ms or s.end_ms) <= until)
    return ContextSelection(intent, (), (), (), recent, past, center, (), tuple(notes), rag_search_ms=search_ms)
