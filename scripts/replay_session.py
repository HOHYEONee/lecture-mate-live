from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

from context_qa import ContextStore, FakeEmbedder, LLMError, OpenAIClient, build_prompt, classify, format_ms, select
from context_qa.llm import TextPart, env_int
from context_qa.prompt import prompt_style_settings
from context_qa.recent_window import MODE as RECENT_WINDOW
from context_qa.selector import RAG_TYPES, eligible_rag_hits
from context_qa.service import DEFAULT_MAX_FRAMES, DEFAULT_RECENT_WINDOW_MS
from context_qa.store import StoredFrame
from context_qa.tagfilter import TagFilter
from interface_spec.contracts import (
    FrameDecision,
    FrameRecord,
    FrameSource,
    FrameType,
    QuestionRequest,
    RAGSearchHit,
)
from session_analyzer.reader import snapshot
from session_analyzer.report import safe_name

INPUT_LEAD_MS = 3000
HIT_PREVIEW_CHARS = 80
WARMUP_QUERY = "강의 내용 예열 검색"
FAKE_WARNING = "[경고] 임베딩 모델을 쓸 수 없어 FakeEmbedder로 전사를 다시 색인했습니다. 실제 앱과 검색 결과가 다릅니다."


@dataclass
class ReplayItem:
    index: int
    text: str
    submitted_ms: int
    input_started_ms: int
    question_id: str | None = None
    original_type: str | None = None
    input_capture_seq: int | None = None
    submit_capture_seq: int | None = None
    original_input_tokens: int | None = None
    original_answer: str | None = None


@dataclass
class RecordingRAG:
    inner: object
    query: str | None = None
    hits: tuple[RAGSearchHit, ...] = ()
    calls: int = 0

    def reset(self) -> None:
        self.query, self.hits = None, ()

    def search(self, query: str, top_k: int, until_ms: int | None = None):
        self.calls += 1
        self.query = query
        self.hits = ()
        self.hits = tuple(self.inner.search(query, top_k, until_ms=until_ms))
        return self.hits

    def stop(self) -> None:
        self.inner.stop()


@dataclass
class ReplayContext:
    session_dir: Path
    session_id: str
    store: ContextStore
    db: sqlite3.Connection
    rag: RecordingRAG | None
    notes: list[str] = field(default_factory=list)


def parse_time(value: str) -> int:
    parts = [int(p) for p in value.split(":")]
    if not 2 <= len(parts) <= 3:
        raise ValueError(f"time must be mm:ss or h:mm:ss: {value!r}")
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds * 1000


def parse_range(value: str) -> tuple[int, int]:
    start, _, end = value.partition("-")
    lo, hi = parse_time(start.strip()), parse_time(end.strip())
    if hi <= lo:
        raise ValueError(f"range end must be after start: {value!r}")
    return lo, hi


def copy_database(session_dir: Path, work_dir: Path) -> Path:
    target = work_dir / "metadata.db"
    with snapshot(session_dir / "metadata.db") as source, closing(sqlite3.connect(target)) as copied:
        source.backup(copied)
    return target


def session_id_of(db: sqlite3.Connection, fallback: str) -> str:
    available = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "session_evaluation" in available:
        if db.execute("SELECT 1 FROM session_evaluation WHERE strategy = ?", (RECENT_WINDOW,)).fetchone():
            raise ValueError("Recent-window 세션은 Full 재생 대신 세션 분석기로 확인하세요.")
    if "recent_window_storage" in available:
        raise ValueError("Recent-window 세션은 Full 재생 대신 세션 분석기로 확인하세요.")
    ids = {
        row[0]
        for table in ("questions", "frames", "transcripts", "session_evaluation") if table in available
        for row in db.execute(f"SELECT DISTINCT session_id FROM {table} LIMIT 2")
    }
    if len(ids) > 1:
        raise ValueError("여러 session_id가 있는 DB는 재생할 수 없습니다.")
    return next(iter(ids), fallback)


def load_items(db: sqlite3.Connection, session_id: str) -> list[ReplayItem]:
    rows = db.execute(
        "SELECT q.question_id, q.text, q.input_started_ms, q.submitted_ms, q.input_capture_seq, "
        "q.submit_capture_seq, q.question_type, a.input_tokens, a.answer FROM questions q "
        "LEFT JOIN answers a ON a.session_id = q.session_id AND a.question_id = q.question_id "
        "WHERE q.session_id = ? ORDER BY q.submitted_ms, q.question_id",
        (session_id,),
    ).fetchall()
    return [
        ReplayItem(
            index=i,
            question_id=r[0],
            text=r[1],
            input_started_ms=r[2],
            submitted_ms=r[3],
            input_capture_seq=r[4],
            submit_capture_seq=r[5],
            original_type=r[6],
            original_input_tokens=r[7],
            original_answer=r[8],
        )
        for i, r in enumerate(rows, 1)
    ]


def filter_items(items: list[ReplayItem], only: list[str]) -> list[ReplayItem]:
    if not only:
        return items
    picked = []
    for item in items:
        for key in only:
            number = key[1:] if key[:1] in "Qq" else key
            if (number.isdigit() and int(number) == item.index) or (not key.isdigit() and key in item.text):
                picked.append(item)
                break
    return picked


def _snapshot_frame(db: sqlite3.Connection, session_id: str, seq: int | None, source: FrameSource) -> FrameRecord | None:
    if seq is None or seq < 0:
        return None
    row = db.execute(
        "SELECT frame_id, first_capture_seq, first_timestamp_ms, image_path, frame_type, group_id FROM frames "
        "WHERE session_id = ? AND source = ? AND first_capture_seq = ?",
        (session_id, source.value, seq),
    ).fetchone()
    if row is None:
        return None
    return FrameRecord(session_id, row[0], row[1], row[2], row[3], FrameType(row[4]), source, row[5],
                       FrameDecision.QUESTION_SNAPSHOT)


def _substitute_frame(ctx: ReplayContext, at_ms: int) -> FrameRecord | None:
    frames = ctx.store.recent_representative_frames(at_ms, limit=1)
    if not frames:
        return None
    f: StoredFrame = frames[-1]
    return FrameRecord(ctx.session_id, f.frame_id, f.first_capture_seq, f.first_timestamp_ms, f.image_path,
                       f.frame_type, FrameSource.QUESTION_SUBMIT, None, FrameDecision.QUESTION_SNAPSHOT)


def build_request(ctx: ReplayContext, item: ReplayItem) -> tuple[QuestionRequest, list[str]]:
    notes: list[str] = []
    start = _snapshot_frame(ctx.db, ctx.session_id, item.input_capture_seq, FrameSource.QUESTION_START)
    submit = _snapshot_frame(ctx.db, ctx.session_id, item.submit_capture_seq, FrameSource.QUESTION_SUBMIT)
    if start is not None and start.timestamp_ms > item.submitted_ms:
        start = None
    if submit is not None and submit.timestamp_ms > item.submitted_ms:
        submit = None
    if item.question_id is None:
        substitute = _substitute_frame(ctx, item.submitted_ms)
        if substitute is not None:
            notes.append(f"snapshot_substituted: {substitute.frame_id}")
            start, submit = replace(substitute, source=FrameSource.QUESTION_START), substitute
    if start is None:
        notes.append("input_snapshot_missing")
    if submit is None:
        notes.append("submit_snapshot_missing")
    request = QuestionRequest(
        session_id=ctx.session_id,
        question_id=item.question_id or f"replay-{item.index:03d}",
        text=item.text,
        input_started_ms=min(item.input_started_ms, item.submitted_ms),
        submitted_ms=item.submitted_ms,
        input_frame=start,
        submit_frame=submit,
    )
    return request, notes


def make_rag(store: ContextStore, session_id: str, embedder_factory: Callable[[], object] | None = None):
    notes: list[str] = []
    try:
        from rag import HybridRAGIndex
    except ImportError as exc:
        notes.append(f"rag_unavailable: {exc}")
        return None, notes
    embedder = None
    if embedder_factory is not None:
        embedder = embedder_factory()
    else:
        try:
            from rag.embeddings import (
                DEFAULT_EMBEDDING_REVISION,
                SentenceTransformerEmbedder,
                default_embedding_is_ready,
            )
            if default_embedding_is_ready():
                embedder = SentenceTransformerEmbedder(local_files_only=True, revision=DEFAULT_EMBEDDING_REVISION)
        except ImportError:
            embedder = None
    reranker = None
    if os.environ.get("CLUE_USE_KO_RERANKER", "0").strip().lower() in {"1", "true", "yes"}:
        from rag.reranker import KoReranker
        reranker = KoReranker(device=os.environ.get("CLUE_RERANKER_DEVICE", "cpu"))
        notes.append("reranker: KoReranker")
    if embedder is None:
        index = HybridRAGIndex(embedder=FakeEmbedder(), reranker=reranker)
        index.start(session_id, ())
        for segment in store.transcripts_between(None, 10**12):
            index.index_transcript(segment)
        index.flush_pending()
        notes.append("fake_embedder_reindexed")
        notes.append(f"warmup_ms: {warm_up(index)}")
        return index, notes
    chunks = store.load_chunks()
    index = HybridRAGIndex(embedder=embedder, reranker=reranker)
    index.start(session_id, chunks)
    notes.append(f"restored_chunks: {len(chunks)} model={getattr(embedder, 'model_name', '?')}")
    notes.append(f"warmup_ms: {warm_up(index)}")
    return index, notes


def warm_up(index) -> int:
    started = time.monotonic_ns()
    index.search(WARMUP_QUERY, top_k=1)
    return (time.monotonic_ns() - started) // 1_000_000


def _range(segments) -> str | None:
    if not segments:
        return None
    return f"{format_ms(min(s.start_ms for s in segments))}~{format_ms(max(s.end_ms for s in segments))}"


def coverage(store: ContextStore, segment_ids: set[str], expect: tuple[int, int], until_ms: int) -> dict:
    lo, hi = expect
    inside = [
        s for s in store.transcripts_between(None, until_ms, cutoff_source_audio=True)
        if s.start_ms < hi and s.end_ms > lo
    ]
    if not inside:
        return {"range": f"{format_ms(lo)}-{format_ms(hi)}", "segments": 0, "included": 0, "ratio": None,
                "verdict": "구간 전사 없음"}
    included = sum(1 for s in inside if s.segment_id in segment_ids)
    ratio = included / len(inside)
    verdict = "예" if ratio >= 0.5 else ("부분" if included else "아니오")
    return {"range": f"{format_ms(lo)}-{format_ms(hi)}", "segments": len(inside), "included": included,
            "ratio": round(ratio, 3), "verdict": verdict}


def prompt_size(bundle) -> tuple[int, int]:
    chars = len(bundle.request.instructions)
    images = 0
    for part in bundle.request.parts:
        if isinstance(part, TextPart):
            chars += len(part.text)
        else:
            images += 1
    return chars, images


def run_llm(llm, bundle) -> dict:
    started = time.monotonic_ns()
    first_ms = None
    parts: list[str] = []
    tags = TagFilter()
    stream = None
    try:
        stream = llm.stream(bundle.request)
        for text in stream:
            visible = tags.feed(text)
            if visible:
                if first_ms is None:
                    first_ms = (time.monotonic_ns() - started) // 1_000_000
                parts.append(visible)
        tail = tags.finish()
        if tail:
            if first_ms is None:
                first_ms = (time.monotonic_ns() - started) // 1_000_000
            parts.append(tail)
    except LLMError as exc:
        return {"error": f"{exc.code}: {exc}", "total_ms": (time.monotonic_ns() - started) // 1_000_000}
    finally:
        if stream is not None:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
    usage = getattr(stream, "usage", None)
    return {
        "answer": "".join(parts).rstrip(),
        "tag": tags.tag,
        "first_ms": first_ms,
        "total_ms": (time.monotonic_ns() - started) // 1_000_000,
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
    }


def replay_item(ctx: ReplayContext, item: ReplayItem, *, max_frames: int, recent_window_ms: int,
                expect: tuple[int, int] | None = None, llm=None) -> dict:
    request, notes = build_request(ctx, item)
    question_type = classify(item.text)
    if ctx.rag is not None:
        ctx.rag.reset()
    selection = select(request, question_type, ctx.store, ctx.rag, max_frames=max_frames,
                       recent_window_ms=recent_window_ms)
    bundle = build_prompt(request, selection, ctx.session_dir)
    chars, images = prompt_size(bundle)
    until = item.submitted_ms
    future = sum(1 for f in selection.frames if f.first_timestamp_ms > until)
    future += sum(1 for s in selection.snapshots if s.timestamp_ms > until)
    future_segments = sum(
        max(s.end_ms, s.source_audio_end_ms or s.end_ms) > until
        for s in selection.recent_transcripts + selection.past_transcripts
    )
    hits = eligible_rag_hits(ctx.rag.hits, ctx.store, until) if ctx.rag is not None else ()
    result = {
        "index": item.index,
        "question_id": item.question_id,
        "at": format_ms(until),
        "submitted_ms": until,
        "question": item.text,
        "original_type": item.original_type,
        "type": question_type.value,
        "rag_run": question_type in RAG_TYPES and ctx.rag is not None,
        "rag_query": ctx.rag.query if ctx.rag is not None else None,
        "rag_search_ms": selection.rag_search_ms,
        "t_star": format_ms(selection.t_star_ms) if selection.t_star_ms is not None else None,
        "top_hit": (
            {"range": f"{format_ms(hits[0].start_ms)}~{format_ms(hits[0].end_ms)}",
             "text": " ".join(hits[0].text.split())[:HIT_PREVIEW_CHARS]}
            if hits else None
        ),
        "notes": list(notes) + list(selection.notes),
        "past_range": _range(selection.past_transcripts),
        "past_segments": len(selection.past_transcripts),
        "recent_range": _range(selection.recent_transcripts),
        "recent_segments": len(selection.recent_transcripts),
        "frames": {"past": len(selection.past_frames), "recent": len(selection.recent_frames),
                   "snapshots": len(selection.snapshots)},
        "frame_ids": bundle.frame_ids,
        "segment_ids": bundle.segment_ids,
        "qa_ids": bundle.qa_ids,
        "future_frames": future,
        "future_segments": future_segments,
        "transcript_chars": sum(len(s.text) for s in selection.past_transcripts + selection.recent_transcripts),
        "overview_bins": [
            {"bin": f"{format_ms(b.start_ms)}~{format_ms(b.end_ms)}", "covered": _range(b.segments),
             "segments": len(b.segments), "chars": sum(len(s.text) for s in b.segments)}
            for b in selection.overview_bins
        ],
        "prompt_chars": chars,
        "prompt_images": images,
        "original_input_tokens": item.original_input_tokens,
        "expect": coverage(ctx.store, set(bundle.segment_ids), expect, until) if expect else None,
    }
    if llm is not None:
        result["llm"] = run_llm(llm, bundle)
        result["original_answer"] = item.original_answer
    return result


def ask_items(texts: list[str], times: list[str], start_index: int) -> list[ReplayItem]:
    if not texts:
        return []
    if len(times) == 1:
        times = times * len(texts)
    if len(times) != len(texts):
        raise ValueError("--at must be given once or once per --ask")
    items = []
    for i, (text, at) in enumerate(zip(texts, times)):
        ms = parse_time(at)
        items.append(ReplayItem(index=start_index + i, text=text, submitted_ms=ms,
                                input_started_ms=max(ms - INPUT_LEAD_MS, 0)))
    return items


def replay_session(
    session_dir: Path,
    *,
    only: list[str] | None = None,
    asks: list[str] | None = None,
    ask_times: list[str] | None = None,
    include_db: bool = True,
    expect: tuple[int, int] | None = None,
    llm=None,
    rag_factory: Callable[[ContextStore, str], tuple[object | None, list[str]]] | None = None,
    max_frames: int | None = None,
    recent_window_ms: int | None = None,
) -> dict:
    session_dir = Path(session_dir)
    max_frames = max_frames or env_int("CLUE_MAX_FRAMES", DEFAULT_MAX_FRAMES)
    recent_window_ms = recent_window_ms or env_int("CLUE_RECENT_WINDOW_MS", DEFAULT_RECENT_WINDOW_MS)
    with tempfile.TemporaryDirectory(prefix="clue-replay-") as tmp:
        db_path = copy_database(session_dir, Path(tmp))
        db = sqlite3.connect(str(db_path))
        try:
            session_id = session_id_of(db, session_dir.name)
            store = ContextStore(session_id, db_path, replay_answer_timing=True)
            rag = None
            try:
                rag, rag_notes = (rag_factory or make_rag)(store, session_id)
                ctx = ReplayContext(session_dir, session_id, store, db,
                                    RecordingRAG(rag) if rag is not None else None, list(rag_notes))
                stored = load_items(db, session_id)
                items = filter_items(stored, only or []) if include_db else []
                items += ask_items(asks or [], ask_times or [], len(stored) + 1)
                results = [replay_item(ctx, item, max_frames=max_frames, recent_window_ms=recent_window_ms,
                                       expect=expect, llm=llm) for item in items]
            finally:
                if rag is not None:
                    try:
                        rag.stop()
                    except Exception as exc:
                        ctx.notes.append(f"rag_stop_failed: {type(exc).__name__}: {exc}")
                store.close()
        finally:
            db.close()
    return {
        "session_id": session_id,
        "session_dir": str(session_dir),
        "created": datetime.now().isoformat(timespec="seconds"),
        "mode": "llm" if llm is not None else "dry-run",
        "prompt_style": prompt_style_settings(),
        "model": getattr(llm, "model", None),
        "max_frames": max_frames,
        "recent_window_ms": recent_window_ms,
        "notes": ctx.notes,
        "results": results,
    }


def _cell(value: object) -> str:
    if value is None:
        return "-"
    return str(value).replace("|", "/").replace("\n", " ")


def to_markdown(report: dict) -> str:
    lines = [
        f"# 세션 재질문 {report['session_id'][:8]} ({report['mode']})",
        "",
        f"- 세션: {report['session_dir']}",
        f"- 생성: {report['created']}, max_frames={report['max_frames']}, recent_window_ms={report['recent_window_ms']}",
        f"- RAG: {', '.join(report['notes']) or '-'}",
        "- 검색ms는 모델 로딩을 뺀 값입니다(질문 전에 예열 검색 1회, 그 시간은 warmup_ms).",
    ]
    if "fake_embedder_reindexed" in report["notes"]:
        lines.append(f"- {FAKE_WARNING}")
    lines += [
        "",
        "| # | 시각 | 질문 | 유형(원래→지금) | RAG | 검색ms | t* | 과거 전사 | 최근 전사 | 화면 과거/최근/스냅샷 "
        "| 미래 | 프롬프트 글자 | 이미지 | 원래 입력토큰 | 기대구간 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["results"]:
        f = r["frames"]
        expect = r["expect"]
        lines.append(
            "| " + " | ".join(_cell(v) for v in (
                r["index"], r["at"], r["question"][:40], f"{r['original_type'] or '-'}→{r['type']}",
                "예" if r["rag_run"] else "아니오", r["rag_search_ms"], r["t_star"],
                r["past_range"], r["recent_range"], f"{f['past']}/{f['recent']}/{f['snapshots']}",
                r["future_frames"] + r["future_segments"], r["prompt_chars"], r["prompt_images"],
                r["original_input_tokens"],
                f"{expect['verdict']} {expect['included']}/{expect['segments']}" if expect else None,
            )) + " |"
        )
    if any("llm" in r for r in report["results"]):
        lines += ["", "| # | 첫 응답ms | 전체ms | 입력토큰 | 출력토큰 | 태그 | 오류 |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in report["results"]:
            m = r.get("llm") or {}
            lines.append("| " + " | ".join(_cell(v) for v in (
                r["index"], m.get("first_ms"), m.get("total_ms"), m.get("input_tokens"),
                m.get("output_tokens"), m.get("tag"), m.get("error"))) + " |")
    lines += ["", "## 질문별 상세", ""]
    for r in report["results"]:
        lines.append(f"### {r['index']}. [{r['at']}] {r['question']}")
        lines.append("")
        lines.append(f"- 검색어: {_cell(r['rag_query'])}")
        hit = r["top_hit"]
        lines.append(f"- top hit: {hit['range'] + ' ' + hit['text'] if hit else '-'}")
        lines.append(f"- notes: {', '.join(r['notes']) or '-'}")
        lines.append(f"- 전사 글자: {r['transcript_chars']}")
        for b in r["overview_bins"]:
            lines.append(f"- 구간 {b['bin']}: 포함 {b['covered']}, {b['segments']}개, {b['chars']}자")
        if "llm" in r:
            lines.append("")
            lines.append("답변:")
            lines.append("")
            lines.append(r["llm"].get("answer") or r["llm"].get("error") or "-")
        lines.append("")
    return "\n".join(lines)


def write_report(report: dict, out_dir: Path, label: str | None = None) -> tuple[Path, Path]:
    if out_dir.resolve().is_relative_to(Path(report["session_dir"]).resolve()):
        raise ValueError("재생 보고서 폴더를 원본 세션 외부에 지정하세요.")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = f"{safe_name(report['session_id'][:8]).rpartition('-')[0]}-{stamp}"
    if label:
        name += f"-{safe_name(label).rpartition('-')[0]}"
    json_path = out_dir / f"{name}.json"
    md_path = out_dir / f"{name}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="re-ask questions against a saved CLUE session without modifying it")
    parser.add_argument("--session", required=True, type=Path, help="session folder containing metadata.db")
    parser.add_argument("--only", action="append", default=[], help="question number (17 or Q17) or text substring")
    parser.add_argument("--ask", action="append", default=[], help="extra question text")
    parser.add_argument("--at", action="append", default=[], help="time for --ask, mm:ss or h:mm:ss")
    parser.add_argument("--no-db-questions", action="store_true", help="only run --ask questions")
    parser.add_argument("--expect-range", type=parse_range, help="e.g. 32:45-37:16")
    parser.add_argument("--llm", action="store_true", help="call the real model (costs money)")
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--out-dir", type=Path, default=Path("analysis") / "replay")
    parser.add_argument("--label")
    args = parser.parse_args()

    if args.ask and not args.at:
        parser.error("--ask requires --at")
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    llm = None
    if args.llm:
        try:
            llm = OpenAIClient(model=args.model, reasoning_effort=args.effort)
        except LLMError as exc:
            print(f"{exc.code}: {exc}", file=sys.stderr)
            return 2
    try:
        report = replay_session(
            args.session, only=args.only, asks=args.ask, ask_times=args.at,
            include_db=not args.no_db_questions, expect=args.expect_range, llm=llm,
        )
        json_path, md_path = write_report(report, args.out_dir, args.label)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"세션 재생 실패: {exc}", file=sys.stderr)
        return 2
    if "fake_embedder_reindexed" in report["notes"]:
        print(FAKE_WARNING)
    for r in report["results"]:
        hit = r["top_hit"]
        print(f"{r['index']:>3} [{r['at']}] {r['original_type'] or '-'}->{r['type']} rag={'Y' if r['rag_run'] else 'N'} "
              f"ms={r['rag_search_ms']} t*={r['t_star']} past={r['past_range']} recent={r['recent_range']} "
              f"chars={r['prompt_chars']} img={r['prompt_images']}"
              + (f" expect={r['expect']['verdict']}" if r["expect"] else "")
              + (f" hit={hit['range']}" if hit else ""))
    print(f"json={json_path}\nmd={md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
