from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Full, Queue

from interface_spec.contracts import (
    AnswerCancelled,
    AnswerDelta,
    AnswerEvent,
    AnswerEventCallback,
    AnswerFailed,
    AnswerResult,
    ErrorCallback,
    IngestEvent,
    ModuleError,
    ModuleName,
    QuestionRequest,
    RAGIndexAPI,
    TranscriptSegment,
)

from .classifier import classify
from .evaluation import PRICING_DATE, PRICING_SOURCE, capture_attempt, model_settings, total_cost, total_usage
from .llm import LLMClient, LLMError, LLMStream, OpenAIClient, Usage, env_int
from .prompt import PromptBundle, build_prompt, prompt_style_settings
from .recent_window import FRAME_WINDOW_MS, MAX_FRAMES, MODE, QA_PAIRS
from .recent_window_store import PendingFrameWindow, RecentWindowStore
from .selector import ContextSelection, select
from .store import ContextStore
from .tagfilter import TagFilter


DEFAULT_MAX_FRAMES = 8
DEFAULT_RECENT_WINDOW_MS = 600_000
LLM_ATTEMPTS = 2
RETRY_DELAY_S = 1.0


@dataclass(eq=False, slots=True)
class _QuestionTask:
    request: QuestionRequest
    started_ns: int = field(default_factory=time.monotonic_ns)
    parts: list[str] = field(default_factory=list)
    done: bool = False
    usage: Usage | None = None
    registered: bool = False
    recorded: bool = False
    terminal: AnswerEvent | None = None
    rag_search_ms: int | None = None
    retries: int = 0
    store: ContextStore | None = None
    frame_window: PendingFrameWindow | None = None
    bundle: PromptBundle | None = None
    settings: dict = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)
    first_latency: int | None = None
    worker: threading.Thread | None = None

    def elapsed_ms(self) -> int:
        return (time.monotonic_ns() - self.started_ns) // 1_000_000


class ContextQAService:
    def __init__(
        self,
        llm: LLMClient | None = None,
        recent_window_ms: int | None = None,
        batch_size: int = 100,
        poll_timeout_s: float = 0.2,
        stop_timeout_s: float = 5.0,
        strategy: str = "full",
        rag: RAGIndexAPI | None = None,
        max_frames: int | None = None,
        wait_for_capture: Callable[[float], bool] | None = None,
        on_context_available: Callable[[tuple], None] | None = None,
    ) -> None:
        self._llm = llm
        self._max_frames = max_frames or env_int("CLUE_MAX_FRAMES", DEFAULT_MAX_FRAMES)
        recent_window_ms = recent_window_ms or env_int("CLUE_RECENT_WINDOW_MS", DEFAULT_RECENT_WINDOW_MS)
        self.last_selection: ContextSelection | None = None
        self.last_prompt: PromptBundle | None = None
        self.startup_notes: tuple[str, ...] = ()
        self._rag = None if strategy == MODE else rag
        self._rag_active = False
        self._rag_queue: Queue[TranscriptSegment | None] | None = None
        self._rag_thread: threading.Thread | None = None
        self._strategy = strategy
        self._wait_for_capture = wait_for_capture
        self._on_context_available = on_context_available
        self._session_settings: dict = {}
        self._recent_window_ms = recent_window_ms
        self._batch_size = batch_size
        self._poll_timeout_s = poll_timeout_s
        self._stop_timeout_s = stop_timeout_s
        self._store: ContextStore | None = None
        self._session_dir: Path | None = None
        self._queue: Queue[IngestEvent] | None = None
        self._on_answer_event: AnswerEventCallback | None = None
        self._on_error: ErrorCallback | None = None
        self._session_id: str | None = None
        self._stopping = threading.Event()
        self._ingest_thread: threading.Thread | None = None
        self._qa_lock = threading.RLock()
        self._active: _QuestionTask | None = None
        self._qa_thread: threading.Thread | None = None
        self._tasks: set[_QuestionTask] = set()
        self.last_usage: Usage | None = None

    @property
    def store(self) -> ContextStore | None:
        return self._store

    @property
    def rag(self) -> RAGIndexAPI | None:
        return self._rag if self._rag_active else None

    @property
    def session_settings(self) -> dict:
        return dict(self._session_settings)

    def start(
        self,
        session_id: str,
        session_dir: str,
        input_queue: Queue[IngestEvent],
        on_answer_event: AnswerEventCallback,
        on_error: ErrorCallback,
    ) -> None:
        if self._ingest_thread is not None:
            raise RuntimeError("context_qa service already started")
        self._session_id = session_id
        self._session_dir = Path(session_dir)
        store = (RecentWindowStore(session_id, self._session_dir) if self._strategy == MODE
                 else ContextStore(session_id, self._session_dir / "metadata.db"))
        try:
            settings = {
                "llm": model_settings(self._llm), "llm_max_attempts": LLM_ATTEMPTS,
                "prompt_style": prompt_style_settings(),
                "llm_retry_delay_s": RETRY_DELAY_S,
                "frame_window_ms": FRAME_WINDOW_MS if self._strategy == MODE else None,
                "max_frames": MAX_FRAMES if self._strategy == MODE else self._max_frames,
                "transcript_window_ms": None if self._strategy == MODE else self._recent_window_ms,
                "qa_pairs": QA_PAIRS if self._strategy == MODE else None,
                "rag_configured": self._rag is not None,
                "rag": getattr(self._rag, "runtime_settings", None),
            }
            store.set_evaluation(self._strategy, settings)
        except Exception:
            store.close()
            raise
        self._store = store
        self._session_settings = settings
        self._queue = input_queue
        self._on_answer_event = on_answer_event
        self._on_error = on_error
        self.last_selection = None
        self.last_prompt = None
        self.last_usage = None
        self._stopping.clear()
        self._start_rag(session_id)
        self._ingest_thread = threading.Thread(
            target=self._ingest_loop, name="context-qa-ingest", daemon=True
        )
        self._ingest_thread.start()

    def record_capture_settings(self, *, capture_region_change: dict | None = None, **settings) -> None:
        with self._qa_lock:
            self._session_settings.update(settings)
            if capture_region_change is not None:
                self._session_settings.setdefault("capture_regions", []).append(capture_region_change)
            self._store.set_evaluation(self._strategy, self._session_settings)

    @contextmanager
    def recent_window_submission(self):
        with self._qa_lock:
            store = self._store
            if not isinstance(store, RecentWindowStore):
                raise RuntimeError("Recent-window capture is not running")
            with store.submission_boundary():
                yield

    def ask_async(self, request: QuestionRequest) -> None:
        task = _QuestionTask(request)
        with self._qa_lock:
            reason = None
            if self._ingest_thread is None:
                reason = ("not_started", "context_qa service is not running")
            elif self._stopping.is_set():
                reason = ("stopping", "context_qa service is stopping")
            elif request.session_id != self._session_id:
                reason = ("session_mismatch", "question belongs to another session")
            elif self._active is not None:
                reason = ("busy", f"question {self._active.request.question_id} is still generating")
            if reason is not None:
                task.done = True
                self._emit(_failed(task, *reason))
                return
            task.store = self._store
            if isinstance(task.store, RecentWindowStore):
                task.frame_window = task.store.reserve_window(request)
            self._active = task
            self._tasks.add(task)
            self.last_usage = None
            self._qa_thread = threading.Thread(
                target=self._answer, args=(task,), name="context-qa-answer", daemon=True
            )
            task.worker = self._qa_thread
            self._qa_thread.start()

    def cancel_question(self, question_id: str) -> None:
        with self._qa_lock:
            task = self._active
            if task is None or task.request.question_id != question_id:
                return
            self._finish(
                task,
                AnswerCancelled(
                    session_id=task.request.session_id,
                    question_id=question_id,
                    partial_answer="".join(task.parts),
                    elapsed_ms=task.elapsed_ms(),
                ),
            )

    def drain_and_stop(self) -> None:
        if self._ingest_thread is None:
            return
        self._stopping.set()
        try:
            self._ingest_thread.join()
            self._stop_rag()
            with self._qa_lock:
                active = self._active
                tasks = tuple(self._tasks)
            if active is not None:
                self.cancel_question(active.request.question_id)
            deadline = time.monotonic() + self._stop_timeout_s
            for task in tasks:
                task.worker.join(timeout=max(0, deadline - time.monotonic()))
                if task.registered and task.terminal is not None:
                    self._record(task, task.terminal)
        finally:
            self._ingest_thread = None
            if self._store is not None:
                self._store.close()

    def _start_rag(self, session_id: str) -> None:
        self._rag_active = False
        self._rag_queue = None
        self._rag_thread = None
        if self._rag is None:
            return
        assert self._store is not None
        try:
            restored = self._store.load_chunks()
            try:
                self._rag.start(session_id, restored)
            except ValueError as exc:
                self._report("rag_restore_failed", f"{len(restored)} chunks not restored: {exc}", True)
                self._rag.start(session_id, ())
        except Exception as exc:
            self._report("rag_start_failed", f"{type(exc).__name__}: {exc}", True)
            return
        self._rag_active = True
        self._rag_queue = Queue()
        self._rag_thread = threading.Thread(
            target=self._rag_loop, name="context-qa-rag", daemon=True
        )
        self._rag_thread.start()

    def _rag_loop(self) -> None:
        assert self._rag_queue is not None and self._rag is not None
        while True:
            segment = self._rag_queue.get()
            try:
                if segment is None:
                    return
                try:
                    chunks = self._rag.index_transcript(segment)
                except Exception as exc:
                    self._report(
                        "rag_index_failed",
                        f"segment_id={segment.segment_id}: {type(exc).__name__}: {exc}",
                        True,
                    )
                    continue
                self._save_chunks(chunks)
            finally:
                self._rag_queue.task_done()

    def wait_answer_saved(self, timeout: float | None = None) -> bool:
        thread = self._qa_thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def wait_rag_idle(self) -> None:
        queue = self._rag_queue
        if self._rag_active and queue is not None:
            queue.join()

    def _save_chunks(self, chunks: tuple) -> None:
        if not chunks:
            return
        assert self._store is not None
        try:
            self._store.add_chunks(chunks)
            if self._on_context_available is not None:
                self._on_context_available(chunks)
        except Exception as exc:
            ids = ", ".join(c.chunk_id for c in chunks)
            self._report("db_write_failed", f"chunks {ids}: {exc}", recoverable=False)

    def _stop_rag(self) -> None:
        if not self._rag_active or self._rag is None:
            return
        self._rag_active = False
        assert self._rag_queue is not None and self._rag_thread is not None
        self._rag_queue.put(None)
        self._rag_thread.join()
        try:
            self._save_chunks(self._rag.flush_pending())
        except Exception as exc:
            self._report("rag_flush_failed", f"{type(exc).__name__}: {exc}", True)
        try:
            self._rag.stop()
        except Exception as exc:
            self._report("rag_stop_failed", f"{type(exc).__name__}: {exc}", True)

    def _answer(self, task: _QuestionTask) -> None:
        request = task.request
        try:
            with self._qa_lock:
                if request.session_id != self._session_id:
                    return
                store, session_dir, queue = task.store, self._session_dir, self._queue
            assert store is not None and session_dir is not None
            recent_window = self._strategy == MODE
            question_type = None if recent_window else classify(request.text)
            with self._qa_lock:
                if not store.add_question(request, question_type=question_type.value if question_type else None):
                    self._finish(task, _failed(task, "duplicate_question", "question ID already submitted"))
                    return
                task.registered = True
                task.settings = model_settings(self._llm)
                if task.done:
                    return
            if recent_window:
                if request.input_frame is not None or request.submit_frame is not None:
                    raise LLMError("unexpected_snapshots", "Recent-window expects periodic frames only")
                self._wait_for_ingest(task, queue)
                if task.done:
                    return
                assert isinstance(store, RecentWindowStore) and task.frame_window is not None
                try:
                    selection = store.prepare_question(request, task.frame_window)
                finally:
                    store.release_window(task.frame_window)
                    task.frame_window = None
            else:
                selection = select(
                    request, question_type, store, self.rag, max_frames=self._max_frames,
                    recent_window_ms=self._recent_window_ms,
                )
            bundle = build_prompt(
                request, selection, session_dir, recent_window=recent_window,
                **self._session_settings["prompt_style"],
            )
            with self._qa_lock:
                if task.done:
                    return
                self.last_selection = selection
                self.last_prompt = bundle
                task.rag_search_ms = selection.rag_search_ms
                if self._llm is None:
                    self._llm = OpenAIClient()
                llm = self._llm
                task.settings = model_settings(llm)

            def deliver(text: str) -> bool:
                with self._qa_lock:
                    if task.done:
                        return False
                    if not text:
                        return True
                    if task.first_latency is None:
                        task.first_latency = task.elapsed_ms()
                    index = len(task.parts)
                    task.parts.append(text)
                    self._emit(AnswerDelta(request.session_id, request.question_id, index, text))
                    return True

            for attempt in range(LLM_ATTEMPTS):
                tags = TagFilter()
                stream: LLMStream | None = None
                error_code = None
                failure = None
                with self._qa_lock:
                    if task.done:
                        return
                    task.bundle = bundle
                    task.attempts.append(capture_attempt(llm, None, None))
                try:
                    stream = llm.stream(bundle.request)
                    for text in stream:
                        if text and not deliver(tags.feed(text)):
                            error_code = "cancelled"
                            return
                    break
                except LLMError as exc:
                    error_code = exc.code
                    if not exc.transient or task.parts or attempt + 1 >= LLM_ATTEMPTS:
                        raise
                    failure = exc
                except Exception:
                    error_code = "internal_error"
                    raise
                finally:
                    with self._qa_lock:
                        task.usage = getattr(stream, "usage", None)
                        task.attempts[-1] = capture_attempt(llm, stream, error_code)
                    _close_quietly(stream)
                if self._stopping.wait(RETRY_DELAY_S):
                    raise failure
                if task.done:
                    return
                task.retries += 1
            if not deliver(tags.finish()):
                return
            result = AnswerResult(
                session_id=request.session_id,
                question_id=request.question_id,
                answer="".join(task.parts).rstrip(),
                context_tag=None if recent_window else _resolve_tag(tags.tag, selection.next_tag),
                used_frame_ids=bundle.frame_ids,
                used_segment_ids=bundle.segment_ids,
                first_response_latency_ms=task.first_latency,
                elapsed_ms=task.elapsed_ms(),
            )
            with self._qa_lock:
                if task.done:
                    return
                self.last_usage = task.usage
                self._record(task, result)
                self._finish(task, result)
        except LLMError as exc:
            self._finish(task, _failed(task, exc.code, str(exc)))
        except sqlite3.Error as exc:
            with self._qa_lock:
                if not task.done:
                    self._report("db_write_failed", f"question {request.question_id}: {exc}", True, request.question_id)
            self._finish(task, _failed(task, "db_write_failed", str(exc)))
        except Exception as exc:
            self._finish(task, _failed(task, "internal_error", f"{type(exc).__name__}: {exc}"))
        finally:
            if isinstance(task.store, RecentWindowStore) and task.frame_window is not None:
                task.store.release_window(task.frame_window)
            self._finish(task, None)
            if task.registered and task.terminal is not None and not isinstance(task.terminal, AnswerResult):
                self._record(task, task.terminal)
            with self._qa_lock:
                self._tasks.discard(task)

    def _record(self, task: _QuestionTask, event: AnswerEvent) -> None:
        if task.store is None or isinstance(event, AnswerDelta):
            return
        with self._qa_lock:
            store = self._store
            if task.recorded or store is None or task.request.session_id != store.session_id:
                return
            bundle = task.bundle
            attempts = list(task.attempts)
            evaluation = {
                "llm": task.settings, "attempts": attempts,
                "submitted_ns": task.request.submitted_ns,
                "api_cost_usd": total_cost(attempts),
                "pricing_source": PRICING_SOURCE, "pricing_date": PRICING_DATE,
                "used_frame_ids": bundle.frame_ids if bundle else (),
                "image_count": len(bundle.frame_ids) if bundle else None,
                "used_segment_ids": bundle.segment_ids if bundle else (),
                "transcript_start_ms": bundle.transcript_start_ms if bundle else None,
                "transcript_end_ms": bundle.transcript_end_ms if bundle else None,
                "used_qa_ids": bundle.qa_ids if bundle else (),
                "first_response_latency_ms": task.first_latency,
                "error_message": event.message if isinstance(event, AnswerFailed) else None,
            }
            if isinstance(event, AnswerFailed):
                evaluation["partial_answer"] = "".join(task.parts)
            try:
                task.store.add_answer(
                    event,
                    input_tokens=total_usage(attempts, "input_tokens"),
                    output_tokens=total_usage(attempts, "output_tokens"),
                    model=task.settings.get("model"),
                    strategy=self._strategy,
                    rag_search_ms=task.rag_search_ms,
                    retries=task.retries,
                    evaluation=evaluation,
                )
                task.recorded = True
            except Exception as exc:
                self._report("db_write_failed", f"answer {event.question_id}: {exc}", True, event.question_id)

    def _wait_for_ingest(self, task: _QuestionTask, queue: Queue) -> None:
        timeout = self._stop_timeout_s
        if self._wait_for_capture is not None and not self._wait_for_capture(timeout):
            raise LLMError("capture_unavailable", "periodic frame delivery did not complete")
        fence = threading.Event()
        if task.done or self._stopping.is_set():
            raise LLMError("stopping", "context_qa service is stopping")
        try:
            queue.put(fence, timeout=timeout)
        except Full as exc:
            raise LLMError("ingest_timeout", "ingest queue is full") from exc
        if not fence.wait(timeout):
            raise LLMError("ingest_timeout", "ingest did not reach the question boundary")

    def _finish(self, task: _QuestionTask, event: AnswerEvent | None) -> None:
        with self._qa_lock:
            if task.done:
                return
            if event is None:
                event = _failed(task, "internal_error", "answer worker ended without a result")
            task.done = True
            task.terminal = event
            if self._active is task:
                self._active = None
            self._emit(event)

    def _emit(self, event: AnswerEvent) -> None:
        if self._on_answer_event is None:
            return
        try:
            self._on_answer_event(event)
        except Exception as exc:
            self._report("callback_failed", f"{type(exc).__name__}: {exc}", True, event.question_id)

    def _ingest_loop(self) -> None:
        assert self._queue is not None
        while True:
            try:
                first = self._queue.get(timeout=self._poll_timeout_s)
            except Empty:
                if self._stopping.is_set():
                    return
                continue
            batch = [first]
            while len(batch) < self._batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except Empty:
                    break
            try:
                pending = []
                for item in batch:
                    if isinstance(item, threading.Event):
                        if pending:
                            self._write_batch(pending)
                            pending = []
                        item.set()
                    else:
                        pending.append(item)
                if pending:
                    self._write_batch(pending)
            finally:
                for _ in batch:
                    self._queue.task_done()

    def _write_batch(self, batch: list[IngestEvent]) -> None:
        assert self._store is not None
        try:
            result = self._store.add_events(batch)
        except Exception:
            pass
        else:
            if self._on_context_available is not None:
                self._on_context_available(tuple(batch))
            self._enqueue_rag(result.new_transcripts)
            return
        for event in batch:
            try:
                if self._store.add_event(event):
                    if self._on_context_available is not None:
                        self._on_context_available((event,))
                    if isinstance(event, TranscriptSegment):
                        self._enqueue_rag((event,))
            except Exception as exc:
                self._report(
                    "db_write_failed",
                    f"{type(event).__name__} {_event_id(event)}: {exc}",
                    recoverable=False,
                )

    def _enqueue_rag(self, segments: tuple[TranscriptSegment, ...]) -> None:
        if not self._rag_active or self._rag_queue is None:
            return
        for segment in segments:
            self._rag_queue.put(segment)

    def _report(
        self,
        code: str,
        message: str,
        recoverable: bool,
        question_id: str | None = None,
    ) -> None:
        if self._on_error is None:
            return
        try:
            self._on_error(
                ModuleError(
                    session_id=self._session_id,
                    module=ModuleName.CONTEXT_QA,
                    code=code,
                    message=message,
                    recoverable=recoverable,
                    question_id=question_id,
                )
            )
        except Exception:
            pass


def _close_quietly(stream: LLMStream | None) -> None:
    if stream is None:
        return
    try:
        stream.close()
    except Exception:
        pass


def _resolve_tag(tag: int | None, next_tag: int) -> int:
    if tag is None or tag < 1 or tag > next_tag:
        return next_tag
    return tag


def _failed(task: _QuestionTask, code: str, message: str) -> AnswerFailed:
    return AnswerFailed(
        session_id=task.request.session_id,
        question_id=task.request.question_id,
        code=code,
        message=message,
        elapsed_ms=task.elapsed_ms(),
    )


def _event_id(event: object) -> str:
    for name in ("segment_id", "capture_seq"):
        value = getattr(event, name, None)
        if value is not None:
            return f"{name}={value}"
    return repr(event)
