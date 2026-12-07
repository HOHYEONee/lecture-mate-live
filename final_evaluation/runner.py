"""Question coordination, staggered workers, and durable attempt telemetry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import logging
from threading import Thread
from time import monotonic_ns, sleep
from typing import TYPE_CHECKING

from context_qa.evaluation import PRICING_DATE, PRICING_SOURCE, STANDARD_PRICING, capture_attempt, total_cost, total_usage
from context_qa.llm import LLMError, Usage, is_transient, retry_after_seconds
from context_qa.store import QAPair
from context_qa.tagfilter import TagFilter

from .conditions import Prepared, prepare
from .dataset import Dataset, parse_lecture_time
from .snapshot import Snapshot, SnapshotJournal
from .storage import CONDITIONS, RunStore

if TYPE_CHECKING:
    from rag.index import FrozenRAGSearch

NS_PER_SECOND = 1_000_000_000
PREPROCESS_S = 5
MAX_AUTOMATIC_RETRIES = 2
log = logging.getLogger(__name__)


def rotation(index: int) -> tuple[str, ...]:
    shift = index % len(CONDITIONS)
    return CONDITIONS[shift:] + CONDITIONS[:shift]


def elapsed_ms(start: int | None, end: int | None) -> float | None:
    return None if start is None or end is None else (end - start) / 1_000_000


@dataclass
class ConditionTask:
    answer_id: str
    position: int
    scheduled_ns: int
    started_ns: int | None = None
    prepared: Prepared | None = None
    input_record: dict | None = None
    attempts: list[dict] = field(default_factory=list)
    pending: dict | None = None
    pending_flushed: bool = False
    saved: bool = False
    active_ns: int | None = None
    context_done_ns: int | None = None


@dataclass
class QuestionBatch:
    index: int
    submitted_ns: int
    session_ns: int
    cutoff_ns: int
    lecture_ms: int | None
    notes: str
    snapshot: Snapshot | None = None
    rag_search: FrozenRAGSearch | None = None
    tasks: dict[str, ConditionTask] = field(default_factory=dict)


class EvaluationRun:
    """One active question at a time. Individual conditions own their input and output."""

    def __init__(self, dataset: Dataset, resources, journal: SnapshotJournal, frame, audio, llm,
                 settings: dict, rag, notify, *, clock=monotonic_ns, wait=sleep) -> None:
        self.dataset = dataset
        self.resources = resources
        self.journal = journal
        self.frame, self.audio, self.llm, self.rag = frame, audio, llm, rag
        self.store = RunStore(resources.session_dir)
        self.settings = settings
        self.notify = notify
        self.clock, self.wait = clock, wait
        self.anchor_ns, self.anchor_utc = self.clock(), datetime.now(timezone.utc)
        self.index = 0
        self.batch: QuestionBatch | None = None
        self.snapshot: Snapshot | None = None
        self.rag_search: FrozenRAGSearch | None = None
        self.phase = "collecting"
        self.worker: Thread | None = None
        self.history: dict[str, list[QAPair]] = {"full": [], "recent_window": []}
        self._audit_offset = 0
        self.condition_results: dict[str, tuple[str, int | None]] = {}
        self.collection_failure: str | None = None
        self.store.create(dataset, {
            **settings, "wall_anchor_monotonic_ns": self.anchor_ns, "wall_anchor_utc": self.wall(self.anchor_ns),
            "pricing": {**STANDARD_PRICING, "source": PRICING_SOURCE, "date": PRICING_DATE},
        })

    @property
    def question(self):
        return self.dataset.questions[self.index]

    def wall(self, stamp: int | None) -> str | None:
        if stamp is None:
            return None
        return (self.anchor_utc + timedelta(microseconds=(stamp - self.anchor_ns) // 1000)).isoformat()

    def submit(self, lecture_time: str = "", notes: str = "", *, submitted_ns: int | None = None) -> None:
        if self.phase not in {"collecting", "follow_up"}:
            raise RuntimeError("현재 문항 처리를 마친 뒤 다음 질문을 전송할 수 있습니다.")
        lecture_ms = parse_lecture_time(lecture_time) if lecture_time.strip() else None
        follow_up = self.question.follow_up
        submitted = self.clock() if submitted_ns is None else submitted_ns
        self.phase = "preprocessing" if not follow_up else "running"
        if not follow_up:
            self.journal.pause_at(submitted)
            session_ns = self.resources.clock.pause_at(submitted)
            self.frame.stop_new_captures()
            if request_stop := getattr(self.audio, "request_collection_stop", None):
                request_stop()
        else:
            assert self.snapshot is not None
            session_ns = self.snapshot.session_ns
        self.batch = QuestionBatch(self.index, submitted, session_ns,
                                   submitted if follow_up else submitted + PREPROCESS_S * NS_PER_SECOND,
                                   lecture_ms, notes)
        self.condition_results.clear()
        self._start(self._run_batch, self.batch, follow_up)

    def retry(self, condition: str) -> None:
        batch = self.batch
        if self.phase != "failed" or batch is None or condition not in batch.tasks or batch.tasks[condition].saved:
            raise RuntimeError("실패한 조건만 다시 시도할 수 있습니다.")
        self.phase = "running"
        self._start(self._retry_condition, batch, condition)

    def _start(self, function, *args) -> None:
        self.worker = Thread(target=self._guard, args=(function, *args), name="final-evaluation", daemon=True)
        self.worker.start()

    def _guard(self, function, *args) -> None:
        try:
            function(*args)
        except Exception as exc:
            log.exception("Evaluation batch failed")
            self.phase = "interrupted"
            self.notify("fatal", "", f"{type(exc).__name__} · 평가를 중단했습니다. 저장된 결과는 열 수 있습니다.")

    def _sleep_until(self, deadline: int) -> None:
        while (remaining := deadline - self.clock()) > 0:
            self.wait(remaining / NS_PER_SECOND)

    def _capture_submit_frame(self) -> None:
        record = self.frame.capture_evaluation_submit()
        if record is None:
            raise RuntimeError("질문 제출 화면을 캡처하지 못했습니다.")
        self.resources.output_queue.put(record, timeout=0.2)

    def _run_batch(self, batch: QuestionBatch, follow_up: bool) -> None:
        question = self.dataset.questions[batch.index]
        order = rotation(batch.index)
        metadata = {
            "run_id": self.resources.session_id, "lecture_id": self.dataset.lecture_id,
            "dataset_version": self.dataset.version, **asdict(question),
            "actual_lecture_ms": batch.lecture_ms, "notes": batch.notes,
            "submitted_at": self.wall(batch.submitted_ns), "submitted_monotonic_ns": batch.submitted_ns,
            "session_time_ns": batch.session_ns, "preprocess_ms": 0 if follow_up else PREPROCESS_S * 1000,
            "conditions_order": order,
        }
        collectors = None
        try:
            if not follow_up:
                collectors = ThreadPoolExecutor(max_workers=2, thread_name_prefix="evaluation-tail")
                audio = collectors.submit(self.audio.pause)
                frame = collectors.submit(self._capture_submit_frame)
            self.store.save_submission(question.question_id, metadata)
            if not follow_up:
                self._sleep_until(batch.cutoff_ns)
                self.snapshot = self.journal.freeze(self.store.folder, batch.session_ns, batch.submitted_ns, batch.cutoff_ns)
            assert self.snapshot is not None
            batch.snapshot = self.snapshot
            manifest = self.snapshot.manifest()
            manifest["storage_metrics"] = self.snapshot.storage_metrics()
            manifest["reused"] = follow_up
            metadata["snapshot_frozen_at"] = self.wall(self.snapshot.frozen_ns)
            metadata["available_histories"] = {key: [asdict(pair) for pair in value] for key, value in self.history.items()}
            self._save_audit()
            ids = self.store.add_question(question.question_id, self.snapshot.snapshot_id, metadata, manifest, order)
            if not follow_up and self.snapshot.submit_frame is None:
                raise RuntimeError("전처리 마감까지 제출 화면을 확보하지 못했습니다.")
            if not follow_up and self.rag is not None:
                self.rag_search = self.rag.frozen_search_index(batch.snapshot.session_id, batch.snapshot.chunks)
            batch.rag_search = self.rag_search
            start = self.clock()
            interval = round(self.settings["launch_interval_s"] * NS_PER_SECOND)
            batch.tasks = {condition: ConditionTask(ids[condition], index, start + index * interval)
                           for index, condition in enumerate(order)}
            self.store.save_schedule([(self.wall(task.scheduled_ns), task.answer_id) for task in batch.tasks.values()])
            self.phase = "running"
            self.notify("running", "", "5개 조건 평가를 시작했습니다.")
            with ThreadPoolExecutor(max_workers=len(order), thread_name_prefix="evaluation-condition") as pool:
                futures = []
                next_slot = start
                for condition, task in batch.tasks.items():
                    self._sleep_until(max(next_slot, task.scheduled_ns))
                    futures.append(pool.submit(self._run_condition, batch, condition))
                    next_slot = self.clock() + interval
                for future in futures:
                    future.result()
            if collectors is not None:
                audio.result()
                frame.result()
        finally:
            if collectors is not None:
                collectors.shutdown()
        self._complete_batch(batch)

    def _retry_condition(self, batch: QuestionBatch, condition: str) -> None:
        self._run_condition(batch, condition)
        self._complete_batch(batch)

    def _save_audit(self) -> None:
        entries = self.journal.audit()
        self.store.save_availability(entries[self._audit_offset:])
        self._audit_offset = len(entries)

    def _complete_batch(self, batch: QuestionBatch) -> None:
        self._save_audit()
        if self.collection_failure:
            raise RuntimeError(self.collection_failure)
        qid = self.dataset.questions[batch.index].question_id
        if self.store.saved_count(qid) != len(CONDITIONS):
            self.phase = "failed"
            self.notify("incomplete", "", "실패한 조건을 다시 시도하거나 세션을 종료하세요.")
            return
        question = self.dataset.questions[batch.index]
        for condition, history in self.history.items():
            answer, tag = self.condition_results[condition]
            history.append(QAPair(batch.tasks[condition].answer_id, question.question, answer, tag,
                                  batch.session_ns // 1_000_000))
        if self.index + 1 == len(self.dataset.questions):
            self.phase = "complete"
            self.notify("complete", "", "전체 평가 완료 · Q01~Q15의 내부 답변 75개가 모두 저장되었습니다.")
            return
        self.index += 1
        if self.question.follow_up:
            self.phase = "follow_up"
            self.notify("next", "", "평가 완료 (5/5) · 강의를 재생하지 말고 다음 연속 질문을 전송하세요.")
        else:
            self.frame.pause()
            self.frame.prepare_resume()
            self.audio.prepare_resume()
            self.journal.resume()
            self.resources.clock.resume()
            self.audio.resume()
            self.frame.resume()
            self.phase = "collecting"
            self.notify("next", "", "평가 완료 (5/5) · 모든 테스트 결과가 저장되었습니다. 강의를 다시 재생해 주세요.")

    def finish(self, status: str, message: str | None = None) -> None:
        self._save_audit()
        try:
            self.journal.resume()
        except OSError:
            log.exception("Raw capture buffer could not be finalized")
            self.store.diagnostic({"error": "raw_window_finalize_failed"})
        self.store.finish(status, message)

    def _run_condition(self, batch: QuestionBatch, condition: str) -> None:
        task = batch.tasks[condition]
        now = self.clock()
        if task.started_ns is None:
            task.started_ns = now
        task.active_ns = now
        try:
            self.store.start_condition(task.answer_id, self.wall(task.started_ns))
            if task.pending is not None:
                self._flush_attempt(batch, condition)
                if task.saved:
                    return
            question = self.dataset.questions[batch.index]
            if task.prepared is None:
                self.notify("context", condition, "맥락 처리 중")
                task.prepared = prepare(condition, batch.snapshot, question.question_id, question.question,
                                        self.store.folder, self.settings, tuple(self.history.get(condition, ())),
                                        batch.rag_search)
                task.context_done_ns = self.clock()
            if task.input_record is None:
                task.input_record = task.prepared.record(self.store.folder)
            self.store.save_input(task.answer_id, task.input_record)
            backoff = 0.
            for attempt_index in range(MAX_AUTOMATIC_RETRIES + 1):
                if backoff:
                    self.notify("retrying", condition, f"{backoff:g}초 후 자동 재시도 ({attempt_index}/2)")
                    self._sleep_until(self.clock() + round(backoff * NS_PER_SECOND))
                failure = self._generate(batch, condition, backoff, attempt_index)
                if failure is None:
                    return
                if not failure.transient or attempt_index == MAX_AUTOMATIC_RETRIES:
                    self.notify("failed", condition, f"{failure.code} · 수동 재시도 가능")
                    return
                delay = failure.retry_after_s
                backoff = (2 ** attempt_index) if delay is None or not 0 <= delay < float("inf") else delay
        except Exception as exc:
            log.exception("Condition failed (%s)", condition)
            message = f"{type(exc).__name__} · 처리 또는 저장 오류"
            try:
                self.store.diagnostic({"answer_id": task.answer_id, "condition_id": condition, "error": message})
                if task.pending is None and not task.attempts:
                    self.store.save_result(task.answer_id, {
                        "answer_id": task.answer_id, "condition_id": condition, "answer": "",
                        "error_code": type(exc).__name__, "scheduled_at": self.wall(task.scheduled_ns),
                        "started_at": self.wall(task.started_ns),
                        "elapsed_from_first_start_ms": elapsed_ms(task.started_ns, self.clock()), "api_calls": 0,
                    }, status="failed")
            except Exception:
                log.exception("Evaluation diagnostic could not be stored")
            self.notify("failed", condition, message)

    def _generate(self, batch: QuestionBatch, condition: str, backoff: float, auto_retry: int) -> LLMError | None:
        task = batch.tasks[condition]
        request_ns = first_ns = None
        stream = failure = None
        tag_filter = TagFilter() if condition == "full" else None
        parts = []
        started = self.clock()
        attempt = {
            "state": "started", "attempt_no": len(task.attempts) + 1, "auto_retry_index": auto_retry,
            "backoff_s": backoff, "started_at": self.wall(started), "started_ns": started,
            "manual_or_initial_start_at": self.wall(task.active_ns),
        }
        self.store.save_attempt(task.answer_id, attempt["attempt_no"], attempt)

        def mark_request():
            nonlocal request_ns
            request_ns = self.clock()

        try:
            self.notify("generating", condition, "답변 생성 중")
            request = task.prepared.prompt.request
            if timed_stream := getattr(self.llm, "stream_timed", None):
                stream = timed_stream(request, mark_request)
            else:
                mark_request()
                stream = self.llm.stream(request)
            for chunk in stream:
                text = tag_filter.feed(chunk) if tag_filter is not None else chunk
                if text.strip() and first_ns is None:
                    first_ns = self.clock()
                    self.notify("first_text", condition, text[:200])
                parts.append(text)
            if tag_filter is not None:
                parts.append(tag_filter.finish())
            if not "".join(parts).strip():
                raise LLMError("llm_empty_answer", "첫 답변 텍스트를 받지 못했습니다.", True)
            if first_ns is None:
                first_ns = self.clock()
            ended = self.clock()
        except Exception as exc:
            ended = self.clock()
            failure = exc if isinstance(exc, LLMError) else LLMError(
                type(exc).__name__, "답변 생성 중 오류가 발생했습니다.", is_transient(exc), retry_after_seconds(exc)
            )
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    log.warning("Evaluation stream cleanup failed", exc_info=True)
        attempt.update(capture_attempt(self.llm, stream, failure.code if failure is not None else None))
        attempt["api_attempt"] = attempt["api_attempt"] and request_ns is not None
        attempt.update({
            "state": "failed" if failure is not None else "success",
            "requested_at": self.wall(request_ns), "request_ns": request_ns,
            "first_text_at": self.wall(first_ns), "first_text_ns": first_ns,
            "ended_at": self.wall(ended), "ended_ns": ended, "api_ms": elapsed_ms(request_ns, ended),
            "retry_after_s": (failure.retry_after_s if failure and failure.retry_after_s is not None
                              and 0 <= failure.retry_after_s < float("inf") else None),
            "error_message": str(failure) if isinstance(failure, LLMError) else None,
        })
        next_tag = task.prepared.selection.next_tag
        tag = None
        if tag_filter is not None:
            tag = tag_filter.tag if tag_filter.tag is not None and 1 <= tag_filter.tag <= next_tag else next_tag
        task.attempts.append(attempt)
        task.pending = {"attempt": attempt, "answer": "".join(parts), "tag": tag, "result": None}
        task.pending_flushed = False
        self._flush_attempt(batch, condition)
        return failure

    def _flush_attempt(self, batch: QuestionBatch, condition: str) -> None:
        task = batch.tasks[condition]
        pending = task.pending
        attempt = pending["attempt"]
        if not task.pending_flushed:
            self.store.save_attempt(task.answer_id, attempt["attempt_no"], attempt)
            task.pending_flushed = True
        success = attempt["state"] == "success"
        answer = pending["answer"] if success else ""
        if pending["result"] is None:
            calls = [item for item in task.attempts if item["api_attempt"]]
            first_request = task.attempts[0]["request_ns"]
            result = {
                "answer_id": task.answer_id, "condition_id": condition, "answer": answer,
                "context_tag": pending["tag"] if success else None, "error_code": attempt["error_code"],
                "scheduled_at": self.wall(task.scheduled_ns), "started_at": self.wall(task.started_ns),
                "context_started_at": self.wall(task.started_ns), "context_completed_at": self.wall(task.context_done_ns),
                "api_requested_at": attempt["requested_at"], "first_text_at": attempt["first_text_at"],
                "generated_at": attempt["ended_at"] if success else None,
                "planned_delay_ms": task.position * self.settings["launch_interval_s"] * 1000,
                "snapshot_to_schedule_ms": elapsed_ms(
                    batch.submitted_ns if self.dataset.questions[batch.index].follow_up else batch.snapshot.frozen_ns,
                    batch.tasks[next(iter(batch.tasks))].scheduled_ns,
                ),
                "scheduling_lag_ms": elapsed_ms(task.scheduled_ns, task.started_ns),
                "first_response_ms": elapsed_ms(task.started_ns, attempt["first_text_ns"]) if success else None,
                "total_response_ms": elapsed_ms(task.started_ns, attempt["ended_ns"]) if success else None,
                "elapsed_from_first_start_ms": elapsed_ms(task.started_ns, attempt["ended_ns"]),
                "context_ms": elapsed_ms(task.started_ns, first_request),
                "api_ms": attempt["api_ms"], "successful_request_first_text_ms": (
                    elapsed_ms(attempt["request_ns"], attempt["first_text_ns"]) if success else None),
                "successful_request_api_ms": attempt["api_ms"] if success else None,
                "preprocess_ms": 0 if self.dataset.questions[batch.index].follow_up else PREPROCESS_S * 1000,
                "preprocess_snapshot_delay_ms": elapsed_ms(batch.snapshot.cutoff_ns, batch.snapshot.frozen_ns)
                if not self.dataset.questions[batch.index].follow_up else None,
                "retry_ms": elapsed_ms(task.attempts[0]["ended_ns"], attempt["ended_ns"]),
                "automatic_backoff_ms": sum(item["backoff_s"] for item in task.attempts) * 1000,
                "attempts_count": len(task.attempts), "api_calls": len(calls),
                "usage": {key: total_usage(calls, key) for key in Usage.__dataclass_fields__},
                "api_cost_usd": total_cost(calls), "pricing_source": PRICING_SOURCE, "pricing_date": PRICING_DATE,
                "storage_metrics": batch.snapshot.storage_metrics().get(condition),
                "result_saved_at": None,
            }
            self.store.save_result(task.answer_id, result, status="persisted")
            result["result_saved_at"] = self.wall(self.clock())
            pending["result"] = result
        self.store.save_result(task.answer_id, pending["result"], status="saved" if success else "failed")
        task.pending = None
        if success:
            task.saved = True
            self.condition_results[condition] = (answer, pending["tag"])
            self.notify("saved", condition, "저장 완료")
