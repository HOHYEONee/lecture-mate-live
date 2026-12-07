"""FrameProcessorAPI implementation with a periodic worker and bounded delivery."""

from __future__ import annotations

import logging
from math import isfinite
from queue import Full, Queue
from threading import Condition, Thread, current_thread, local
from time import monotonic, perf_counter
from collections.abc import Callable

from interface_spec.contracts import (
    CaptureRegion, ErrorCallback, FrameProcessorAPI, FrameRecord, FrameSource,
    IngestEvent, ModuleError, ModuleName, SessionClockView,
)

from .capture import CaptureBackend, MSSCapture, WindowMinimizedError
from .classification import (
    FrameClassifier, PlusLClassifier, SERVICE_LAYOUT_MODEL, UnrecoverableClassificationError,
)
from .comparison import DEFAULT_GROUP_THRESHOLD, DEFAULT_REPRESENTATIVE_THRESHOLD, SSIMComparator
from .pipeline import FramePipeline, FrameProcessingError, Observation
from .recent_window import RecentWindowCapture
from .storage import JPEGFrameStore

log = logging.getLogger(__name__)


class FrameProcessor(FrameProcessorAPI):
    """Default 1FPS; lifecycle methods run on an app control/background thread.

    Group and representative SSIM thresholds default to the service settings.
    Passing ssim_threshold explicitly uses the same threshold for both comparisons.
    A saturated queue retains one pending Record and halts new captures. After
    the consumer catches up, prepare_resume() retries it before resume(). stop()
    also retries, and raises rather than claiming success if still undelivered.
    """

    def __init__(self, *, ssim_threshold: float | None = None,
                 group_threshold: float | None = None, representative_threshold: float | None = None,
                 backend: CaptureBackend | None = None,
                 classifier_factory: Callable[[], FrameClassifier] | None = None,
                 interval_s: float = 1.0,
                 queue_timeout_s: float = .2, comparison_max_side: int | None = 960,
                 jpeg_quality: int = 90, store_every_frame: bool = False,
                 on_observation: Callable[[Observation], bool] | None = None) -> None:
        if not isfinite(interval_s) or interval_s <= 0:
            raise ValueError("interval_s must be finite and positive")
        if not isfinite(queue_timeout_s) or queue_timeout_s < 0:
            raise ValueError("queue_timeout_s must be finite and non-negative")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in [1, 100]")
        self._store_every_frame = store_every_frame
        self._on_observation = on_observation
        if store_every_frame:
            self._comparator = None
        elif ssim_threshold is not None:
            if group_threshold is not None or representative_threshold is not None:
                raise ValueError("use ssim_threshold alone or configure group and representative thresholds")
            self._comparator = SSIMComparator(ssim_threshold, comparison_max_side)
        else:
            group = DEFAULT_GROUP_THRESHOLD if group_threshold is None else group_threshold
            representative = (DEFAULT_REPRESENTATIVE_THRESHOLD if representative_threshold is None
                              else representative_threshold)
            self._comparator = SSIMComparator(group, comparison_max_side, representative_threshold=representative)
        self._backend = backend if backend is not None else MSSCapture()
        self._classifier_factory = classifier_factory or PlusLClassifier
        self._classifier: FrameClassifier | None = None
        self._warmed_size: tuple[int, int] | None = None
        self._gpu_fault: UnrecoverableClassificationError | None = None
        self._interval = interval_s
        self._queue_timeout = queue_timeout_s
        self._jpeg_quality = jpeg_quality
        self._cv = Condition()
        self._region: CaptureRegion | None = None
        self._pipeline: FramePipeline | RecentWindowCapture | None = None
        self._thread: Thread | None = None
        self._queue: Queue[IngestEvent] | None = None
        self._on_error: ErrorCallback | None = None
        self._running = False
        self._closing = False
        self._periodic_busy = False
        self._snapshots = 0
        self._prepared = False
        self._fault: FrameProcessingError | None = None
        self._pending: FrameRecord | None = None
        self._next_due = 0.0
        self._report_context = local()

    @property
    def capture_settings(self) -> dict:
        settings = {"interval_s": self._interval, "jpeg_quality": self._jpeg_quality, "format": "jpeg",
                    "backend": type(self._backend).__name__, "store_every_frame": self._store_every_frame,
                    "window_capture": bool(getattr(self._backend, "dynamic_dimensions", False))}
        if self._comparator is not None:
            settings.update(ssim_group_threshold=self._comparator.threshold,
                            ssim_representative_threshold=self._comparator.representative_threshold,
                            ssim_max_side=self._comparator.max_side)
        if self._classifier is not None:
            settings["classifier"] = getattr(self._classifier, "runtime_settings", None)
        return settings

    def wait_for_periodic_delivery(self, timeout: float) -> bool:
        """Let an in-flight capture finish saving and publishing before selection."""
        with self._cv:
            return self._cv.wait_for(lambda: not self._periodic_busy, timeout) and self._fault is None

    @property
    def pending_record(self) -> FrameRecord | None:
        """Read-only diagnostic; never publish this manually (retry via lifecycle)."""
        with self._cv:
            return self._pending

    def set_region(self, region: CaptureRegion) -> None:
        with self._cv:
            if self._running or self._closing or self._periodic_busy or self._snapshots:
                raise RuntimeError("pause and drain captures before changing region")
            self._region = region
            if self._pipeline is not None:
                self._pipeline.set_region(region)
            self._prepared = False

    def start(self, session_id: str, session_dir: str, clock: SessionClockView,
              output_queue: Queue[IngestEvent], on_error: ErrorCallback) -> None:
        try:
            with self._cv:
                if self._pipeline is not None or (self._thread is not None and self._thread.is_alive()):
                    raise RuntimeError("stop the active frame session before start")
                if self._region is None:
                    raise RuntimeError("set_region must be called before start")
                if not session_id.strip():
                    raise ValueError("session_id must not be empty")
                store = JPEGFrameStore(session_dir, self._jpeg_quality)
                if any(store.frames_dir.iterdir()):
                    raise ValueError("start requires a fresh session; use pause/resume for the current session")
                if self._store_every_frame:
                    self._pipeline = RecentWindowCapture(session_id, self._region, clock, self._backend, store)
                else:
                    try:
                        self.prepare_model(self._region)
                    except Exception as exc:
                        raise FrameProcessingError("PROCESSING_FAILED",
                                                   f"frame classifier initialization failed: {exc}") from exc
                    self._pipeline = FramePipeline(session_id, self._region, clock, self._backend,
                                                   store, self._comparator, self._classifier,
                                                   self._on_observation)
                self._queue, self._on_error = output_queue, on_error
                self._running, self._closing, self._prepared = True, False, False
                self._fault = self._pending = None
                self._next_due = monotonic()
                self._thread = Thread(target=self._worker, name=f"frame-{session_id}", daemon=True)
                self._thread.start()
        except FrameProcessingError as error:
            self._report(error, session_id, on_error)
            raise

    @property
    def gpu_failed(self) -> bool:
        return self._gpu_fault is not None

    def release_model(self) -> None:
        with self._cv:
            if self._pipeline is not None:
                raise RuntimeError("stop the frame session before releasing its model")
            classifier, self._classifier = self._classifier, None
            self._warmed_size = None
        close = getattr(classifier, "close", None)
        if close is not None:
            close()

    def prepare_model(self, region: CaptureRegion | None = None) -> None:
        with self._cv:
            if self._pipeline is not None:
                raise RuntimeError("stop the frame session before preparing its model")
            if self._gpu_fault is not None:
                raise RuntimeError("Frame GPU context failed. Restart the application.") from self._gpu_fault
            if self._store_every_frame:
                return
            classifier = self._classifier
            if classifier is None:
                started = perf_counter()
                try:
                    classifier = self._classifier_factory()
                    self._classifier = classifier
                    prepare = getattr(classifier, "prepare", None)
                    if callable(prepare):
                        prepare()
                except UnrecoverableClassificationError as exc:
                    self._gpu_fault = exc
                    raise RuntimeError("Frame GPU context failed. Restart the application.") from exc
                except Exception:
                    self.release_model()
                    raise
                log.info("frame classifier_load_ms=%.1f", (perf_counter() - started) * 1000)
            warm_up = getattr(classifier, "warm_up", None)
            if region is not None and callable(warm_up):
                size = (region.width, region.height)
                if size != self._warmed_size:
                    started = perf_counter()
                    try:
                        warm_up(*size)
                    except UnrecoverableClassificationError as exc:
                        self._gpu_fault = exc
                        raise RuntimeError("Frame GPU context failed. Restart the application.") from exc
                    log.info("frame classifier_warmup_ms=%.1f", (perf_counter() - started) * 1000)
                    self._warmed_size = size
            self._classifier = classifier

    def stop_new_captures(self) -> None:
        with self._cv:
            self._running = self._prepared = False
            self._cv.notify_all()

    def pause(self) -> None:
        with self._cv:
            if self._pipeline is None:
                return
            self.stop_new_captures()
            while self._periodic_busy or self._snapshots:
                self._cv.wait()

    def prepare_resume(self) -> None:
        error = None
        with self._cv:
            self._require_paused()
            session_id, callback = self._pipeline.session_id, self._on_error
            if self._fault is not None and self._fault.code != "QUEUE_FULL":
                raise RuntimeError("fatal frame error; stop and begin a fresh session")
            if self._pending is not None:
                try:
                    self._queue.put(self._pending, timeout=self._queue_timeout)
                except Full:
                    error = FrameProcessingError("QUEUE_FULL", "pending frame is still undelivered",
                                                 self._pending.timestamp_ms)
                else:
                    self._pending = None
            if error is None:
                self._fault = None
                self._prepared = True
        if error is not None:
            self._report(error, session_id, callback)
            raise error

    def resume(self) -> None:
        with self._cv:
            if self._running:
                return
            self._require_paused()
            if not self._prepared or self._fault is not None:
                raise RuntimeError("prepare_resume must succeed before resume")
            self._running, self._prepared = True, False
            self._next_due = monotonic()
            self._cv.notify_all()

    def stop(self) -> None:
        with self._cv:
            if self._pipeline is None:
                return
            pipeline = self._pipeline
            callback = self._on_error
            self._running, self._closing, self._prepared = False, True, False
            self._cv.notify_all()
            while self._periodic_busy or self._snapshots:
                self._cv.wait()
            worker = self._thread
        if worker is not None and worker is not current_thread():
            worker.join()
        error = None
        with self._cv:
            # A second concurrent stop may already have completed; never clear
            # a newly started session after joining the old session's worker.
            if self._pipeline is not pipeline:
                return
            if self._pending is not None:
                try:
                    self._queue.put(self._pending, timeout=self._queue_timeout)
                except Full:
                    error = FrameProcessingError("QUEUE_FULL", "stop blocked by undelivered frame; drain queue and retry stop",
                                                 self._pending.timestamp_ms)
                else:
                    self._pending = None
            if error is None:
                self._pipeline = None
                self._fault = None
                # A callback can call stop on its own worker. Let that worker
                # observe closing and exit on its next loop instead of waiting.
                self._closing = worker is current_thread()
        if error is not None:
            self._report(error, pipeline.session_id, callback)
            raise error

    def capture_now(self, source: FrameSource) -> FrameRecord | None:
        return self._capture_now(source)

    def capture_evaluation_submit(self) -> FrameRecord | None:
        return self._capture_now(FrameSource.QUESTION_SUBMIT, allow_paused=True)

    def _capture_now(self, source: FrameSource, *, allow_paused: bool = False) -> FrameRecord | None:
        if self._store_every_frame:
            raise RuntimeError("this capture strategy uses periodic frames only")
        if source not in (FrameSource.QUESTION_START, FrameSource.QUESTION_SUBMIT):
            raise ValueError("capture_now accepts only QUESTION_START or QUESTION_SUBMIT")
        with self._cv:
            if (self._pipeline is None or (not self._running and not allow_paused)
                    or self._closing or self._fault is not None):
                raise RuntimeError("question capture requires a running frame session")
            pipeline = self._pipeline
            callback = self._on_error
            self._snapshots += 1
        error = None
        try:
            record = pipeline.snapshot(source)
        except WindowMinimizedError:
            return None
        except FrameProcessingError as exc:
            error = exc
        except Exception as exc:
            error = FrameProcessingError("SNAPSHOT_FAILED", str(exc))
        finally:
            with self._cv:
                if error is not None:
                    self._set_fault(error)
                self._snapshots -= 1
                self._cv.notify_all()
        if error is not None:
            self._report(error, pipeline.session_id, callback)
            raise error
        return record

    def _require_paused(self) -> None:
        if (self._pipeline is None or self._running or self._closing
                or self._periodic_busy or self._snapshots):
            raise RuntimeError("a drained, paused frame session is required")

    def _set_fault(self, error: FrameProcessingError) -> None:
        # Called under the Condition; fatal faults dominate a queue saturation.
        if self._fault is None or self._fault.code == "QUEUE_FULL":
            self._fault = error
        if error.code == "PROCESSING_FAILED":
            self._classifier = None
            self._warmed_size = None
        self._running = self._prepared = False

    def _report(self, error: FrameProcessingError, session_id: str,
                callback: ErrorCallback | None) -> None:
        if callback is not None:
            if getattr(self._report_context, "active", False):
                log.error("reentrant frame error callback suppressed: %s", error.code)
                return
            try:
                self._report_context.active = True
                callback(ModuleError(session_id, ModuleName.FRAME, error.code, str(error),
                                     error.code in {"QUEUE_FULL", "CAPTURE_WAITING", "CAPTURE_RESUMED"},
                                     error.timestamp_ms))
            except Exception:
                log.exception("frame error callback failed")
            finally:
                self._report_context.active = False

    def _worker(self) -> None:
        first_frame = True
        was_minimized = False
        while True:
            with self._cv:
                while not self._closing and not self._running:
                    self._cv.wait()
                if self._closing:
                    return
                delay = self._next_due - monotonic()
                if delay > 0:
                    self._cv.wait(delay)
                    continue
                self._periodic_busy = True
                pipeline = self._pipeline
                callback = self._on_error
            error = None
            minimized = False
            capture_status = None
            try:
                record = pipeline.periodic()
                if record is None:
                    continue
                if was_minimized:
                    capture_status = FrameProcessingError("CAPTURE_RESUMED", "대상 창의 화면 수집을 재개했습니다.")
                if first_frame:
                    log.info("recording session=%s first_frame_saved_perf_s=%.6f first_frame_session_ms=%d",
                             pipeline.session_id, perf_counter(), record.timestamp_ms)
                    first_frame = False
                try:
                    self._queue.put(record, timeout=self._queue_timeout)
                except Full:
                    with self._cv:
                        self._pending = record
                    error = FrameProcessingError("QUEUE_FULL", "ingest queue full; capture halted with one pending frame",
                                                 record.timestamp_ms)
            except WindowMinimizedError as exc:
                minimized = True
                if not was_minimized:
                    capture_status = FrameProcessingError("CAPTURE_WAITING", str(exc))
            except FrameProcessingError as exc:
                error = exc
            except Exception as exc:
                error = FrameProcessingError("PROCESSING_FAILED", str(exc))
            finally:
                with self._cv:
                    if error is not None:
                        if isinstance(error.__cause__, UnrecoverableClassificationError):
                            self._gpu_fault = error.__cause__
                            self._classifier = None
                        self._set_fault(error)
                    self._periodic_busy = False
                    self._next_due += self._interval
                    # Skip missed wall-clock slots rather than burst-capturing.
                    if self._next_due <= monotonic():
                        self._next_due = monotonic() + self._interval
                    if minimized:
                        self._next_due = max(self._next_due, monotonic() + 0.25)
                    self._cv.notify_all()
            was_minimized = minimized
            if capture_status is not None:
                self._report(capture_status, pipeline.session_id, callback)
            if error is not None:
                self._report(error, pipeline.session_id, callback)
