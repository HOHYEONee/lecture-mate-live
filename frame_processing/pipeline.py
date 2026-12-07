"""Session-local observations, independent of scheduling and event delivery."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from threading import Lock
from time import monotonic_ns, perf_counter
from typing import Callable, Protocol

import numpy as np

from interface_spec.contracts import (
    CaptureRegion, FrameDecision, FrameRecord, FrameSource, FrameType, SessionClockView,
)

from .capture import CaptureBackend, WindowMinimizedError, normalize_bgr
from .classification import FrameClassifier, UnrecoverableClassificationError
from .comparison import SSIMComparator, decide_periodic

log = logging.getLogger(__name__)
MAX_CONSECUTIVE_CLASSIFICATION_FAILURES = 3


class FrameStore(Protocol):
    def save(self, frame_id: str, bgr: np.ndarray) -> str: ...


class FrameProcessingError(RuntimeError):
    def __init__(self, code: str, message: str, timestamp_ms: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.timestamp_ms = timestamp_ms


@dataclass(frozen=True, slots=True)
class Observation:
    pixels: np.ndarray
    timestamp_ms: int
    seq: int
    timestamp_ns: int | None = None
    acquired_ns: int | None = None


class FrameCapture:
    """Common acquisition, validation and JPEG storage for a session."""
    def __init__(self, session_id: str, region: CaptureRegion, clock: SessionClockView,
                 backend: CaptureBackend, store: FrameStore) -> None:
        self.session_id = session_id
        self.region = region
        self.clock = clock
        self.backend = backend
        self.store = store
        self._acquisition = Lock()
        self._periodic = Lock()
        self._seq = 0

    def set_region(self, region: CaptureRegion) -> None:
        with self._periodic, self._acquisition:
            self.region = region

    def _acquire(self, *, precise: bool = False) -> Observation:
        with self._acquisition:
            timestamp = None
            try:
                raw = self.backend.grab(self.region)
                acquired_ns = monotonic_ns() if precise else None
                read_ns = getattr(self.clock, "now_ns", None) if precise else None
                timestamp_ns = read_ns() if read_ns is not None else None
                timestamp = self.clock.now_ms() if timestamp_ns is None else timestamp_ns // 1_000_000
                self._seq += 1
                pixels = normalize_bgr(raw)
                if (not getattr(self.backend, "dynamic_dimensions", False)
                        and pixels.shape[:2] != (self.region.height, self.region.width)):
                    raise ValueError("backend image size differs from CaptureRegion")
                return Observation(pixels, timestamp, self._seq, timestamp_ns, acquired_ns)
            except WindowMinimizedError:
                raise
            except Exception as exc:
                raise FrameProcessingError("CAPTURE_FAILED", str(exc), timestamp) from exc

    def _save(self, observation: Observation) -> tuple[str, str]:
        frame_id = f"f{observation.timestamp_ms}_{observation.seq:06d}"
        try:
            path = self.store.save(frame_id, observation.pixels)
        except Exception as exc:
            raise FrameProcessingError("SAVE_FAILED", str(exc), observation.timestamp_ms) from exc
        return frame_id, path


class FramePipeline(FrameCapture):
    """One periodic producer plus concurrent question snapshots."""

    def __init__(self, session_id: str, region: CaptureRegion, clock: SessionClockView,
                 backend: CaptureBackend, store: FrameStore, comparator: SSIMComparator,
                 classifier: FrameClassifier,
                 on_observation: Callable[[Observation], bool] | None = None) -> None:
        super().__init__(session_id, region, clock, backend, store)
        self.comparator = comparator
        self.classifier = classifier
        self.on_observation = on_observation
        self._classification_failures = 0
        self._previous: np.ndarray | None = None
        self._representative: np.ndarray | None = None
        self._record: FrameRecord | None = None

    def set_region(self, region: CaptureRegion) -> None:
        with self._periodic, self._acquisition:
            self.region = region
            self._previous = self._representative = self._record = None

    def periodic(self) -> FrameRecord | None:
        with self._periodic:
            started = perf_counter()
            observation = self._acquire(precise=self.on_observation is not None)
            if self.on_observation is not None and not self.on_observation(observation):
                return None
            acquired = perf_counter()
            try:
                current = self.comparator.prepare(observation.pixels)
                if self._previous is None or current.shape != self._previous.shape:
                    decision = FrameDecision.NEW_GROUP
                else:
                    s_pc = self.comparator.score(self._previous, current)
                    if s_pc < self.comparator.threshold:
                        # P/C alone establishes a new group, including Case 4.
                        decision = FrameDecision.NEW_GROUP
                    else:
                        decision = decide_periodic(
                            s_pc,
                            self.comparator.score(self._representative, current),
                            self.comparator.threshold,
                            representative_threshold=self.comparator.representative_threshold,
                        )
            except Exception as exc:
                raise FrameProcessingError("COMPARE_FAILED", str(exc), observation.timestamp_ms) from exc
            compared = perf_counter()
            if decision == FrameDecision.REUSED:
                prior = self._record
                frame_id, path, frame_type, group_id = (
                    prior.frame_id, prior.image_path, prior.frame_type, prior.group_id,
                )
                classified = saved = perf_counter()
            else:
                try:
                    frame_type = FrameType(self.classifier.classify(observation.pixels))
                except UnrecoverableClassificationError as exc:
                    raise FrameProcessingError("PROCESSING_FAILED", f"Unrecoverable frame classification error: {exc}",
                                               observation.timestamp_ms) from exc
                except Exception as exc:
                    self._classification_failures += 1
                    if self._classification_failures >= MAX_CONSECUTIVE_CLASSIFICATION_FAILURES:
                        raise FrameProcessingError("PROCESSING_FAILED", f"Repeated frame classification failure: {exc}",
                                                   observation.timestamp_ms) from exc
                    log.warning("frame classification failed; using Unknown", exc_info=True)
                    frame_type = FrameType.UNKNOWN
                else:
                    self._classification_failures = 0
                classified = perf_counter()
                frame_id, path = self._save(observation)
                saved = perf_counter()
                group_id = (f"g{observation.timestamp_ms}_{observation.seq:06d}"
                            if decision == FrameDecision.NEW_GROUP else self._record.group_id)
            record = FrameRecord(
                self.session_id, frame_id, observation.seq, observation.timestamp_ms,
                path, frame_type, FrameSource.PERIODIC, group_id, decision,
                timestamp_ns=observation.timestamp_ns,
            )
            # Only commit P/R after a successful save and a validated Record.
            self._previous = current
            if decision != FrameDecision.REUSED:
                self._representative = current
                self._record = record
            log.debug("seq=%d capture=%.2f compare=%.2f classify=%.2f save=%.2f total=%.2f ms",
                      observation.seq, (acquired-started)*1000, (compared-acquired)*1000,
                      (classified-compared)*1000, (saved-classified)*1000, (saved-started)*1000)
            return record

    def snapshot(self, source: FrameSource) -> FrameRecord:
        if source not in (FrameSource.QUESTION_START, FrameSource.QUESTION_SUBMIT):
            raise ValueError("capture_now accepts only QUESTION_START or QUESTION_SUBMIT")
        observation = self._acquire()
        frame_id, path = self._save(observation)
        return FrameRecord(
            self.session_id, frame_id, observation.seq, observation.timestamp_ms,
            path, FrameType.UNKNOWN, source, None, FrameDecision.QUESTION_SNAPSHOT,
        )
