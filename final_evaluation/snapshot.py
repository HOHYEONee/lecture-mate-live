"""Freeze evidence by its publication time as well as its session timestamp."""

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
from threading import Lock
from time import monotonic_ns
from uuid import uuid4

from context_qa.recent_window import FRAME_WINDOW_MS
from context_qa.store import QAPair, StoredFrame
from frame_processing.storage import JPEGFrameStore
from interface_spec.contracts import (
    FrameDecision, FrameRecord, FrameSource, RAGChunkRecord, TranscriptSegment,
)
from interface_spec.recent_window import RETAINED_FRAME_LIMIT

RAW_RETENTION = RETAINED_FRAME_LIMIT


def stored(frame: FrameRecord) -> StoredFrame:
    return StoredFrame(frame.frame_id, frame.image_path, frame.frame_type, frame.source,
                       frame.decision, frame.group_id, frame.capture_seq, frame.timestamp_ms, frame.timestamp_ns)


def frame_ns(frame: StoredFrame) -> int:
    return frame.first_timestamp_ns if frame.first_timestamp_ns is not None else frame.first_timestamp_ms * 1_000_000


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    session_id: str
    session_ns: int
    submitted_ns: int
    cutoff_ns: int
    frozen_ns: int
    submit_frame: FrameRecord | None
    frames: tuple[StoredFrame, ...]
    raw: tuple[StoredFrame, ...]
    transcripts: tuple[TranscriptSegment, ...]
    chunks: tuple[RAGChunkRecord, ...]
    included: tuple[tuple[str, str, int], ...]
    capture_count: int
    full_bytes: int
    raw_retained_count: int
    raw_buffer_bytes: int
    raw_write_count: int
    raw_written_bytes: int
    archive_bytes: int
    submit_image_bytes: int

    def manifest(self) -> dict:
        data = asdict(self)
        data["included"] = [{"kind": kind, "id": item_id, "available_ns": stamp}
                            for kind, item_id, stamp in self.included]
        return data

    def view(self, *, frames=False, transcripts=False, history=()):
        return SnapshotView(self.session_id, self.frames if frames else (),
                            self.transcripts if transcripts else (), history)

    def storage_metrics(self) -> dict:
        def policy(name, captured, saved, size, **details):
            return {"policy": name, "captured_count": captured, "stored_count": saved, "bytes": size,
                    "storage_reduction": (captured - saved) / captured if captured else None, **details}

        return {
            "full": policy("SSIM representatives", self.capture_count, len(self.frames), self.full_bytes),
            "a": policy("no condition-specific frame store", 0, 0, 0),
            "b": policy("no condition-specific frame store", 0, 0, 0),
            "recent_window": policy("30 periodic JPEG FIFO", self.capture_count, self.raw_retained_count, self.raw_buffer_bytes,
                                    storage_medium="disk", cumulative_write_count=self.raw_write_count,
                                    cumulative_written_bytes=self.raw_written_bytes),
            "c": policy("shared 30 periodic JPEG FIFO", self.capture_count, self.raw_retained_count, self.raw_buffer_bytes,
                        storage_medium="disk", cumulative_write_count=self.raw_write_count,
                        cumulative_written_bytes=self.raw_written_bytes, shared_with="recent_window"),
            "physical_shared": {"full_periodic_jpeg_bytes": self.full_bytes,
                                "raw_recent_buffer_bytes_at_cutoff": self.raw_buffer_bytes,
                                "raw_snapshot_archive_bytes": self.archive_bytes,
                                "question_jpeg_bytes": self.submit_image_bytes},
        }


@dataclass(frozen=True)
class SnapshotView:
    """The normal selectors' read interface backed only by immutable tuples."""

    session_id: str
    frames: tuple[StoredFrame, ...]
    transcripts: tuple[TranscriptSegment, ...]
    history: tuple[QAPair, ...]

    def representative_frames_between(self, since_ms, until_ms, limit=None, *, window_ns=None):
        frames = tuple(f for f in self.frames if f.first_timestamp_ms <= until_ms
                       and (since_ms is None or f.first_timestamp_ms > since_ms)
                       and (window_ns is None or window_ns[0] <= frame_ns(f) <= window_ns[1]))
        return frames if limit is None else frames[max(0, len(frames) - limit):]

    def recent_representative_frames(self, until_ms, limit=8):
        return self.representative_frames_between(None, until_ms, limit)

    def transcripts_between(self, since_ms, until_ms, *, cutoff_source_audio=False):
        return tuple(s for s in self.transcripts if s.end_ms <= until_ms
                     and (since_ms is None or s.end_ms > since_ms)
                     and (not cutoff_source_audio or (s.source_audio_end_ms or s.end_ms) <= until_ms))

    def transcripts_from_future_audio(self, ids, until_ms):
        wanted = set(ids)
        return {s.segment_id for s in self.transcripts
                if s.segment_id in wanted and s.source_audio_end_ms is not None and s.source_audio_end_ms > until_ms}

    def recent_qa(self, limit=5, until_ms=None, *, include_boundary=False):
        # The history is already bounded to earlier, saved questions in execution order.
        # Consecutive questions share a session timestamp, so apply an inclusive bound.
        eligible = tuple(p for p in self.history if until_ms is None or p.submitted_ms <= until_ms)
        return eligible[max(0, len(eligible) - limit):]

    def qa_by_tags(self, tags, until_ms=None, limit=20):
        return tuple(p for p in self.recent_qa(len(self.history), until_ms)
                     if p.context_tag in tags)[-limit:]

    def max_context_tag(self, until_ms=None):
        return max((p.context_tag or 0 for p in self.recent_qa(len(self.history), until_ms)), default=0)


class SnapshotJournal:
    def __init__(self, *, clock=monotonic_ns) -> None:
        self.clock = clock
        self._lock = Lock()
        self._entries = []
        self._raw = deque()
        self._acquisitions = {}
        self._raw_sizes = {}
        self._send_ns = None
        self._encoder = None
        self._archive_bytes = 0
        self._last_size = {}

    def pause_at(self, submitted_ns: int) -> None:
        with self._lock:
            self._send_ns = submitted_ns

    def resume(self) -> None:
        with self._lock:
            self._send_ns = None
            while len(self._raw) > RAW_RETENTION:
                self._prune_raw()
            for index, (stamp, frame, path, size) in enumerate(self._raw):
                if path.suffix == ".pending":
                    target = path.with_name(f"{frame.frame_id}.jpg")
                    path.replace(target)
                    self._raw[index] = (stamp, frame, target, size)

    def _prune_raw(self) -> None:
        _, _, path, _ = self._raw[0]
        path.unlink()
        self._raw.popleft()

    def observe(self, folder: Path, observation) -> bool:
        with self._lock:
            if self._send_ns is not None and observation.acquired_ns > self._send_ns:
                return False
            self._acquisitions[observation.seq] = (observation.acquired_ns, observation.timestamp_ns)
        if self._encoder is None:
            self._encoder = JPEGFrameStore(folder)
        payload = self._encoder.encode(observation.pixels)
        frame_id = f"raw{observation.timestamp_ms}_{observation.seq:06d}"
        frame = StoredFrame(frame_id, f"raw_evidence/{frame_id}.jpg", None, FrameSource.PERIODIC,
                            FrameDecision.PERIODIC_SAVE, None, observation.seq,
                            observation.timestamp_ms, observation.timestamp_ns)
        raw_window = folder / "raw_window"
        raw_window.mkdir(exist_ok=True)
        path = raw_window / f".{frame_id}.pending"
        try:
            with path.open("xb") as handle:
                if handle.write(payload) != len(payload):
                    raise OSError("원본 JPEG가 완전히 저장되지 않았습니다.")
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        with self._lock:
            if self._send_ns is None:
                if len(self._raw) >= RAW_RETENTION:
                    self._prune_raw()
                target = raw_window / f"{frame_id}.jpg"
                path.replace(target)
                path = target
            stamp = self.clock()
            self._raw_sizes[observation.seq] = len(payload)
            self._entries.append(("raw", frame.frame_id, stamp, frame))
            self._raw.append((stamp, frame, path, len(payload)))
        return True

    def publish(self, records: tuple) -> None:
        with self._lock:
            stamp = self.clock()
            for record in records:
                if isinstance(record, TranscriptSegment):
                    self._entries.append(("transcript", record.segment_id, stamp, record))
                elif isinstance(record, RAGChunkRecord):
                    self._entries.append(("rag_chunk", record.chunk_id, stamp, record))
                elif isinstance(record, FrameRecord):
                    key = "frame_observation" if record.source == FrameSource.PERIODIC else "submit_frame"
                    identifier = str(record.capture_seq) if key == "frame_observation" else record.frame_id
                    self._entries.append((key, identifier, stamp, record))

    def freeze(self, folder: Path, session_ns: int, submitted_ns: int, cutoff_ns: int) -> Snapshot:
        with self._lock:
            frozen = self.clock()
            if frozen < cutoff_ns:
                raise RuntimeError("전처리 마감 전에 스냅샷을 고정할 수 없습니다.")
            entries = tuple(self._entries)
            acquired = {seq for seq, (wall, session) in self._acquisitions.items()
                        if wall <= submitted_ns and session <= session_ns}
            retained = tuple((frame, path, size) for stamp, frame, path, size in self._raw
                             if stamp <= cutoff_ns and frame.first_capture_seq in acquired)[-RAW_RETENTION:]
            raw = tuple((frame, path, size) for frame, path, size in retained
                        if session_ns - FRAME_WINDOW_MS * 1_000_000 <= frame_ns(frame) <= session_ns)
            raw_writes = tuple(self._raw_sizes[record.first_capture_seq] for kind, _, stamp, record in entries
                               if kind == "raw" and stamp <= cutoff_ns and record.first_capture_seq in acquired)
        session_ms = session_ns // 1_000_000
        transcripts, chunk_rows, representatives = {}, [], {}
        included = []
        raw_ids = {frame.frame_id for frame, _, _ in raw}
        submit_frame = None
        submit_frames = []
        for kind, item_id, stamp, record in entries:
            if stamp > cutoff_ns:
                continue
            if kind == "transcript" and record.end_ms <= session_ms and (
                record.source_audio_end_ms or record.end_ms
            ) <= session_ms:
                transcripts.setdefault(item_id, record)
            elif kind == "rag_chunk" and record.end_ms <= session_ms:
                chunk_rows.append((kind, item_id, stamp, record))
                continue
            elif kind == "frame_observation" and record.capture_seq in acquired:
                if record.decision != FrameDecision.REUSED:
                    representatives.setdefault(record.frame_id, stored(record))
            elif kind == "raw" and item_id in raw_ids:
                pass
            elif kind == "submit_frame" and record.timestamp_ms <= session_ms:
                submit_frames.append(record)
                if submitted_ns <= stamp and record.timestamp_ms == session_ms:
                    submit_frame = record
                else:
                    continue
            else:
                continue
            included.append((kind, item_id, stamp))
        chunks = []
        for kind, item_id, stamp, record in chunk_rows:
            if all(sid in transcripts for sid in record.segment_ids):
                chunks.append(record)
                included.append((kind, item_id, stamp))
        archive = folder / "raw_evidence"
        archive.mkdir(exist_ok=True)
        for frame, path, size in raw:
            target = folder / frame.image_path
            if target.exists():
                continue
            try:
                shutil.copyfile(path, target)
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            self._archive_bytes += size
        frames = tuple(sorted(representatives.values(), key=lambda f: (frame_ns(f), f.first_capture_seq)))
        for frame in frames:
            if frame.frame_id not in self._last_size:
                self._last_size[frame.frame_id] = (folder / frame.image_path).stat().st_size
        return Snapshot(
            uuid4().hex, folder.name, session_ns, submitted_ns, cutoff_ns, frozen, submit_frame,
            frames, tuple(frame for frame, _, _ in raw),
            tuple(sorted(transcripts.values(), key=lambda s: (s.start_ms, s.segment_id))), tuple(chunks),
            tuple(included), len(acquired), sum(self._last_size[f.frame_id] for f in frames),
            len(retained), sum(size for _, _, size in retained), len(raw_writes), sum(raw_writes), self._archive_bytes,
            sum((folder / frame.image_path).stat().st_size for frame in submit_frames),
        )

    def audit(self) -> tuple[dict, ...]:
        with self._lock:
            return tuple(
                {"kind": kind, "id": item_id, "available_ns": stamp,
                 "session_ms": getattr(item, "end_ms", getattr(item, "timestamp_ms",
                                                               getattr(item, "first_timestamp_ms", None))),
                 "source_end_ms": getattr(item, "source_audio_end_ms", None),
                 "acquired_ns": self._acquisitions.get(
                     getattr(item, "capture_seq", getattr(item, "first_capture_seq", None)), (None, None)
                 )[0]}
                for kind, item_id, stamp, item in self._entries
            )
