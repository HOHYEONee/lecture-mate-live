"""Bounded storage for periodic captures and durable copies of question evidence."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
import re
from typing import Iterable

from interface_spec.contracts import FrameDecision, IngestEvent, QuestionRequest, TranscriptSegment
from interface_spec.recent_window import RETAINED_FRAME_LIMIT, RecentWindowFrame

from .recent_window import frame_window, select_recent_window
from .selector import ContextSelection
from .store import ContextStore, IngestResult, StoredFrame

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recent_window_storage (
    session_id TEXT PRIMARY KEY,
    captured INTEGER NOT NULL DEFAULT 0,
    evicted INTEGER NOT NULL DEFAULT 0,
    retained INTEGER NOT NULL DEFAULT 0,
    retained_bytes INTEGER NOT NULL DEFAULT 0,
    last_capture_seq INTEGER NOT NULL DEFAULT -1,
    first_timestamp_ms INTEGER,
    last_timestamp_ms INTEGER
);
CREATE TABLE IF NOT EXISTS question_frames (
    session_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    image_path TEXT NOT NULL,
    frame_type TEXT NOT NULL,
    source TEXT NOT NULL,
    decision TEXT NOT NULL,
    group_id TEXT,
    first_capture_seq INTEGER NOT NULL,
    first_timestamp_ms INTEGER NOT NULL,
    first_timestamp_ns INTEGER,
    PRIMARY KEY (session_id, frame_id)
);
"""


@dataclass(eq=False, slots=True)
class PendingFrameWindow:
    start_ns: int
    end_ns: int
    evicted: deque[tuple[StoredFrame, bytes]] = field(
        default_factory=lambda: deque(maxlen=RETAINED_FRAME_LIMIT),
    )


class RecentWindowStore(ContextStore):
    def __init__(self, session_id: str, session_dir: Path) -> None:
        self._session_dir = session_dir.resolve(strict=True)
        self._frames_dir = self._session_dir / "frames"
        self._frames_dir.mkdir(exist_ok=True)
        if self._frames_dir.resolve() != self._frames_dir:
            raise ValueError("Recent-window requires a local frames directory")
        self._pending_windows: set[PendingFrameWindow] = set()
        super().__init__(session_id, self._session_dir / "metadata.db")
        try:
            if self.count("frames") and not self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'recent_window_storage'"
            ).fetchone():
                raise ValueError("start a new session to use Recent-window FIFO storage")
            self._conn.executescript(_SCHEMA)
            with self._conn:
                self._conn.execute(
                    "INSERT OR IGNORE INTO recent_window_storage (session_id) VALUES (?)", (session_id,),
                )
        except BaseException:
            self.close()
            raise

    @contextmanager
    def submission_boundary(self):
        """Read the submission clock and reserve its frame window before the next eviction."""
        with self._lock:
            yield

    def reserve_window(self, request: QuestionRequest) -> PendingFrameWindow:
        window = PendingFrameWindow(*frame_window(request))
        with self._lock:
            self._pending_windows.add(window)
        return window

    def release_window(self, window: PendingFrameWindow) -> None:
        with self._lock:
            self._pending_windows.discard(window)
            window.evicted.clear()

    def add_events(self, events: Iterable[IngestEvent]) -> IngestResult:
        captures, transcripts = [], []
        for event in events:
            self._check_session(event.session_id)
            if isinstance(event, RecentWindowFrame) and event.decision == FrameDecision.PERIODIC_SAVE:
                captures.append(event)
            elif isinstance(event, TranscriptSegment):
                transcripts.append(event)
            else:
                raise TypeError("Recent-window expects encoded periodic frames or transcripts")
        saved = sum(self._add_capture(capture) for capture in captures)
        result = super().add_events(transcripts)
        return IngestResult(saved + result.saved, result.new_transcripts)

    def _add_capture(self, capture: RecentWindowFrame) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", capture.frame_id):
            raise ValueError("invalid Recent-window frame ID")
        path = self._frames_dir / f"{capture.frame_id}.jpg"
        if capture.image_path != f"frames/{path.name}" or not capture.jpeg:
            raise ValueError("invalid Recent-window JPEG payload")

        with self._lock:
            retained, last_seq = self._conn.execute(
                "SELECT retained, last_capture_seq FROM recent_window_storage WHERE session_id = ?",
                (self.session_id,),
            ).fetchone()
            if capture.capture_seq <= last_seq:
                return False  # The ingest retry may replay a capture that was already committed.

            oldest = None
            old_path = None
            old_jpeg = b""
            if retained >= RETAINED_FRAME_LIMIT:
                row = self._conn.execute(
                    "SELECT frame_id FROM frames WHERE session_id = ? ORDER BY first_capture_seq LIMIT 1",
                    (self.session_id,),
                ).fetchone()
                if row is None:
                    raise RuntimeError("Recent-window retention metadata is inconsistent")
                oldest = self.get_frame(row[0])
                old_path = self._frames_dir / f"{oldest.frame_id}.jpg"
                if old_path.parent != self._frames_dir or old_path.is_symlink():
                    raise ValueError("invalid path for the oldest Recent-window frame")
                old_jpeg = old_path.read_bytes()

            removed = written = False
            try:
                with self._conn:
                    if oldest is not None:
                        self._conn.execute(
                            "DELETE FROM frame_history WHERE session_id = ? AND capture_seq = ?",
                            (self.session_id, oldest.first_capture_seq),
                        )
                        self._conn.execute(
                            "DELETE FROM frames WHERE session_id = ? AND frame_id = ?",
                            (self.session_id, oldest.frame_id),
                        )
                        old_path.unlink()
                        removed = True
                    _write_jpeg(path, capture.jpeg)
                    written = True
                    if not self._insert_frame(capture):
                        raise RuntimeError("duplicate capture sequence during Recent-window write")
                    self._conn.execute(
                        "UPDATE recent_window_storage SET captured = captured + 1, evicted = evicted + ?, "
                        "retained = retained + ?, retained_bytes = retained_bytes + ?, last_capture_seq = ?, "
                        "first_timestamp_ms = COALESCE(first_timestamp_ms, ?), last_timestamp_ms = ? "
                        "WHERE session_id = ?",
                        (int(removed), int(not removed), len(capture.jpeg) - len(old_jpeg),
                         capture.capture_seq, capture.timestamp_ms, capture.timestamp_ms, self.session_id),
                    )
            except BaseException:
                if written:
                    path.unlink()
                if removed:
                    _write_jpeg(old_path, old_jpeg)
                raise

            if oldest is not None:
                timestamp = oldest.first_timestamp_ns
                if timestamp is None:
                    timestamp = oldest.first_timestamp_ms * 1_000_000
                for window in self._pending_windows:
                    if window.start_ns <= timestamp <= window.end_ns:
                        window.evicted.append((oldest, old_jpeg))
            return True

    def prepare_question(self, request: QuestionRequest, window: PendingFrameWindow) -> ContextSelection:
        with self._lock:
            if window not in self._pending_windows:
                raise RuntimeError("question frame reservation has ended")
            evicted = {frame.frame_id: (frame, jpeg) for frame, jpeg in window.evicted}
            live = self.representative_frames_between(
                None, request.submitted_ms, window_ns=(window.start_ns, window.end_ns),
            )
            frames = sorted((*live, *(frame for frame, _ in evicted.values())),
                            key=lambda frame: frame.first_capture_seq)[-RETAINED_FRAME_LIMIT:]
            selection = select_recent_window(request, self, frames=tuple(frames))
            return replace(selection, recent_frames=self._archive_frames(selection.recent_frames, evicted))

    def _archive_frames(self, frames: tuple[StoredFrame, ...],
                        evicted: dict[str, tuple[StoredFrame, bytes]]) -> tuple[StoredFrame, ...]:
        if not frames:
            return ()
        directory = self._frames_dir / "questions"
        directory.mkdir(exist_ok=True)
        if directory.resolve() != directory:
            raise ValueError("question evidence must stay inside the frames directory")
        archived, created = [], []
        try:
            with self._conn:
                for frame in frames:
                    filename = f"{frame.frame_id}.jpg"
                    path = directory / filename
                    if not path.is_file():
                        jpeg = evicted[frame.frame_id][1] if frame.frame_id in evicted else (
                            self._frames_dir / filename).read_bytes()
                        _write_jpeg(path, jpeg)
                        created.append(path)
                    evidence = replace(frame, image_path=f"frames/questions/{filename}")
                    self._conn.execute(
                        "INSERT OR IGNORE INTO question_frames VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (self.session_id, evidence.frame_id, evidence.image_path, "Unclassified",
                         evidence.source.value, evidence.decision.value, evidence.group_id,
                         evidence.first_capture_seq, evidence.first_timestamp_ms, evidence.first_timestamp_ns),
                    )
                    archived.append(evidence)
        except BaseException:
            for path in created:
                path.unlink()
            raise
        return tuple(archived)


def _write_jpeg(path: Path, jpeg: bytes) -> None:
    created = False
    try:
        with path.open("xb") as stream:
            created = True
            if stream.write(jpeg) != len(jpeg):
                raise OSError("incomplete Recent-window JPEG write")
    except BaseException:
        if created:
            path.unlink(missing_ok=True)
        raise
