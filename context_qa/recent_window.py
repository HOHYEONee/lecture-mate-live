"""Fixed time-based context for the Recent-window evaluation baseline."""

from interface_spec.contracts import QuestionRequest

from .selector import ContextSelection
from .store import ContextStore, StoredFrame

MODE = "recent_window"
FRAME_WINDOW_MS = 30_000
MAX_FRAMES = 10
QA_PAIRS = 5


def frame_window(request: QuestionRequest) -> tuple[int, int]:
    end_ns = request.submitted_ns if request.submitted_ns is not None else request.submitted_ms * 1_000_000
    return max(0, end_ns - FRAME_WINDOW_MS * 1_000_000), end_ns


def select_recent_window(request: QuestionRequest, store: ContextStore, *,
                         frames: tuple[StoredFrame, ...] | None = None) -> ContextSelection:
    until = request.submitted_ms
    if frames is None:
        frames = store.representative_frames_between(None, until, window_ns=frame_window(request))
    return ContextSelection(
        question_type=None,
        snapshots=(),
        past_frames=(),
        recent_frames=sample_frames(frames),
        recent_transcripts=store.transcripts_between(None, until, cutoff_source_audio=True),
        past_transcripts=(),
        t_star_ms=None,
        qa_history=store.recent_qa(QA_PAIRS, until, include_boundary=True),
    )


def sample_frames(frames: tuple[StoredFrame, ...]) -> tuple[StoredFrame, ...]:
    if len(frames) <= MAX_FRAMES:
        return frames
    times = [
        frame.first_timestamp_ns if frame.first_timestamp_ns is not None
        else frame.first_timestamp_ms * 1_000_000
        for frame in frames
    ]
    last = len(frames) - 1
    intervals = MAX_FRAMES - 1
    span = times[last] - times[0]
    indices = [0]
    for step in range(1, intervals):
        # Keep enough later candidates for the remaining targets and the endpoint.
        stop = last - (intervals - step)
        target = times[0] * intervals + span * step
        indices.append(min(
            range(indices[-1] + 1, stop + 1),
            key=lambda i: abs(times[i] * intervals - target),
        ))
    indices.append(last)
    return tuple(frames[i] for i in indices)
