"""Encode periodic captures for the Recent-window FIFO writer."""

from interface_spec.contracts import FrameDecision, FrameSource
from interface_spec.recent_window import RecentWindowFrame

from .pipeline import FrameCapture, FrameProcessingError


class RecentWindowCapture(FrameCapture):
    def periodic(self) -> RecentWindowFrame:
        with self._periodic:
            observation = self._acquire(precise=True)
            try:
                jpeg = self.store.encode(observation.pixels)
            except Exception as exc:
                raise FrameProcessingError("SAVE_FAILED", str(exc), observation.timestamp_ms) from exc
            frame_id = f"f{observation.timestamp_ms}_{observation.seq:06d}"
            return RecentWindowFrame(
                self.session_id, frame_id, observation.seq, observation.timestamp_ms, f"frames/{frame_id}.jpg",
                None, FrameSource.PERIODIC, None, FrameDecision.PERIODIC_SAVE,
                timestamp_ns=observation.timestamp_ns, jpeg=jpeg,
            )
