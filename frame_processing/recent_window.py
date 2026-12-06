"""Periodic capture without comparison, classification or question snapshots."""

from interface_spec.contracts import FrameDecision, FrameRecord, FrameSource

from .pipeline import FrameCapture


class RecentWindowCapture(FrameCapture):
    def periodic(self) -> FrameRecord:
        with self._periodic:
            observation = self._acquire(precise=True)
            frame_id, path = self._save(observation)
            return FrameRecord(
                self.session_id, frame_id, observation.seq, observation.timestamp_ms, path,
                None, FrameSource.PERIODIC, None, FrameDecision.PERIODIC_SAVE,
                timestamp_ns=observation.timestamp_ns,
            )
