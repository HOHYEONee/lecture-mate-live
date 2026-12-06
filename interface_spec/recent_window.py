"""Capture event and retention limit specific to Recent-window mode."""

from dataclasses import dataclass, field

from .contracts import FrameRecord

RETAINED_FRAME_LIMIT = 30


@dataclass(frozen=True, slots=True)
class RecentWindowFrame(FrameRecord):
    jpeg: bytes = field(kw_only=True, repr=False)
