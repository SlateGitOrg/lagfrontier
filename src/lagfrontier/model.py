"""Core value types. All times are integer milliseconds on a simulated clock."""

from __future__ import annotations

from dataclasses import dataclass

WINDOW_MS = 60_000
TICK_MS = 1_000
KINDS = ("order", "courier")


@dataclass(frozen=True, slots=True)
class Event:
    """One app event as it sits in the ingest log.

    ``arrival_ms`` is the processing time at which the stream job sees it; ``offset`` is the
    position in its partition's log, so ``(arrival_ms, partition, offset)`` is a total order.
    """

    partition: int
    zone: str
    kind: str
    event_ms: int
    arrival_ms: int
    offset: int

    @property
    def sort_key(self) -> tuple[int, int, int]:
        return (self.arrival_ms, self.partition, self.offset)

    @property
    def window_start_ms(self) -> int:
        return self.event_ms // WINDOW_MS * WINDOW_MS


@dataclass(frozen=True, slots=True)
class WindowResult:
    """The first (and only) firing of a tumbling window for one zone and event kind."""

    zone: str
    kind: str
    start_ms: int
    end_ms: int
    count: int
    fire_proc_ms: int
    flushed: bool = False

    @property
    def latency_ms(self) -> int:
        return self.fire_proc_ms - self.end_ms


@dataclass(frozen=True, slots=True)
class LateEvent:
    """An event that arrived after the watermark had passed its window end (late side output).

    The window either fired before the event arrived or never opened (no earlier event for its
    zone and kind); in both cases the watermark has moved beyond it.
    """

    event: Event
    window_start_ms: int
    watermark_ms: int
    lateness_ms: int
