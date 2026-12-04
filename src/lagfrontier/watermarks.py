"""Watermark strategies and the per-partition tracker that combines them.

A strategy turns the events of one partition into a watermark: a claim that no event with an
earlier event time is still expected. ``PartitionedWatermark`` keeps one strategy per partition,
takes the minimum over the partitions that are still active, and clamps both levels so that no
watermark ever moves backwards.
"""

from __future__ import annotations

import bisect
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .model import Event

_PPM = 1_000_000


class WatermarkStrategy(Protocol):
    def observe(self, event: Event) -> None:
        """Take in one event; ``event.arrival_ms`` is the processing time."""

    def on_tick(self, proc_ms: int) -> None:
        """Advance the processing clock without an event."""

    def current(self) -> int | None:
        """The raw watermark, or None before the first event. May decrease."""

    def bound(self) -> int | None:
        """The out-of-orderness bound currently subtracted from the maximum event time."""


class FixedBound:
    """Watermark = maximum event time seen minus a constant bound."""

    def __init__(self, bound_ms: int) -> None:
        if bound_ms < 0:
            raise ValueError("bound_ms must be non-negative")
        self._bound_ms = bound_ms
        self._max_event_ms: int | None = None

    def observe(self, event: Event) -> None:
        if self._max_event_ms is None or event.event_ms > self._max_event_ms:
            self._max_event_ms = event.event_ms

    def on_tick(self, proc_ms: int) -> None:
        return None

    def current(self) -> int | None:
        if self._max_event_ms is None:
            return None
        return self._max_event_ms - self._bound_ms

    def bound(self) -> int | None:
        return self._bound_ms


class QuantileBound:
    """Watermark = maximum event time seen minus the q-quantile of recent out-of-orderness.

    Out-of-orderness of an event is ``max_event_ms_seen - event_ms`` measured when it arrives.
    Samples are kept for ``horizon_ms`` of processing time in a sorted list maintained with
    ``bisect``, so the quantile is exact (nearest rank). The list is bounded by ``max_samples``;
    the oldest samples go first. When every sample has expired the last bound is kept.
    """

    def __init__(self, q: float, horizon_ms: int, max_samples: int = 200_000) -> None:
        if not 0 < q <= 1:
            raise ValueError("q must be in (0, 1]")
        if horizon_ms <= 0:
            raise ValueError("horizon_ms must be positive")
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self._q_ppm = round(q * _PPM)
        self._horizon_ms = horizon_ms
        self._max_samples = max_samples
        self._samples: deque[tuple[int, int]] = deque()
        self._sorted: list[int] = []
        self._max_event_ms: int | None = None
        self._bound: int | None = None

    def observe(self, event: Event) -> None:
        if self._max_event_ms is None or event.event_ms > self._max_event_ms:
            self._max_event_ms = event.event_ms
        lateness = self._max_event_ms - event.event_ms
        self._samples.append((event.arrival_ms, lateness))
        bisect.insort(self._sorted, lateness)
        self._evict(event.arrival_ms)
        self._refresh()

    def on_tick(self, proc_ms: int) -> None:
        self._evict(proc_ms)
        self._refresh()

    def current(self) -> int | None:
        if self._max_event_ms is None or self._bound is None:
            return None
        return self._max_event_ms - self._bound

    def bound(self) -> int | None:
        return self._bound

    def sample_count(self) -> int:
        return len(self._sorted)

    def _evict(self, now_ms: int) -> None:
        cutoff = now_ms - self._horizon_ms
        samples = self._samples
        while samples and (samples[0][0] <= cutoff or len(samples) > self._max_samples):
            _, value = samples.popleft()
            del self._sorted[bisect.bisect_left(self._sorted, value)]

    def _refresh(self) -> None:
        n = len(self._sorted)
        if n == 0:
            return
        rank = -(-self._q_ppm * n // _PPM)  # ceil(q * n) in integer arithmetic
        self._bound = self._sorted[min(max(rank, 1), n) - 1]


@dataclass(frozen=True, slots=True)
class StrategySpec:
    """A strategy and its parameters as plain data: hashable, sortable, buildable."""

    name: str
    bound_ms: int = 0
    q: float = 0.0
    horizon_ms: int = 0

    @classmethod
    def fixed(cls, bound_ms: int) -> StrategySpec:
        return cls("fixed", bound_ms=bound_ms)

    @classmethod
    def quantile(cls, q: float, horizon_ms: int) -> StrategySpec:
        return cls("quantile", q=q, horizon_ms=horizon_ms)

    @property
    def params(self) -> dict[str, float | int]:
        if self.name == "fixed":
            return {"bound_ms": self.bound_ms}
        return {"q": self.q, "horizon_ms": self.horizon_ms}

    @property
    def sort_key(self) -> tuple[str, tuple[float, ...]]:
        if self.name == "fixed":
            return (self.name, (float(self.bound_ms),))
        return (self.name, (self.q, float(self.horizon_ms)))

    @property
    def label(self) -> str:
        if self.name == "fixed":
            return f"fixed bound={self.bound_ms / 1000:g}s"
        return f"quantile q={self.q:g} horizon={self.horizon_ms / 60_000:g}m"

    def build(self) -> WatermarkStrategy:
        if self.name == "fixed":
            return FixedBound(self.bound_ms)
        if self.name == "quantile":
            return QuantileBound(self.q, self.horizon_ms)
        raise ValueError(f"unknown strategy {self.name!r}")


class PartitionedWatermark:
    """Per-partition watermarks combined into one global watermark.

    * The global watermark is None until every non-idle partition has produced one.
    * With ``idle_ms`` set, a partition that has sent nothing for ``idle_ms`` of processing time
      is left out of the minimum until its next event. Idleness is evaluated on ticks.
    * Partition and global watermarks are clamped: they only ever move forward. A partition
      that rejoins with old events therefore cannot pull the global watermark back; those events
      show up as late data in the engine.
    """

    def __init__(
        self,
        partitions: Sequence[int],
        factory: Callable[[], WatermarkStrategy],
        idle_ms: int | None = None,
    ) -> None:
        if not partitions:
            raise ValueError("at least one partition is required")
        if idle_ms is not None and idle_ms <= 0:
            raise ValueError("idle_ms must be positive or None")
        self.partitions: tuple[int, ...] = tuple(sorted(set(partitions)))
        self._strategies = {p: factory() for p in self.partitions}
        self._part_wm: dict[int, int | None] = {p: None for p in self.partitions}
        self._last_seen = {p: 0 for p in self.partitions}
        self._idle = {p: False for p in self.partitions}
        self._idle_ms = idle_ms
        self._global: int | None = None

    @property
    def global_wm(self) -> int | None:
        return self._global

    def partition_wm(self, partition: int) -> int | None:
        return self._part_wm[partition]

    def partition_bound(self, partition: int) -> int | None:
        return self._strategies[partition].bound()

    def is_idle(self, partition: int) -> bool:
        return self._idle[partition]

    def observe(self, event: Event) -> None:
        p = event.partition
        self._strategies[p].observe(event)
        self._last_seen[p] = event.arrival_ms
        self._idle[p] = False
        self._clamp(p)
        self._recompute()

    def on_tick(self, proc_ms: int) -> None:
        for p in self.partitions:
            self._strategies[p].on_tick(proc_ms)
            self._clamp(p)
            if self._idle_ms is not None:
                self._idle[p] = proc_ms - self._last_seen[p] >= self._idle_ms
        self._recompute()

    def pinner(self) -> int | None:
        """The active partition holding the global watermark down (lowest id on ties)."""
        best: int | None = None
        best_wm: int | None = None
        for p in self.partitions:
            wm = self._part_wm[p]
            if self._idle[p] or wm is None:
                continue
            if best_wm is None or wm < best_wm:
                best, best_wm = p, wm
        return best

    def _clamp(self, p: int) -> None:
        raw = self._strategies[p].current()
        if raw is None:
            return
        old = self._part_wm[p]
        self._part_wm[p] = raw if old is None else max(old, raw)

    def _recompute(self) -> None:
        candidate: int | None = None
        for p in self.partitions:
            if self._idle[p]:
                continue
            wm = self._part_wm[p]
            if wm is None:
                return
            if candidate is None or wm < candidate:
                candidate = wm
        if candidate is not None and (self._global is None or candidate > self._global):
            self._global = candidate
