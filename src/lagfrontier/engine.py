"""Event-time tumbling-window engine with a late side output.

The processing clock advances on each arrival and on 1 s ticks. Ticks that fall strictly before
an arrival run first; a tick at the same instant as an arrival runs after it.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .model import TICK_MS, WINDOW_MS, Event, LateEvent, WindowResult
from .watermarks import PartitionedWatermark, StrategySpec

WindowKey = tuple[int, str, str]


@dataclass
class RunResult:
    windows: list[WindowResult] = field(default_factory=list)
    late: list[LateEvent] = field(default_factory=list)
    counted: list[bool] = field(default_factory=list)
    wm_before_arrival: list[int | None] = field(default_factory=list)
    wm_after_arrival: list[int | None] = field(default_factory=list)
    tick_times: list[int] = field(default_factory=list)
    tick_wm: list[int | None] = field(default_factory=list)
    tick_pin: list[int | None] = field(default_factory=list)
    tick_bounds: dict[int, list[int | None]] = field(default_factory=dict)
    open_windows: dict[WindowKey, int] = field(default_factory=dict)
    last_proc_ms: int = 0


class Engine:
    def __init__(
        self,
        watermark: PartitionedWatermark,
        window_ms: int = WINDOW_MS,
        tick_ms: int = TICK_MS,
    ) -> None:
        self.watermark = watermark
        self.window_ms = window_ms
        self.tick_ms = tick_ms

    def run(self, events: Iterable[Event], flush: bool = True) -> RunResult:
        """Replay events in the given order, which must be non-decreasing in arrival_ms.

        With ``flush`` the windows still open at the end fire at the last processing time and
        are marked ``flushed``; without it they are left in ``open_windows``.
        """
        wm = self.watermark
        w_ms = self.window_ms
        res = RunResult(tick_bounds={p: [] for p in wm.partitions})
        open_counts: dict[WindowKey, int] = {}
        heap: list[tuple[int, int, str, str]] = []
        next_tick = self.tick_ms
        proc = 0

        def fire(now_ms: int) -> None:
            level = wm.global_wm
            if level is None:
                return
            while heap and heap[0][0] <= level:
                end, start, zone, kind = heapq.heappop(heap)
                count = open_counts.pop((start, zone, kind))
                res.windows.append(WindowResult(zone, kind, start, end, count, now_ms))

        for ev in events:
            proc = ev.arrival_ms
            while next_tick < proc:
                wm.on_tick(next_tick)
                fire(next_tick)
                res.tick_times.append(next_tick)
                res.tick_wm.append(wm.global_wm)
                res.tick_pin.append(wm.pinner())
                for p in wm.partitions:
                    res.tick_bounds[p].append(wm.partition_bound(p))
                next_tick += self.tick_ms
            before = wm.global_wm
            start = ev.event_ms // w_ms * w_ms
            end = start + w_ms
            if before is not None and end <= before:
                res.late.append(LateEvent(ev, start, before, before - ev.event_ms))
                res.counted.append(False)
            else:
                key = (start, ev.zone, ev.kind)
                if key not in open_counts:
                    open_counts[key] = 0
                    heapq.heappush(heap, (end, start, ev.zone, ev.kind))
                open_counts[key] += 1
                res.counted.append(True)
            res.wm_before_arrival.append(before)
            wm.observe(ev)
            res.wm_after_arrival.append(wm.global_wm)
            fire(proc)

        res.last_proc_ms = proc
        if flush:
            while heap:
                end, start, zone, kind = heapq.heappop(heap)
                count = open_counts.pop((start, zone, kind))
                res.windows.append(WindowResult(zone, kind, start, end, count, proc, True))
        res.open_windows = dict(open_counts)
        return res


def simulate(
    events: Sequence[Event],
    spec: StrategySpec,
    idle_ms: int | None = None,
    partitions: Sequence[int] | None = None,
    flush: bool = True,
) -> RunResult:
    """Run one strategy over a replay log."""
    parts = sorted({e.partition for e in events}) if partitions is None else list(partitions)
    tracker = PartitionedWatermark(parts, spec.build, idle_ms=idle_ms)
    return Engine(tracker).run(events, flush=flush)
