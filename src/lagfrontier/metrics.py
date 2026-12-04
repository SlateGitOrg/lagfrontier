"""Scoring against the generator's ground truth.

Completeness is the share of events that were counted in their window's first firing; an event
that landed in the late side output is the complement. Latency is ``fire_proc_ms - window_end_ms``
over windows fired by the watermark (windows flushed at end of input are excluded, because their
firing time says nothing about the watermark).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .engine import RunResult
from .model import TICK_MS, Event, WindowResult


def nearest_rank(sorted_values: Sequence[int], numerator: int, denominator: int = 100) -> int:
    """The nearest-rank percentile ``numerator / denominator`` of an ascending list."""
    if not sorted_values:
        raise ValueError("no values")
    n = len(sorted_values)
    rank = -(-numerator * n // denominator)
    return sorted_values[min(max(rank, 1), n) - 1]


def completeness(
    events: Sequence[Event],
    run: RunResult,
    *,
    partitions: Iterable[int] | None = None,
    from_ms: int | None = None,
    to_ms: int | None = None,
) -> float:
    """Counted / total over events with ``from_ms <= event_ms < to_ms`` on the given partitions."""
    wanted = None if partitions is None else set(partitions)
    total = counted = 0
    for ev, ok in zip(events, run.counted, strict=True):
        if wanted is not None and ev.partition not in wanted:
            continue
        if from_ms is not None and ev.event_ms < from_ms:
            continue
        if to_ms is not None and ev.event_ms >= to_ms:
            continue
        total += 1
        counted += ok
    if total == 0:
        raise ValueError("no events in the selected range")
    return counted / total


def fired_windows(
    run: RunResult, *, end_after_ms: int | None = None, end_until_ms: int | None = None
) -> list[WindowResult]:
    """Windows fired by the watermark, optionally with ``end_after < end <= end_until``."""
    out = []
    for w in run.windows:
        if w.flushed:
            continue
        if end_after_ms is not None and w.end_ms <= end_after_ms:
            continue
        if end_until_ms is not None and w.end_ms > end_until_ms:
            continue
        out.append(w)
    return out


@dataclass(frozen=True)
class LatencyStats:
    count: int
    p50_ms: int
    p95_ms: int
    max_ms: int


def latency_stats(windows: Sequence[WindowResult]) -> LatencyStats:
    values = sorted(w.latency_ms for w in windows)
    return LatencyStats(len(values), nearest_rank(values, 50), nearest_rank(values, 95), values[-1])


def pin_share(run: RunResult, from_ms: int, to_ms: int) -> dict[int, float]:
    """Fraction of ticks in ``[from_ms, to_ms)`` on which each partition held the watermark down.

    Ticks with no pinning partition (nothing observed yet) are left out of the denominator.
    """
    counts: dict[int, int] = {}
    total = 0
    for t, pin in zip(run.tick_times, run.tick_pin, strict=True):
        if t < from_ms or t >= to_ms or pin is None:
            continue
        counts[pin] = counts.get(pin, 0) + 1
        total += 1
    return {p: counts[p] / total for p in sorted(counts)} if total else {}


def reaction_lag_ms(
    run: RunResult,
    partitions: Sequence[int],
    shift_ms: int,
    settle_from_ms: int,
    settle_to_ms: int,
    fraction_num: int = 1,
    fraction_den: int = 2,
) -> int | None:
    """Time from a regime shift until the adaptive bound first reaches half its settled level.

    The bound trace is the sum over ``partitions`` of each partition's bound at every tick (a
    partition with no bound yet counts as absent, not as a bound of 0); the
    settled level is its median over ``[settle_from_ms, settle_to_ms)``. Returns None if the
    trace never gets there.
    """
    times = run.tick_times
    # A partition with no sample in its horizon has no bound yet (None); it adds nothing to the sum.
    trace = [
        sum(b for p in partitions if (b := run.tick_bounds[p][i]) is not None)
        for i in range(len(times))
    ]
    settled = sorted(
        v for t, v in zip(times, trace, strict=True) if settle_from_ms <= t < settle_to_ms
    )
    if not settled:
        raise ValueError("empty settle range")
    level = nearest_rank(settled, 50)
    for t, v in zip(times, trace, strict=True):
        if t >= shift_ms and v * fraction_den >= level * fraction_num:
            return t - shift_ms
    return None


@dataclass(frozen=True)
class Score:
    completeness: float
    completeness_before_shift: float
    completeness_after_shift: float
    per_partition: dict[int, float]
    latency: LatencyStats
    windows_fired: int
    windows_flushed: int
    late_events: int


def score(events: Sequence[Event], run: RunResult, shift_ms: int) -> Score:
    parts = sorted({e.partition for e in events})
    fired = fired_windows(run)
    return Score(
        completeness=completeness(events, run),
        completeness_before_shift=completeness(events, run, to_ms=shift_ms),
        completeness_after_shift=completeness(events, run, from_ms=shift_ms),
        per_partition={p: completeness(events, run, partitions=[p]) for p in parts},
        latency=latency_stats(fired),
        windows_fired=len(fired),
        windows_flushed=sum(1 for w in run.windows if w.flushed),
        late_events=len(run.late),
    )


__all__ = [
    "TICK_MS",
    "LatencyStats",
    "Score",
    "completeness",
    "fired_windows",
    "latency_stats",
    "nearest_rank",
    "pin_share",
    "reaction_lag_ms",
    "score",
]
