"""Seeded generator for courier telemetry that reaches the ingest log late and out of order.

Eight partitions own three zones each. Events are Poisson in event time. Delivery delay is a
mixture: a lognormal base delay, a small share of events that wait out a 10-60 s retry backoff
(weak mobile networks), plus reconnect backlogs in which a phone that was offline for
20-120 s uploads everything it buffered at the moment it reconnects. Three patterns are injected:

* regime shift: from minute 60 partitions 3 and 5 move to a worse network;
* partition 7 has no activity from minute 40 to 66 (its last events are delivered before the
  gateway goes down at minute 40);
* partition 7's gateway stays offline until minute 70 and then flushes the buffered events of
  minutes 66-70, oldest first, within about a second.

The generator knows every event's true window (``event_ms // 60 s``), which is the ground truth
the metrics score against.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .model import KINDS, WINDOW_MS, Event

MINUTE_MS = 60_000


@dataclass(frozen=True)
class GenConfig:
    partitions: int = 8
    zones_per_partition: int = 3
    duration_ms: int = 120 * MINUTE_MS
    rate_per_zone_s: float = 0.30
    order_share: float = 0.6
    phones_per_partition: int = 200
    base_median_ms: int = 400
    base_sigma: float = 0.7
    base_backlog_share: float = 0.003
    shift_ms: int = 60 * MINUTE_MS
    shifted_partitions: tuple[int, ...] = (3, 5)
    shifted_median_ms: int = 3_000
    shifted_backlog_share: float = 0.04
    base_retry_share: float = 0.0
    shifted_retry_share: float = 0.12
    retry_min_ms: int = 10_000
    retry_max_ms: int = 60_000
    backlog_min_ms: int = 20_000
    backlog_max_ms: int = 120_000
    quiet_partition: int = 7
    quiet_start_ms: int = 40 * MINUTE_MS
    quiet_resume_ms: int = 66 * MINUTE_MS
    gateway_back_ms: int = 70 * MINUTE_MS
    flush_spacing_ms: int = 5


@dataclass
class Dataset:
    """A replay log (sorted by ``(arrival_ms, partition, offset)``) plus its ground truth."""

    seed: int
    config: GenConfig
    events: list[Event]
    truth: Counter[tuple[int, str, str]] = field(default_factory=Counter)

    @property
    def partitions(self) -> list[int]:
        return list(range(self.config.partitions))


def zone_name(index: int) -> str:
    return f"z{index:02d}"


def truth_counts(events: Sequence[Event]) -> Counter[tuple[int, str, str]]:
    """True event count per (window start, zone, kind)."""
    return Counter((e.window_start_ms, e.zone, e.kind) for e in events)


def generate(seed: int, config: GenConfig | None = None) -> Dataset:
    cfg = config or GenConfig()
    rng = np.random.default_rng(seed)
    n_zones = cfg.partitions * cfg.zones_per_partition
    weights = rng.uniform(0.7, 1.3, n_zones)
    weights *= n_zones / weights.sum()
    duration_s = cfg.duration_ms / 1000

    events: list[Event] = []
    for p in range(cfg.partitions):
        ev_ms_parts, zone_parts, kind_parts = [], [], []
        for zi in range(cfg.zones_per_partition):
            z = p * cfg.zones_per_partition + zi
            n = int(rng.poisson(cfg.rate_per_zone_s * weights[z] * duration_s))
            ev_ms_parts.append(rng.integers(0, cfg.duration_ms, n))
            zone_parts.append(np.full(n, z, dtype=np.int64))
            kind_parts.append((rng.random(n) >= cfg.order_share).astype(np.int64))
        ev_ms = np.concatenate(ev_ms_parts)
        zone = np.concatenate(zone_parts)
        kind = np.concatenate(kind_parts)
        if p == cfg.quiet_partition:
            keep = (ev_ms < cfg.quiet_start_ms) | (ev_ms >= cfg.quiet_resume_ms)
            ev_ms, zone, kind = ev_ms[keep], zone[keep], kind[keep]
        order = np.lexsort((kind, zone, ev_ms))
        ev_ms, zone, kind = ev_ms[order], zone[order], kind[order]
        arrival = _arrival_times(rng, cfg, p, ev_ms)
        events.extend(_to_events(cfg, p, ev_ms, zone, kind, arrival))

    events.sort(key=lambda e: e.sort_key)
    return Dataset(seed=seed, config=cfg, events=events, truth=truth_counts(events))


def _arrival_times(
    rng: np.random.Generator, cfg: GenConfig, p: int, ev_ms: np.ndarray
) -> np.ndarray:
    n = len(ev_ms)
    shifted_part = p in cfg.shifted_partitions
    median = np.where(
        shifted_part & (ev_ms >= cfg.shift_ms), cfg.shifted_median_ms, cfg.base_median_ms
    )
    delay = median * np.exp(cfg.base_sigma * rng.standard_normal(n))
    retry_share = np.where(
        shifted_part & (ev_ms >= cfg.shift_ms), cfg.shifted_retry_share, cfg.base_retry_share
    )
    retried = rng.random(n) < retry_share
    delay = delay + np.where(retried, rng.integers(cfg.retry_min_ms, cfg.retry_max_ms + 1, n), 0)
    arrival = ev_ms + np.rint(delay).astype(np.int64)

    phone = rng.integers(0, cfg.phones_per_partition, n)
    assigned = np.zeros(n, dtype=bool)
    mean_backlog_s = (cfg.backlog_min_ms + cfg.backlog_max_ms) / 2 / 1000
    if shifted_part:
        segments = [
            (0, cfg.shift_ms, cfg.base_backlog_share),
            (cfg.shift_ms, cfg.duration_ms, cfg.shifted_backlog_share),
        ]
    else:
        segments = [(0, cfg.duration_ms, cfg.base_backlog_share)]
    for ph in range(cfg.phones_per_partition):
        mine = phone == ph
        for seg_start, seg_end, share in segments:
            # An episode captures about phone_rate * duration events, so the episode rate that
            # puts `share` of the events into backlogs is share / mean duration.
            expected = share / mean_backlog_s * (seg_end - seg_start) / 1000
            count = int(rng.poisson(expected))
            starts = rng.integers(seg_start, seg_end, count)
            lengths = rng.integers(cfg.backlog_min_ms, cfg.backlog_max_ms + 1, count)
            for start, length in zip(starts.tolist(), lengths.tolist(), strict=True):
                hit = mine & ~assigned & (ev_ms >= start) & (ev_ms < start + length)
                if hit.any():
                    jitter = rng.integers(0, 2_000, int(hit.sum()))
                    arrival[hit] = start + length + jitter
                    assigned |= hit

    if p == cfg.quiet_partition:
        before_outage = ev_ms < cfg.quiet_start_ms
        # Arrivals of pre-outage events that would land after the outage starts are capped at the
        # last millisecond before it, so those late stragglers pile up on that one millisecond.
        # The log order stays total (ties break on partition and offset); no event is dropped.
        arrival[before_outage] = np.minimum(arrival[before_outage], cfg.quiet_start_ms - 1)
        buffered = (ev_ms >= cfg.quiet_resume_ms) & (ev_ms < cfg.gateway_back_ms)
        # The gateway buffer is FIFO: the backlog arrives in event-time order.
        ranks = np.empty(int(buffered.sum()), dtype=np.int64)
        ranks[np.argsort(ev_ms[buffered], kind="stable")] = np.arange(len(ranks))
        arrival[buffered] = cfg.gateway_back_ms + ranks * cfg.flush_spacing_ms
    return arrival


def _to_events(
    cfg: GenConfig,
    p: int,
    ev_ms: np.ndarray,
    zone: np.ndarray,
    kind: np.ndarray,
    arrival: np.ndarray,
) -> list[Event]:
    index = np.arange(len(ev_ms))
    order = np.lexsort((index, kind, zone, ev_ms, arrival))
    out: list[Event] = []
    for offset, i in enumerate(order.tolist()):
        out.append(
            Event(
                partition=p,
                zone=zone_name(int(zone[i])),
                kind=KINDS[int(kind[i])],
                event_ms=int(ev_ms[i]),
                arrival_ms=int(arrival[i]),
                offset=offset,
            )
        )
    return out


def write_jsonl(events: Sequence[Event], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for e in events:
            row = {
                "partition": e.partition,
                "zone": e.zone,
                "kind": e.kind,
                "event_ms": e.event_ms,
                "arrival_ms": e.arrival_ms,
                "offset": e.offset,
            }
            fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def read_jsonl(path: str | Path) -> list[Event]:
    events: list[Event] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                events.append(Event(**json.loads(line)))
    keys = [e.sort_key for e in events]
    if keys != sorted(keys):
        raise ValueError("replay log is not sorted by (arrival_ms, partition, offset)")
    return events


__all__ = [
    "MINUTE_MS",
    "WINDOW_MS",
    "Dataset",
    "GenConfig",
    "generate",
    "read_jsonl",
    "truth_counts",
    "write_jsonl",
    "zone_name",
]
