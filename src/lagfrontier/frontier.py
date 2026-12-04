"""Sweep strategies over a replay log, find the Pareto frontier, pick a configuration for an SLO."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .engine import simulate
from .gen import Dataset
from .metrics import Score, completeness, reaction_lag_ms, score
from .model import Event
from .watermarks import StrategySpec

FIXED_BOUNDS_MS = (1_000, 2_000, 5_000, 10_000, 30_000, 60_000, 120_000)
QUANTILES = (0.99, 0.995, 0.999)
HORIZONS_MS = (60_000, 300_000, 900_000)
DEFAULT_IDLE_MS = 30_000


def default_grid() -> list[StrategySpec]:
    grid = [StrategySpec.fixed(b) for b in FIXED_BOUNDS_MS]
    grid += [StrategySpec.quantile(q, h) for q in QUANTILES for h in HORIZONS_MS]
    return grid


@dataclass(frozen=True)
class SweepRow:
    spec: StrategySpec
    score: Score
    on_frontier: bool = False

    @property
    def completeness(self) -> float:
        return self.score.completeness

    @property
    def p95_ms(self) -> int:
        return self.score.latency.p95_ms

    @property
    def order_key(self) -> tuple[Any, ...]:
        return (self.p95_ms, *self.spec.sort_key)

    def to_dict(self) -> dict[str, Any]:
        s = self.score
        return {
            "strategy": self.spec.name,
            "params": self.spec.params,
            "label": self.spec.label,
            "completeness": round(s.completeness, 6),
            "completeness_before_shift": round(s.completeness_before_shift, 6),
            "completeness_after_shift": round(s.completeness_after_shift, 6),
            "p50_ms": s.latency.p50_ms,
            "p95_ms": s.latency.p95_ms,
            "max_ms": s.latency.max_ms,
            "late_events": s.late_events,
            "frontier": self.on_frontier,
        }


def dominates(a: SweepRow, b: SweepRow) -> bool:
    """a is at least as complete and at least as fast as b, and strictly better on one axis."""
    return (
        a.completeness >= b.completeness
        and a.p95_ms <= b.p95_ms
        and (a.completeness > b.completeness or a.p95_ms < b.p95_ms)
    )


def pareto(rows: Sequence[SweepRow]) -> list[SweepRow]:
    """Rows not dominated by any other row, in the input order, flagged ``on_frontier``."""
    out = []
    for r in rows:
        on = not any(dominates(o, r) for o in rows if o is not r)
        out.append(SweepRow(r.spec, r.score, on))
    return out


def sweep(
    events: Sequence[Event],
    shift_ms: int,
    grid: Sequence[StrategySpec] | None = None,
    idle_ms: int | None = DEFAULT_IDLE_MS,
) -> list[SweepRow]:
    rows = []
    for spec in grid if grid is not None else default_grid():
        run = simulate(events, spec, idle_ms=idle_ms)
        rows.append(SweepRow(spec, score(events, run, shift_ms)))
    return pareto(rows)


def sweep_dataset(
    ds: Dataset,
    grid: Sequence[StrategySpec] | None = None,
    idle_ms: int | None = DEFAULT_IDLE_MS,
) -> list[SweepRow]:
    return sweep(ds.events, ds.config.shift_ms, grid, idle_ms)


def choose(rows: Sequence[SweepRow], slo: float) -> SweepRow | None:
    """Minimum p95 latency among rows with completeness >= slo; ties by name, then parameters."""
    eligible = [r for r in rows if r.completeness >= slo]
    return min(eligible, key=lambda r: r.order_key) if eligible else None


def sweep_report(
    rows: Sequence[SweepRow], slo: float, seed: int, idle_ms: int | None
) -> dict[str, Any]:
    chosen = choose(rows, slo)
    frontier = sorted((r for r in rows if r.on_frontier), key=lambda r: r.order_key)
    return {
        "seed": seed,
        "slo": slo,
        "idle_ms": idle_ms,
        "rows": [r.to_dict() for r in rows],
        "frontier": [r.to_dict() for r in frontier],
        "chosen": chosen.to_dict() if chosen else None,
    }


STUDY_QUANTILE = 0.99
STUDY_HORIZONS_MS = HORIZONS_MS


def horizon_study(
    ds: Dataset,
    q: float = STUDY_QUANTILE,
    horizons_ms: Sequence[int] = STUDY_HORIZONS_MS,
    idle_ms: int | None = DEFAULT_IDLE_MS,
    window_ms: int = 5 * 60_000,
) -> list[dict[str, Any]]:
    """Cost of a short versus a long horizon after the regime shift.

    For each horizon: the reaction lag of the bound on the shifted partitions, and completeness
    on those partitions in the first ``window_ms`` after the shift.
    """
    cfg = ds.config
    shifted = list(cfg.shifted_partitions)
    out = []
    for h in horizons_ms:
        run = simulate(ds.events, StrategySpec.quantile(q, h), idle_ms=idle_ms)
        lag = reaction_lag_ms(
            run, shifted, cfg.shift_ms, cfg.duration_ms - 20 * 60_000, cfg.duration_ms
        )
        comp = completeness(
            ds.events, run, partitions=shifted, from_ms=cfg.shift_ms, to_ms=cfg.shift_ms + window_ms
        )
        out.append({"horizon_ms": h, "reaction_lag_ms": lag, "completeness": comp})
    return out
