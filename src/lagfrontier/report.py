"""Plain-text tables shared by the CLI and the demo."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .engine import RunResult
from .frontier import SweepRow, choose
from .metrics import pin_share

SWEEP_HEADER = (
    f"{'strategy':<30} {'completeness':>12} {'after_shift':>11} "
    f"{'p50_ms':>8} {'p95_ms':>8} {'frontier':>8}"
)


def sweep_table(rows: Sequence[SweepRow]) -> str:
    lines = [SWEEP_HEADER]
    for r in rows:
        s = r.score
        lines.append(
            f"{r.spec.label:<30} {s.completeness:>12.5f} {s.completeness_after_shift:>11.5f} "
            f"{s.latency.p50_ms:>8d} {s.latency.p95_ms:>8d} {'*' if r.on_frontier else '':>8}"
        )
    return "\n".join(lines)


def chosen_line(rows: Sequence[SweepRow], slo: float) -> str:
    best = choose(rows, slo)
    if best is None:
        return f"chosen for SLO {slo:g}: none (no configuration is complete enough)"
    return (
        f"chosen for SLO {slo:g}: {best.spec.label} "
        f"(completeness {best.completeness:.5f}, p95 latency {best.p95_ms} ms)"
    )


def pins_table(run: RunResult, partitions: Sequence[int], from_ms: int, to_ms: int) -> str:
    shares = pin_share(run, from_ms, to_ms)
    lines = [f"{'partition':>9} {'pin_share':>9}"]
    for p in partitions:
        lines.append(f"{p:>9d} {shares.get(p, 0.0):>9.3f}")
    return "\n".join(lines)


def horizon_table(study: Sequence[dict[str, Any]]) -> str:
    lines = [f"{'horizon':>8} {'reaction_lag_s':>14} {'completeness':>12}"]
    for row in study:
        lag = row["reaction_lag_ms"]
        lag_text = "never" if lag is None else f"{lag / 1000:.0f}"
        lines.append(
            f"{row['horizon_ms'] / 60_000:>7g}m {lag_text:>14} {row['completeness']:>12.5f}"
        )
    return "\n".join(lines)
