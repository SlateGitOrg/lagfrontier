"""Command line interface."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import typer

from .engine import simulate
from .frontier import DEFAULT_IDLE_MS, choose, sweep, sweep_report
from .gen import MINUTE_MS, GenConfig, generate, read_jsonl, write_jsonl
from .metrics import fired_windows, latency_stats, score
from .model import Event
from .report import chosen_line, pins_table, sweep_table
from .watermarks import StrategySpec

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Pick an event-time watermark from a measured completeness-versus-latency frontier.",
)

SeedOpt = typer.Option(7, "--seed", help="Generator seed.")
LogOpt = typer.Option(None, "--log", help="Replay a JSONL log instead of generating one.")
OutOpt = typer.Option(Path("events.jsonl"), "--out", help="Where to write the log.")
IdleOpt = typer.Option(
    DEFAULT_IDLE_MS // 1000, "--idle-s", min=0, help="Idle timeout in seconds; 0 turns it off."
)


@lru_cache(maxsize=4)
def _generated(seed: int) -> list[Event]:
    return generate(seed).events


def _events(seed: int, log: Path | None) -> list[Event]:
    return read_jsonl(log) if log is not None else _generated(seed)


def _idle_ms(idle_s: int) -> int | None:
    return idle_s * 1000 if idle_s > 0 else None


def _spec(strategy: str, bound_s: float, q: float, horizon_min: float) -> StrategySpec:
    if strategy == "fixed":
        return StrategySpec.fixed(round(bound_s * 1000))
    if strategy == "quantile":
        return StrategySpec.quantile(q, round(horizon_min * MINUTE_MS))
    raise typer.BadParameter("strategy must be 'fixed' or 'quantile'")


@app.command(name="generate")
def generate_log(
    seed: int = SeedOpt,
    out: Path = OutOpt,
) -> None:
    """Write the seeded replay log (sorted by arrival_ms, partition, offset)."""
    events = generate(seed).events
    write_jsonl(events, out)
    typer.echo(f"wrote {len(events)} events to {out}")


@app.command()
def run(
    strategy: str = typer.Option("fixed", "--strategy", help="fixed or quantile."),
    bound_s: float = typer.Option(5.0, "--bound-s", help="Fixed bound in seconds."),
    q: float = typer.Option(0.995, "--q", help="Quantile for the quantile strategy."),
    horizon_min: float = typer.Option(5.0, "--horizon-min", help="Quantile horizon in minutes."),
    idle_s: int = IdleOpt,
    seed: int = SeedOpt,
    log: Path | None = LogOpt,
) -> None:
    """Run one strategy over the replay log and print its scores."""
    spec = _spec(strategy, bound_s, q, horizon_min)
    events = _events(seed, log)
    result = simulate(events, spec, idle_ms=_idle_ms(idle_s))
    s = score(events, result, GenConfig().shift_ms)
    stats = latency_stats(fired_windows(result))
    typer.echo(f"strategy: {spec.label}")
    typer.echo(f"events: {len(events)}  late events: {s.late_events}")
    typer.echo(f"completeness: {s.completeness:.5f}")
    typer.echo(f"completeness before shift: {s.completeness_before_shift:.5f}")
    typer.echo(f"completeness after shift: {s.completeness_after_shift:.5f}")
    typer.echo(f"emission latency ms: p50 {stats.p50_ms}  p95 {stats.p95_ms}  max {stats.max_ms}")
    typer.echo(
        f"windows fired by watermark: {s.windows_fired}  flushed at end: {s.windows_flushed}"
    )


@app.command(name="sweep")
def sweep_cmd(
    slo: float = typer.Option(0.995, "--slo", help="Completeness SLO."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON instead of a table."),
    idle_s: int = IdleOpt,
    seed: int = SeedOpt,
    log: Path | None = LogOpt,
) -> None:
    """Sweep the strategy grid, print the frontier and choose a configuration for the SLO.

    Exits 1 (text and --json alike) when no configuration meets the SLO.
    """
    events = _events(seed, log)
    idle = _idle_ms(idle_s)
    rows = sweep(events, GenConfig().shift_ms, idle_ms=idle)
    if as_json:
        report = sweep_report(rows, slo, seed, idle)
        typer.echo(json.dumps(report, sort_keys=True, indent=2))
        if report["chosen"] is None:
            raise typer.Exit(code=1)
        return
    typer.echo(sweep_table(rows))
    typer.echo("")
    typer.echo(chosen_line(rows, slo))
    if choose(rows, slo) is None:
        raise typer.Exit(code=1)


@app.command()
def pins(
    strategy: str = typer.Option("quantile", "--strategy", help="fixed or quantile."),
    bound_s: float = typer.Option(5.0, "--bound-s", help="Fixed bound in seconds."),
    q: float = typer.Option(0.995, "--q", help="Quantile for the quantile strategy."),
    horizon_min: float = typer.Option(5.0, "--horizon-min", help="Quantile horizon in minutes."),
    from_min: float = typer.Option(60.0, "--from-min", help="Start of the tick range."),
    to_min: float = typer.Option(120.0, "--to-min", help="End of the tick range."),
    idle_s: int = IdleOpt,
    seed: int = SeedOpt,
    log: Path | None = LogOpt,
) -> None:
    """Print how often each partition held the global watermark down."""
    spec = _spec(strategy, bound_s, q, horizon_min)
    events = _events(seed, log)
    result = simulate(events, spec, idle_ms=_idle_ms(idle_s))
    parts = sorted({e.partition for e in events})
    typer.echo(f"{spec.label}, ticks in minutes {from_min:g} to {to_min:g}")
    typer.echo(pins_table(result, parts, round(from_min * MINUTE_MS), round(to_min * MINUTE_MS)))


if __name__ == "__main__":
    app()
