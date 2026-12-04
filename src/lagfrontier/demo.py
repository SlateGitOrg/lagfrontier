"""Full sweep used for the README: ``python -m lagfrontier.demo``."""

from __future__ import annotations

from .engine import simulate
from .frontier import DEFAULT_IDLE_MS, STUDY_QUANTILE, horizon_study, sweep_dataset
from .gen import MINUTE_MS, generate
from .report import chosen_line, horizon_table, pins_table, sweep_table
from .watermarks import StrategySpec

SEED = 7
SLO = 0.995


def main() -> None:
    ds = generate(SEED)
    cfg = ds.config
    print(f"seed {SEED}: {len(ds.events)} events, {cfg.partitions} partitions, 2 simulated hours")
    print(f"idle timeout {DEFAULT_IDLE_MS // 1000} s; after_shift = event time from minute 60")
    print()
    rows = sweep_dataset(ds)
    print(sweep_table(rows))
    print()
    print(chosen_line(rows, SLO))
    print()
    spec = StrategySpec.quantile(0.995, 5 * MINUTE_MS)
    run = simulate(ds.events, spec, idle_ms=DEFAULT_IDLE_MS)
    print(f"pin share, {spec.label}, ticks in minutes 60 to 120")
    print(pins_table(run, ds.partitions, cfg.shift_ms, cfg.duration_ms))
    print()
    print(f"reaction to the regime shift, quantile q={STUDY_QUANTILE:g}, partitions 3 and 5")
    print("completeness is over event minutes 60 to 65")
    print(horizon_table(horizon_study(ds)))


if __name__ == "__main__":
    main()
