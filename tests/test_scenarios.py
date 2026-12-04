import pytest

from lagfrontier.engine import simulate
from lagfrontier.frontier import horizon_study
from lagfrontier.gen import MINUTE_MS as M
from lagfrontier.metrics import (
    completeness,
    fired_windows,
    latency_stats,
    pin_share,
    reaction_lag_ms,
)
from lagfrontier.watermarks import StrategySpec

TICK = 1_000
FIXED_5S = StrategySpec.fixed(5_000)
QUANTILE_5M = StrategySpec.quantile(0.995, 5 * M)


def test_idle_partition_without_timeout_pins_every_window_until_the_flush(ds):
    run = simulate(ds.events, FIXED_5S)
    stalled = fired_windows(run, end_after_ms=40 * M, end_until_ms=69 * M)
    assert len(stalled) > 1_000
    assert min(w.fire_proc_ms for w in stalled) >= 70 * M


def test_idle_timeout_releases_the_stall_within_bound_plus_timeout_plus_one_tick(ds):
    run = simulate(ds.events, FIXED_5S, idle_ms=30_000)
    stalled = fired_windows(run, end_after_ms=40 * M, end_until_ms=69 * M)
    assert latency_stats(stalled).p95_ms <= 5_000 + 30_000 + TICK
    shares = pin_share(run, 41 * M, 69 * M)
    assert shares.get(7, 0.0) == 0.0


def test_flush_events_are_late_because_the_watermark_had_passed_their_window_end(ds):
    run = simulate(ds.events, FIXED_5S, idle_ms=30_000)
    flush = [
        i for i, e in enumerate(ds.events) if e.partition == 7 and 66 * M <= e.event_ms < 70 * M
    ]
    assert len(flush) > 150
    for i in flush:
        e = ds.events[i]
        window_end = e.window_start_ms + M
        passed = run.wm_before_arrival[i] is not None and run.wm_before_arrival[i] >= window_end
        assert run.counted[i] == (not passed)
    late_minutes = {ds.events[i].event_ms // M for i in flush if not run.counted[i]}
    counted_minutes = {ds.events[i].event_ms // M for i in flush if run.counted[i]}
    assert late_minutes == {66, 67, 68}
    assert counted_minutes == {69}


def test_late_events_never_land_in_a_window_that_fires_after_them(ds):
    """Independent of the engine's rule: compare late events with the set of fired windows."""
    run = simulate(ds.events, FIXED_5S, idle_ms=30_000)
    firings = {(w.start_ms, w.zone, w.kind): w for w in run.windows}
    assert len(firings) == len(run.windows)
    for late in run.late:
        e = late.event
        fired = firings.get((late.window_start_ms, e.zone, e.kind))
        # Either the window fired before the event arrived, or it never opened at all.
        assert fired is None or fired.fire_proc_ms <= e.arrival_ms
    flush_late = [
        late for late in run.late if late.event.partition == 7 and late.event.event_ms >= 66 * M
    ]
    assert flush_late
    # Most of these windows never opened, so "already fired" would be the wrong description.
    never_opened = [
        late
        for late in flush_late
        if (late.window_start_ms, late.event.zone, late.event.kind) not in firings
    ]
    assert len(never_opened) > len(flush_late) // 2


def test_flush_without_idle_timeout_is_counted_because_partition_seven_pinned_the_watermark(ds):
    run = simulate(ds.events, FIXED_5S)
    flush = [
        i for i, e in enumerate(ds.events) if e.partition == 7 and 66 * M <= e.event_ms < 70 * M
    ]
    assert all(run.counted[i] for i in flush)


def test_regime_shift_fixed_bound_drops_events_and_quantile_bound_adapts(ds):
    fixed = simulate(ds.events, FIXED_5S, idle_ms=30_000)
    adaptive = simulate(ds.events, QUANTILE_5M, idle_ms=30_000)
    shifted = dict(partitions=[3, 5], from_ms=65 * M)
    assert completeness(ds.events, fixed, **shifted) < 0.97
    assert completeness(ds.events, adaptive, **shifted) >= 0.99
    assert completeness(ds.events, fixed, to_ms=60 * M) >= 0.99
    assert completeness(ds.events, adaptive, to_ms=60 * M) >= 0.99


def test_shifted_partitions_hold_the_global_watermark_after_the_shift(ds):
    run = simulate(ds.events, QUANTILE_5M, idle_ms=30_000)
    shares = pin_share(run, 70 * M, 120 * M)
    assert shares.get(3, 0.0) + shares.get(5, 0.0) >= 0.8
    assert abs(sum(shares.values()) - 1.0) < 1e-9


# Which q is used where: the brief's trade-off test and the README's horizon table use q=0.99
# (the table's reaction-lag rows come from horizon_study's default), while the reaction-lag test
# below runs both q=0.99 and the q=0.995 of the regime-shift test, so every quoted q is covered.
def test_longer_horizon_is_less_complete_right_after_the_shift(ds):
    window = dict(partitions=[3, 5], from_ms=60 * M, to_ms=65 * M)
    short = simulate(ds.events, StrategySpec.quantile(0.99, 1 * M), idle_ms=30_000)
    long_ = simulate(ds.events, StrategySpec.quantile(0.99, 15 * M), idle_ms=30_000)
    assert completeness(ds.events, long_, **window) < completeness(ds.events, short, **window)


@pytest.mark.parametrize("q", [0.99, 0.995])
def test_reaction_lag_is_measured_per_horizon_and_grows_with_the_horizon(ds, q):
    study = horizon_study(ds, q=q)
    lags = [row["reaction_lag_ms"] for row in study]
    assert all(lag is not None and 0 <= lag < 10 * M for lag in lags)
    assert lags[0] < lags[2]
    assert [row["horizon_ms"] for row in study] == [1 * M, 5 * M, 15 * M]


def test_reaction_lag_on_a_hand_built_trace_is_the_first_crossing():
    from lagfrontier.engine import RunResult

    run = RunResult(
        tick_times=[1_000, 2_000, 3_000, 4_000, 5_000],
        tick_bounds={0: [0, 10, 50, 100, 100]},
    )
    # settled level (median over ticks 3000..5000) is 100; half of it is first reached at 3000
    assert (
        reaction_lag_ms(run, [0], shift_ms=1_000, settle_from_ms=3_000, settle_to_ms=6_000) == 2_000
    )


def test_reaction_lag_treats_a_partition_without_a_bound_as_absent_not_as_zero():
    from lagfrontier.engine import RunResult

    run = RunResult(
        tick_times=[1_000, 2_000, 3_000, 4_000],
        tick_bounds={0: [None, None, 50, 100], 1: [None, 20, 20, 20]},
    )
    # sums are 0, 20, 70, 120; the settled level (ticks 4000..5000) is 120, half is 60
    assert (
        reaction_lag_ms(run, [0, 1], shift_ms=1_000, settle_from_ms=4_000, settle_to_ms=5_000)
        == 2_000
    )


def test_tick_bounds_are_none_until_a_partition_has_a_sample(ds):
    run = simulate(ds.events[:200], QUANTILE_5M)
    assert any(None in bounds for bounds in run.tick_bounds.values())
    assert all(b is None or b >= 0 for bounds in run.tick_bounds.values() for b in bounds)


def test_one_minute_horizon_holds_about_fifty_samples_and_all_three_q_rows_are_identical(ds, rows):
    per_partition_per_minute = len(ds.events) / (len(ds.partitions) * (ds.config.duration_ms / M))
    assert 40 <= per_partition_per_minute <= 70
    one_minute = [r for r in rows if r.spec.name == "quantile" and r.spec.horizon_ms == 1 * M]
    assert sorted(r.spec.q for r in one_minute) == [0.99, 0.995, 0.999]
    first = one_minute[0].to_dict()
    for r in one_minute[1:]:
        d = r.to_dict()
        for key in ("completeness", "completeness_after_shift", "p50_ms", "p95_ms", "late_events"):
            assert d[key] == first[key]
