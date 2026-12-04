from collections import Counter

from lagfrontier.engine import simulate
from lagfrontier.frontier import default_grid
from lagfrontier.metrics import completeness, fired_windows
from lagfrontier.model import Event
from lagfrontier.watermarks import StrategySpec

M = 60_000


def fixture_events() -> list[Event]:
    spec = {
        0: [
            (10_000, 10_200),
            (59_000, 59_500),
            (66_000, 66_100),
            (58_000, 66_500),
            (57_000, 73_000),
        ],
        1: [(12_000, 12_300), (61_000, 61_400), (64_000, 70_000), (67_000, 72_000)],
    }
    events = [
        Event(p, "z0", "order", e, a, off)
        for p, rows in spec.items()
        for off, (e, a) in enumerate(rows)
    ]
    return sorted(events, key=lambda e: e.sort_key)


def test_hand_fixture_global_watermark_after_each_arrival():
    run = simulate(fixture_events(), StrategySpec.fixed(5_000), flush=False)
    assert run.wm_after_arrival == [
        None,
        5_000,
        7_000,
        54_000,
        56_000,
        56_000,
        59_000,
        61_000,
        61_000,
    ]


def test_hand_fixture_window_fires_late_event_goes_to_side_output():
    run = simulate(fixture_events(), StrategySpec.fixed(5_000), flush=False)
    assert len(run.windows) == 1
    w = run.windows[0]
    assert (w.start_ms, w.end_ms, w.count, w.fire_proc_ms, w.latency_ms) == (
        0,
        M,
        4,
        72_000,
        12_000,
    )
    assert not w.flushed
    assert len(run.late) == 1
    late = run.late[0]
    assert (late.event.event_ms, late.event.arrival_ms) == (57_000, 73_000)
    assert late.lateness_ms == 4_000
    assert late.window_start_ms == 0
    assert run.open_windows == {(M, "z0", "order"): 4}


def test_hand_fixture_flush_marks_the_open_window():
    run = simulate(fixture_events(), StrategySpec.fixed(5_000), flush=True)
    flushed = [w for w in run.windows if w.flushed]
    assert [(w.start_ms, w.count) for w in flushed] == [(M, 4)]
    assert fired_windows(run) == [run.windows[0]]


def _dense_in_order_stream(minutes: int) -> list[Event]:
    events = []
    for p in range(4):
        for k in range(minutes * 150):
            t = 400 * k + 100 * p
            events.append(Event(p, f"z{p}", "order", t, t, k))
    return sorted(events, key=lambda e: e.sort_key)


def test_in_order_stream_with_zero_bound_is_complete_and_fires_within_one_tick():
    events = _dense_in_order_stream(6)
    run = simulate(events, StrategySpec.fixed(0))
    assert completeness(events, run) == 1.0
    fired = fired_windows(run)
    assert len(fired) >= 4 * 5
    assert max(w.latency_ms for w in fired) <= 1_000
    assert run.late == []


def test_every_arrival_before_all_partitions_report_leaves_nothing_fired():
    run = simulate(fixture_events()[:1], StrategySpec.fixed(0), flush=False)
    assert run.windows == [] and run.late == []


def _conservation(ds, run):
    first = Counter()
    for w in run.windows:
        key = (w.start_ms, w.zone, w.kind)
        assert key not in first, "window fired twice"
        first[key] = w.count
    late = Counter((x.window_start_ms, x.event.zone, x.event.kind) for x in run.late)
    for key, n in ds.truth.items():
        assert first.get(key, 0) + late.get(key, 0) == n
    assert set(first) | set(late) == set(ds.truth)
    late_ids = {(x.event.partition, x.event.offset) for x in run.late}
    assert len(late_ids) == len(run.late), "an event reached the side output twice"
    assert sum(first.values()) + len(run.late) == len(ds.events)


def test_conservation_for_every_window_and_every_strategy(ds, runs):
    for run in runs.values():
        _conservation(ds, run)
    assert set(runs) == set(default_grid())


def test_conservation_without_idle_timeout(ds):
    _conservation(ds, simulate(ds.events, StrategySpec.fixed(5_000)))
    _conservation(ds, simulate(ds.events, StrategySpec.quantile(0.995, 300_000)))


def test_late_events_are_exactly_those_behind_the_watermark_at_arrival(ds, runs):
    run = runs[StrategySpec.fixed(10_000)]
    for ev, before, counted in zip(ds.events, run.wm_before_arrival, run.counted, strict=True):
        expect_late = before is not None and ev.window_start_ms + M <= before
        assert counted == (not expect_late)
