from hypothesis import given, settings
from hypothesis import strategies as st

from lagfrontier.engine import Engine
from lagfrontier.model import Event
from lagfrontier.watermarks import PartitionedWatermark, StrategySpec

SPECS = [
    StrategySpec.fixed(0),
    StrategySpec.fixed(5_000),
    StrategySpec.quantile(0.5, 3_000),
    StrategySpec.quantile(0.99, 60_000),
    StrategySpec.quantile(1.0, 1_000),
]
IDLE = [None, 2_000]


@st.composite
def arrival_sequences(draw):
    n_parts = draw(st.integers(min_value=1, max_value=6))
    n_events = draw(st.integers(min_value=1, max_value=60))
    offsets = [0] * n_parts
    now = 0
    events = []
    for _ in range(n_events):
        now += draw(st.integers(min_value=0, max_value=5_000))
        p = draw(st.integers(min_value=0, max_value=n_parts - 1))
        event_ms = draw(st.integers(min_value=0, max_value=600_000))
        events.append(Event(p, "z0", "order", event_ms, now, offsets[p]))
        offsets[p] += 1
    return n_parts, events


def _drive(n_parts, events, spec, idle_ms):
    tracker = PartitionedWatermark(range(n_parts), spec.build, idle_ms=idle_ms)
    last_part = {p: None for p in range(n_parts)}
    last_global = None

    def check():
        nonlocal last_global
        for p in range(n_parts):
            cur = tracker.partition_wm(p)
            if last_part[p] is not None:
                assert cur is not None and cur >= last_part[p]
            last_part[p] = cur
        g = tracker.global_wm
        if last_global is not None:
            assert g is not None and g >= last_global
        last_global = g

    tick = 1_000
    for ev in events:
        while tick < ev.arrival_ms:
            tracker.on_tick(tick)
            check()
            tick += 1_000
        tracker.observe(ev)
        check()


@settings(max_examples=200, deadline=None, database=None)
@given(arrival_sequences())
def test_no_partition_or_global_watermark_ever_decreases(case):
    n_parts, events = case
    for spec in SPECS:
        for idle_ms in IDLE:
            _drive(n_parts, events, spec, idle_ms)


@settings(max_examples=200, deadline=None, database=None)
@given(arrival_sequences())
def test_engine_watermark_trace_never_decreases(case):
    n_parts, events = case
    for spec in SPECS:
        for idle_ms in IDLE:
            tracker = PartitionedWatermark(range(n_parts), spec.build, idle_ms=idle_ms)
            run = Engine(tracker).run(events)
            trace = [w for w in run.wm_after_arrival if w is not None]
            assert trace == sorted(trace)
            ticks = [w for w in run.tick_wm if w is not None]
            assert ticks == sorted(ticks)
