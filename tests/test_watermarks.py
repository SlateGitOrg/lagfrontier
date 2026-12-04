import pytest

from lagfrontier.model import Event
from lagfrontier.watermarks import (
    FixedBound,
    PartitionedWatermark,
    QuantileBound,
    StrategySpec,
)


def ev(event_ms, arrival_ms, partition=0, offset=0):
    return Event(partition, "z0", "order", event_ms, arrival_ms, offset)


def test_fixed_bound_is_max_event_minus_bound():
    s = FixedBound(5_000)
    assert s.current() is None
    s.observe(ev(10_000, 10_100))
    s.observe(ev(8_000, 10_200))
    assert s.current() == 5_000
    assert s.bound() == 5_000


def test_quantile_is_nearest_rank_of_out_of_orderness():
    s = QuantileBound(q=0.5, horizon_ms=1_000_000)
    for i, e in enumerate([100, 90, 80, 70, 60]):
        s.observe(ev(e, i + 1))
    # out-of-orderness is 0, 10, 20, 30, 40; ceil(0.5 * 5) = 3rd smallest
    assert s.bound() == 20
    assert s.current() == 100 - 20


def test_quantile_near_one_takes_the_largest_sample():
    s = QuantileBound(q=0.999, horizon_ms=1_000_000)
    for i, e in enumerate([100, 40, 100, 100]):
        s.observe(ev(e, i + 1))
    assert s.bound() == 60


def test_quantile_drops_samples_older_than_the_horizon():
    s = QuantileBound(q=1.0, horizon_ms=10_000)
    s.observe(ev(100_000, 100_000))
    s.observe(ev(40_000, 101_000))  # out-of-orderness 60_000
    assert s.bound() == 60_000
    s.observe(ev(100_500, 110_999))
    assert s.bound() == 60_000  # arrived at 101_000, still inside (100_999, 110_999]
    s.observe(ev(100_600, 111_000))
    assert s.bound() == 0  # the large sample is exactly one horizon old and gone
    assert s.sample_count() == 2


def test_quantile_ticks_age_samples_out_and_keep_the_last_bound():
    s = QuantileBound(q=1.0, horizon_ms=5_000)
    s.observe(ev(1_000, 1_000))
    s.observe(ev(500, 1_100))
    assert s.bound() == 500
    s.on_tick(20_000)
    assert s.sample_count() == 0
    assert s.bound() == 500


def test_quantile_sample_list_is_bounded_and_drops_the_oldest():
    s = QuantileBound(q=1.0, horizon_ms=1_000_000, max_samples=3)
    s.observe(ev(1_000, 1))  # out-of-orderness 0
    s.observe(ev(100, 2))  # 900
    s.observe(ev(1_000, 3))  # 0
    assert s.sample_count() == 3
    assert s.bound() == 900
    s.observe(ev(1_001, 4))  # evicts the first 0; the 900 sample is still there
    assert s.bound() == 900
    s.observe(ev(1_002, 5))  # evicts the 900 sample
    assert s.sample_count() == 3
    assert s.bound() == 0


def test_raw_quantile_watermark_can_move_back_so_the_clamp_is_needed():
    raw = QuantileBound(q=1.0, horizon_ms=1_000_000)
    raw.observe(ev(100_000, 1))
    before = raw.current()
    raw.observe(ev(50_000, 2))
    assert raw.current() < before

    tracker = PartitionedWatermark([0], lambda: QuantileBound(1.0, 1_000_000))
    tracker.observe(ev(100_000, 1))
    held = tracker.global_wm
    tracker.observe(ev(50_000, 2, offset=1))
    assert tracker.global_wm == held


def test_parameter_validation():
    with pytest.raises(ValueError):
        FixedBound(-1)
    with pytest.raises(ValueError):
        QuantileBound(0.0, 1_000)
    with pytest.raises(ValueError):
        QuantileBound(0.9, 0)
    with pytest.raises(ValueError):
        PartitionedWatermark([], lambda: FixedBound(0))
    with pytest.raises(ValueError):
        StrategySpec("nope").build()


def test_global_watermark_waits_for_every_partition():
    t = PartitionedWatermark([0, 1], lambda: FixedBound(1_000))
    t.observe(ev(10_000, 10_100, partition=0))
    assert t.global_wm is None
    t.observe(ev(4_000, 10_200, partition=1))
    assert t.global_wm == 3_000


def test_idle_partition_leaves_the_minimum_until_its_next_event():
    t = PartitionedWatermark([0, 1], lambda: FixedBound(0), idle_ms=30_000)
    t.observe(ev(1_000, 1_000, partition=0))
    t.observe(ev(1_000, 1_100, partition=1, offset=0))
    t.observe(ev(50_000, 31_000, partition=0, offset=1))
    assert t.global_wm == 1_000
    t.on_tick(31_100)  # partition 1 silent for 30_000 ms
    assert t.is_idle(1)
    assert t.global_wm == 50_000
    assert t.pinner() == 0


def test_idle_partition_rejoining_with_old_events_does_not_move_anything_back():
    t = PartitionedWatermark([0, 1], lambda: FixedBound(0), idle_ms=10_000)
    t.observe(ev(1_000, 1_000, partition=1))
    t.observe(ev(100_000, 11_500, partition=0))
    t.on_tick(12_000)
    assert t.global_wm == 100_000
    t.observe(ev(2_000, 13_000, partition=1, offset=1))
    assert not t.is_idle(1)
    assert t.partition_wm(1) == 2_000
    assert t.global_wm == 100_000


def test_pinner_is_the_lowest_partition_watermark_with_lowest_id_on_ties():
    t = PartitionedWatermark([0, 1, 2], lambda: FixedBound(0))
    assert t.pinner() is None
    t.observe(ev(500, 1, partition=2))
    t.observe(ev(500, 2, partition=1))
    t.observe(ev(900, 3, partition=0))
    assert t.pinner() == 1


def test_strategy_spec_labels_and_order():
    assert StrategySpec.fixed(5_000).label == "fixed bound=5s"
    assert StrategySpec.quantile(0.995, 300_000).label == "quantile q=0.995 horizon=5m"
    assert StrategySpec.fixed(5_000).sort_key < StrategySpec.quantile(0.5, 1).sort_key
