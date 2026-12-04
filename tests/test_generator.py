import numpy as np

from lagfrontier.gen import MINUTE_MS as M
from lagfrontier.gen import generate, read_jsonl, truth_counts, write_jsonl


def test_size_and_shape(ds):
    assert 48_000 <= len(ds.events) <= 53_000
    assert {e.partition for e in ds.events} == set(range(8))
    assert len({e.zone for e in ds.events}) == 24
    assert {e.kind for e in ds.events} == {"order", "courier"}
    assert all(0 <= e.event_ms < 120 * M and e.arrival_ms >= e.event_ms for e in ds.events)


def test_replay_log_is_totally_ordered_by_arrival_partition_offset(ds):
    keys = [e.sort_key for e in ds.events]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)


def test_offsets_count_arrivals_within_each_partition(ds):
    for p in range(8):
        offsets = [e.offset for e in ds.events if e.partition == p]
        assert offsets == list(range(len(offsets)))


def test_zones_belong_to_one_partition(ds):
    owner: dict[str, int] = {}
    for e in ds.events:
        assert owner.setdefault(e.zone, e.partition) == e.partition
    assert sorted(set(owner.values())) == list(range(8))


def test_partition_seven_is_quiet_from_minute_40_to_66(ds):
    quiet = [e for e in ds.events if e.partition == 7 and 40 * M <= e.event_ms < 66 * M]
    assert quiet == []
    busy = [e for e in ds.events if e.partition == 7 and 66 * M <= e.event_ms < 70 * M]
    assert 150 <= len(busy) <= 280


def test_partition_seven_gateway_flushes_minutes_66_to_70_at_minute_70_oldest_first(ds):
    flush = [e for e in ds.events if e.partition == 7 and 66 * M <= e.event_ms < 70 * M]
    assert all(70 * M <= e.arrival_ms < 70 * M + 2_000 for e in flush)
    assert [e.event_ms for e in flush] == sorted(e.event_ms for e in flush)
    outage = [e for e in ds.events if e.partition == 7 and 40 * M <= e.arrival_ms < 70 * M]
    assert outage == []


def _delays(ds, partition, lo_min, hi_min):
    return np.array(
        [
            e.arrival_ms - e.event_ms
            for e in ds.events
            if e.partition == partition and lo_min * M <= e.event_ms < hi_min * M
        ]
    )


def test_regime_shift_moves_partitions_3_and_5_to_a_worse_network(ds):
    for p in (3, 5):
        before, after = _delays(ds, p, 0, 60), _delays(ds, p, 60, 120)
        assert np.median(before) < 800
        assert 2_200 < np.median(after) < 4_200
        assert (before >= 20_000).mean() < 0.01
        assert (after >= 20_000).mean() > 0.03
    calm = _delays(ds, 0, 60, 120)
    assert np.median(calm) < 800 and (calm >= 20_000).mean() < 0.01


def test_truth_counts_cover_every_event(ds):
    assert sum(ds.truth.values()) == len(ds.events)
    assert ds.truth == truth_counts(ds.events)


def test_same_seed_same_log_and_other_seed_changes_the_count(ds):
    again = generate(7)
    assert again.events == ds.events
    assert len(generate(8).events) != len(ds.events)


def test_jsonl_round_trip(tmp_path, ds):
    path = tmp_path / "log.jsonl"
    head = ds.events[:500]
    write_jsonl(head, path)
    assert read_jsonl(path) == head
