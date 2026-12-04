import json

from lagfrontier.frontier import (
    SweepRow,
    choose,
    default_grid,
    dominates,
    pareto,
    sweep_dataset,
    sweep_report,
)
from lagfrontier.gen import generate
from lagfrontier.metrics import nearest_rank, pin_share
from lagfrontier.watermarks import StrategySpec


def test_grid_is_the_documented_sweep():
    grid = default_grid()
    assert [s.bound_ms for s in grid if s.name == "fixed"] == [
        1_000,
        2_000,
        5_000,
        10_000,
        30_000,
        60_000,
        120_000,
    ]
    quantiles = [(s.q, s.horizon_ms) for s in grid if s.name == "quantile"]
    assert sorted(quantiles) == sorted(
        (q, h) for q in (0.99, 0.995, 0.999) for h in (60_000, 300_000, 900_000)
    )


def test_no_frontier_point_is_dominated_and_every_other_point_is(rows):
    frontier = [r for r in rows if r.on_frontier]
    others = [r for r in rows if not r.on_frontier]
    assert frontier and others
    for f in frontier:
        assert not any(dominates(o, f) for o in rows)
    for r in others:
        assert any(dominates(f, r) for f in frontier)


def test_pareto_handles_ties_and_strict_dominance(rows):
    a = rows[0]
    twin = SweepRow(StrategySpec.fixed(1), a.score)
    flagged = pareto([a, twin])
    assert [r.on_frontier for r in flagged] == [True, True]  # identical points do not dominate
    worse = SweepRow(StrategySpec.fixed(2), rows[-1].score)
    assert dominates(rows[-1], a) is False
    assert not dominates(worse, worse)


def test_choose_matches_a_brute_force_scan(rows):
    for slo in (0.99, 0.995, 0.998, 0.9995):
        best = None
        for r in rows:
            if r.completeness < slo:
                continue
            key = (r.p95_ms, r.spec.name, tuple(sorted(r.spec.params.items())))
            if best is None or key < best[0]:
                best = (key, r)
        picked = choose(rows, slo)
        assert (picked is None) == (best is None)
        if picked is not None:
            assert picked.spec == best[1].spec


def test_choose_breaks_ties_by_name_then_parameters(rows):
    base = rows[0]
    a = SweepRow(StrategySpec.quantile(0.99, 60_000), base.score)
    b = SweepRow(StrategySpec.fixed(7_000), base.score)
    c = SweepRow(StrategySpec.fixed(3_000), base.score)
    assert choose([a, b, c], 0.0).spec == c.spec
    assert choose([a, b], 0.0).spec == b.spec  # "fixed" sorts before "quantile"
    assert choose(rows, 1.1) is None


def test_chosen_configuration_for_the_default_slo(rows):
    picked = choose(rows, 0.995)
    assert picked is not None
    assert picked.completeness >= 0.995
    assert all(r.p95_ms >= picked.p95_ms for r in rows if r.completeness >= 0.995)
    assert picked.on_frontier


def test_same_seed_gives_byte_identical_sweep_json_and_another_seed_changes_the_count(ds, rows):
    first = json.dumps(sweep_report(rows, 0.995, 7, 30_000), sort_keys=True)
    again = generate(7)
    second = json.dumps(sweep_report(sweep_dataset(again), 0.995, 7, 30_000), sort_keys=True)
    assert first == second
    assert len(generate(8).events) != len(ds.events)


def test_report_has_frontier_and_chosen(rows):
    report = sweep_report(rows, 0.995, 7, 30_000)
    assert set(report) == {"seed", "slo", "idle_ms", "rows", "frontier", "chosen"}
    assert len(report["rows"]) == 16
    assert all(r["frontier"] for r in report["frontier"])
    assert report["chosen"]["label"] == choose(rows, 0.995).spec.label


def test_nearest_rank_percentiles():
    values = list(range(1, 101))
    assert nearest_rank(values, 50) == 50
    assert nearest_rank(values, 95) == 95
    assert nearest_rank([7], 95) == 7


def test_pin_share_of_an_empty_range_is_empty(runs):
    run = next(iter(runs.values()))
    assert pin_share(run, 10**12, 10**12 + 1) == {}
