import pytest

from lagfrontier.engine import RunResult, simulate
from lagfrontier.frontier import DEFAULT_IDLE_MS, default_grid, sweep_dataset
from lagfrontier.gen import Dataset, generate
from lagfrontier.watermarks import StrategySpec

SEED = 7


@pytest.fixture(scope="session")
def ds() -> Dataset:
    return generate(SEED)


@pytest.fixture(scope="session")
def runs(ds: Dataset) -> dict[StrategySpec, RunResult]:
    """Every grid strategy over the seeded log, with the default 30 s idle timeout."""
    return {s: simulate(ds.events, s, idle_ms=DEFAULT_IDLE_MS) for s in default_grid()}


@pytest.fixture(scope="session")
def rows(ds: Dataset):
    return sweep_dataset(ds)
