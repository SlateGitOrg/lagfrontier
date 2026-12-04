import json
import re

from typer.testing import CliRunner

from lagfrontier.cli import app
from lagfrontier.gen import read_jsonl

runner = CliRunner()
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def text(result) -> str:
    return " ".join(ANSI.sub("", result.output).split())


def test_sweep_json_has_frontier_and_chosen():
    result = runner.invoke(app, ["sweep", "--seed", "7", "--slo", "0.995", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "frontier" in data and "chosen" in data
    assert data["chosen"]["completeness"] >= 0.995
    assert data["chosen"] in data["frontier"]


def test_sweep_text_has_header_and_chosen_line():
    result = runner.invoke(app, ["sweep", "--seed", "7", "--slo", "0.995"])
    assert result.exit_code == 0, result.output
    out = text(result)
    assert "strategy completeness after_shift p50_ms p95_ms frontier" in out
    assert re.search(r"chosen for SLO 0\.995: fixed bound=\d+s \(completeness 0\.99\d+", out)


def test_sweep_exits_non_zero_when_no_configuration_meets_the_slo():
    result = runner.invoke(app, ["sweep", "--seed", "7", "--slo", "1.1"])
    assert result.exit_code == 1
    assert "none" in text(result)


def test_sweep_json_exits_non_zero_when_no_configuration_meets_the_slo():
    result = runner.invoke(app, ["sweep", "--seed", "7", "--slo", "1.1", "--json"])
    assert result.exit_code == 1
    data = json.loads(result.output)
    assert data["chosen"] is None and data["frontier"]


def test_run_prints_scores():
    result = runner.invoke(
        app, ["run", "--strategy", "fixed", "--bound-s", "5", "--seed", "7", "--idle-s", "30"]
    )
    assert result.exit_code == 0, result.output
    out = text(result)
    assert "strategy: fixed bound=5s" in out
    assert "completeness after shift:" in out
    assert "emission latency ms: p50" in out


def test_pins_table_lists_every_partition():
    result = runner.invoke(app, ["pins", "--seed", "7", "--from-min", "70", "--to-min", "120"])
    assert result.exit_code == 0, result.output
    out = text(result)
    assert "partition pin_share" in out
    rows = re.findall(r"\b([0-7]) (\d\.\d{3})\b", out)
    assert [int(p) for p, _ in rows] == list(range(8))


def test_generate_writes_a_replayable_log(tmp_path):
    path = tmp_path / "log.jsonl"
    result = runner.invoke(app, ["generate", "--seed", "7", "--out", str(path)])
    assert result.exit_code == 0, result.output
    events = read_jsonl(path)
    assert f"wrote {len(events)} events" in text(result)
    replay = runner.invoke(app, ["run", "--strategy", "quantile", "--log", str(path)])
    assert replay.exit_code == 0, replay.output
    assert f"events: {len(events)}" in text(replay)


def test_unknown_strategy_is_rejected():
    result = runner.invoke(app, ["run", "--strategy", "nope"])
    assert result.exit_code != 0
