import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import steering_guard as g  # noqa: E402


def test_allowed_paths_pass_and_others_fail():
    assert g.violations(["steering.toml", "src/nogan_synth/steer/history_features.py"]) == []
    bad = g.violations(["src/nogan_synth/resample.py"])
    assert bad == ["outside allowed paths: src/nogan_synth/resample.py"]


def test_hold_pattern():
    assert g.HOLD_PATTERN.search('pd.read_csv("day3/hold_3.csv")')
    assert not g.HOLD_PATTERN.search("def history(df):")
