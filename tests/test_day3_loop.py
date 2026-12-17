"""day3_loop.py: stages run in order, done stages are skipped on resume, --force redoes one."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import day3_loop as loop  # noqa: E402


def test_order_resume_force(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(loop, "ROOT", tmp_path)
    monkeypatch.setenv("TABPFN_TOKEN", "x")
    for s in loop.STAGES:
        monkeypatch.setattr(loop, s, (lambda name: lambda k, st, *a: ran.append(name))(s))
    monkeypatch.setattr(sys, "argv", ["x", "7"])
    loop.main()
    assert ran == loop.STAGES == ["prep", "adversary", "defend", "gate", "compare"]
    loop.main()  # resume: nothing left to do
    assert ran == loop.STAGES
    monkeypatch.setattr(sys, "argv", ["x", "7", "--only", "gate", "--force"])
    loop.main()
    assert ran == loop.STAGES + ["gate"]


def test_comparison_md_has_every_arm_and_deltas():
    import pandas as pd

    t = pd.DataFrame({"auc_base": [0.95, 0.68], "auc_ref": [0.99, 0.73], "tabpfn": [0.9996, 0.784],
                      "accuracy": [0.890, 0.906], "dcr_share": [0.52, 0.51], "privacy_ok": [0.5, 1.0]},
                     index=pd.Index(["bare", "merged"], name="arm"))
    state = {"autofit": {"fidelity": dict(session="s1", baseline=0.786, best=0.792, best_experiment="e",
                                          best_description="d")}, "gate_passed": True}
    md = loop.comparison_md(5, t, state, loop.NAMES)
    assert "| tree, no steering | 0.950" in md and "| merged steering | 0.680" in md
    assert "TabPFN judge -0.216" in md and "accuracy +0.016" in md
    assert "| fidelity (s1) | 0.786 | 0.792 |" in md and "PASS" in md


def test_agents_need_anthropic_key_unless_login(monkeypatch):
    import pytest

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(loop, "CLAUDE_LOGIN", False)
    with pytest.raises(SystemExit):
        loop.claude_env()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert loop.claude_env()["ANTHROPIC_API_KEY"] == "k"
    monkeypatch.setattr(loop, "CLAUDE_LOGIN", True)
    assert "ANTHROPIC_API_KEY" not in loop.claude_env()


def test_gate_arm_cache_hits_and_invalidates(tmp_path, monkeypatch):
    import pandas as pd
    import steering_validate as sv

    calls = []

    def fake_synth(fit, n, seed, **kw):
        calls.append(seed)
        return fit.head(n), 7, fit.head(n)

    monkeypatch.setattr(sv, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(sv.prep, "synth", fake_synth)
    fit = pd.DataFrame({sv.prep.GROUP_COL: ["a", "b", "c"], "x": [1, 2, 3]})
    cfg = tmp_path / "s.toml"
    cfg.write_text("[meta]\nperiod = 4\n")
    first = sv.cached_synth(cfg, 4, 42, fit, 2)
    again = sv.cached_synth(cfg, 4, 42, fit, 2)
    assert calls == [42] and again[0].equals(first[0]) and again[2].equals(first[2])
    cfg.write_text("[meta]\nperiod = 4\n# changed\n")
    sv.cached_synth(cfg, 4, 42, fit, 2)
    sv.cached_synth(cfg, 4, 7, fit, 2)
    assert calls == [42, 42, 7]
