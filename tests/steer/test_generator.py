import pytest

from nogan_synth.steer.generator import load_generator


def test_load_generator(tmp_path):
    p = tmp_path / "s.toml"
    assert load_generator(None) == ("tree", {})
    p.write_text("[meta]\nperiod = 4\n")
    assert load_generator(p) == ("tree", {})
    p.write_text('[generator]\nengine = "tabpfn"\nlate_weight = 1.0\nsoftmax_temperature = 0.8\nreason = "r"\n')
    assert load_generator(p) == ("tabpfn", {"late_weight": 1.0, "model_kwargs": {"softmax_temperature": 0.8}})
    p.write_text('[generator]\nengine = "tree"\nlength_feature = true\n')
    assert load_generator(p) == ("tree", {"length_feature": True})
    for bad in ('engine = "gan"', 'engine = "tree"\nlate_weight = 1.0', 'engine = "tabpfn"\nfoo = 1'):
        p.write_text("[generator]\n" + bad + "\n")
        with pytest.raises(ValueError):
            load_generator(p)
