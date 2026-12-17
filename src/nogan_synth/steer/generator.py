"""`[generator]` in steering.toml: which engine generates the data, and its options (a defender lever).

    [generator]
    engine = "tabpfn"            # "tree" (default: SequentialAutoregressiveSynthesizer) or "tabpfn" (tabpfn_seq.py)
                                 # tree accepts only length_feature
    late_weight = 1.0            # tabpfn: weight sparse late step positions up
    prior_match = false          # tabpfn: per-step prior-shift of the draws
    length_feature = true        # tabpfn: condition every draw on the group's total length
    softmax_temperature = 1.0    # tabpfn: TabPFNClassifier temperature
    reason = "..."
    source = "..."

History features and target transforms are tree-engine levers; with engine = "tabpfn" they are ignored
(TabPFN conditions on raw lags). A tabpfn arm costs ~1.2M TabPFN API tokens per synth seed.
"""
import tomllib
from pathlib import Path

TABPFN_OPTS = {"late_weight", "prior_match", "lags", "length_feature"}
MODEL_OPTS = {"softmax_temperature", "n_estimators", "average_before_softmax"}
TREE_OPTS = {"length_feature"}


def load_generator(path: str | Path | None) -> tuple[str, dict]:
    if not path:
        return "tree", {}
    g = tomllib.loads(Path(path).read_text()).get("generator", {})
    engine = g.get("engine", "tree")
    opts = {k: v for k, v in g.items() if k not in ("engine", "reason", "source")}
    unknown = set(opts) - (TREE_OPTS if engine == "tree" else TABPFN_OPTS | MODEL_OPTS)
    if unknown or engine not in ("tree", "tabpfn"):
        raise ValueError(f"[generator]: engine {engine!r} with options {sorted(opts)} not supported")
    kw = {k: v for k, v in opts.items() if k in TABPFN_OPTS}
    if model := {k: v for k, v in opts.items() if k in MODEL_OPTS}:
        kw["model_kwargs"] = model
    return engine, kw
