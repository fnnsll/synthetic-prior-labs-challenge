"""Steering: the code a steering PR changes in response to adversary (Autofit) findings.

- history_features.py -- conditioning context for the synthesizer (functions of past rows only)
- steering.toml (repo root) -- which features are on, with reason and source finding
A steering PR may also change the synthesizer mechanism itself (sequential.py) and data prep;
every change carries its rationale and a test (tests/steer/).
"""
from .history_features import TEMPLATES, HistoryFeature, load_history_features

__all__ = ["TEMPLATES", "HistoryFeature", "load_history_features"]
