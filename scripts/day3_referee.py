"""Fixed referee: plain TabPFN-4 classifier (no agent), stratified 8-fold CV AUC on a day3 table.
Same judge for both arms and for drift tables. Uses the TabPFN API (TABPFN_TOKEN): ~96k tokens/table.

    uv run --no-project --with tabpfn-client --with scikit-learn python scripts/day3_referee.py \
        day3/disc_control_1.csv [more.csv ...]

Label column = is_real or is_new. Autofit-discovered features get added here as frozen code
once they exist (none yet).
"""
import os
import sys

# second API key: TABPFN_KEY=2 uses TABPFN_TOKEN_2 (fish universal var, never in the repo)
if os.environ.get("TABPFN_KEY") == "2":
    os.environ["TABPFN_TOKEN"] = os.environ["TABPFN_TOKEN_2"]

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

FOLDS = 8


def tabpfn_auc(table: pd.DataFrame) -> float:
    """8-fold CV AUC of plain TabPFN on a labelled day3 table (is_real or is_new). ~12k tokens a fold."""
    from tabpfn_client import TabPFNClassifier

    d = table.copy()
    label = "is_real" if "is_real" in d else "is_new"
    y = d.pop(label).to_numpy()
    X = d.drop(columns="group_id", errors="ignore")
    oof = np.empty(len(y))
    for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(X, y):
        clf = TabPFNClassifier().fit(X.iloc[tr], y[tr])  # server default model
        oof[te] = clf.predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, oof)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        d = pd.read_csv(path)
        print(f"{path}: AUC = {tabpfn_auc(d):.4f}  (n={len(d)})")
