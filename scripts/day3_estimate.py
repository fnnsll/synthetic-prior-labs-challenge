"""Quote TabPFN API tokens for one Autofit experiment on a day3 discriminator table.
Sends only row/column counts (tabpfn_client.estimate_cost); consumes no quota. Needs a token
(TABPFN_TOKEN or a saved login).

    uv run --no-project --with tabpfn-client python scripts/day3_estimate.py day3/disc_n500.csv
"""
import os
import sys

# second API key: TABPFN_KEY=2 uses TABPFN_TOKEN_2 (fish universal var, never in the repo)
if os.environ.get("TABPFN_KEY") == "2":
    os.environ["TABPFN_TOKEN"] = os.environ["TABPFN_TOKEN_2"]

import pandas as pd
from tabpfn_client import estimate_cost, get_api_usage

FOLDS = 8  # Autofit default CV (docs: grouped-data page); assumed same for plain CV
DAILY = 5_000_000  # free-tier daily tokens (docs.priorlabs.ai/api/metering, 2026-12-10)

d = pd.read_csv(sys.argv[1]).drop(columns=["group_id", "is_real"])
n = len(d)
test = n // FOLDS
fold = estimate_cost(d.iloc[: n - test], d.iloc[:test], model_version="v4")
per_exp = fold.estimated_cost * FOLDS
print(fold)
print(f"per fold {fold.estimated_cost:,}  per experiment ~{per_exp:,}  "
      f"experiments/day ~{DAILY // per_exp}")
print(get_api_usage())
