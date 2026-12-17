You are the defender for period {k} of the adversarial steering loop in this repository. Follow
docs/defender-mandate.md exactly; it overrides anything below.

Inputs for this period (all under {dir}):
- Autofit reports: autofit-report-<session>.html for these sessions: {sessions}
  ("fidelity" = real holdout vs steered synthetic; "drift" = real period vs previous real period).
- base_steering.toml: the merged steering this period ran with.

Do this:
1. Read both reports. A finding that also wins in the drift session is drift, not synthesis error.
2. Diagnose on the train-only split only (never open hold_* or disc_* files):
   .venv/bin/python scripts/steering_diagnose.py steering.toml --period {k} --pairs
   and, only if a finding points at specific columns, the per-column table:
   .venv/bin/python scripts/steering_validate.py steering.toml --base {dir}/base_steering.toml --per-column
3. Make the weakest sufficient change in the allowed paths: steering.toml entries first ([[history]] for missing
   inputs, [[target]] for smooth persistence or co-movement, [[referee]] for every finding answered), a new
   template or a mechanism change only when no entry fits. Set [meta] period = {k}. Add tests for any code.
4. Run the tests: .venv/bin/python -m pytest tests/steer tests/test_sequential.py tests/test_day3_prep.py tests/test_select_dcr_balanced.py tests/test_tabpfn_hybrid.py -q
5. Run the gate: .venv/bin/python scripts/steering_validate.py steering.toml --base {dir}/base_steering.toml --summary {dir}/gate_draft.md
   If base_steering.toml or your change has [generator] engine = "tabpfn", every arm costs ~1.3M TabPFN tokens per seed:
   add --synth-seeds 42 to that command, and do not run it more than twice in total.
   If it fails, find the cause (check accuracy per column before blaming the steering) and fix or narrow the change.
6. Write the PR body to {dir}/pr.md with the sections the mandate requires, and append the period's entry to
   docs/day3-decisions.md. Report numbers as measured; mark conjectures.
Do not commit, push or open a PR; the loop script does that only when asked.
