# Numerical tables

Run the generators from the repository root after `pip install -e ".[dev]"`:

```
python paper/tables/make_params.py
python paper/tables/make_steady_state.py
python paper/tables/make_modes.py
python paper/tables/make_stored_runs.py
```

The scripts write LaTeX fragments beside themselves. They import `smrsim`, `validation/` and the four shipped model-comparison cited-number test modules; no private study notes are required. Compiling a fragment as a standalone PDF needs an appropriate LaTeX wrapper; the manuscript wrapper is not distributed here.

| Generator | Output |
|---|---|
| `make_params.py` | The five `params_*.tex` parameter tables, with provenance codes |
| `make_steady_state.py` | `steady_point.tex`, `steady_models.tex`, `steady_flow.tex` |
| `make_modes.py` | `modes.tex`, eigenvalues and participation-based groupings (a table of the paper's Supplementary Material) |
| `make_stored_runs.py` | `stored_runs.tex` and `stored_pressure.tex`: the 2016 code against the stored runs of the original Simulink model of the 2016 study (`reference/arda2016_simulink_runs.csv`), tables of the paper's Supplementary Material |

Provenance codes are [P] printed, [F] read from a figure, [D] derived and [A] assumed. Fits at 100 and 50 percent power are calibration conditions; the remaining flow rows are unused checks. Published model comparisons are numerical evidence, not measured plant validation.
