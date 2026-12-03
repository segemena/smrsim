# Numerical figures

Run from the repository root after `pip install -e ".[dev]"`:

```
python paper/figures/make_all.py
python paper/figures/make_dysn_ramps.py
```

Each `make_*.py` imports a scenario from the shipped `validation/` scripts and writes a vector PDF beside itself. `style.py`, `_natural.py` and `_sg_steps.py` supply shared styling and scenarios. A full run takes several minutes. The script docstrings identify the scenario and comparison data.

The tracked PDFs contain the numerical result figures. Four of them are figures of the paper's Supplementary Material: `core_rod_step` and `pzr_disturbances` (the isolated reactor core and pressurizer), `natural_tfw` (the feedwater temperature step on the coupled plant) and `natural_heater` (the heater pulse). In the figures of the coupled plant the black line is the stored run of the original Simulink model of the 2016 study (`reference/arda2016_simulink_runs.csv`), drawn as a change from its own initial state; its feedwater flow rate is held, where the three variants let the feedwater follow the steam flow. Four manuscript schematics are separate TikZ drawings and are not included in this numerical reproduction package. Manuscript source and the private research notes are also outside this export.

The comparison figures distinguish shipped parameters from alternative assignments. In the DYSN ramps, compare the matched-coefficient curves with the published-code markers; the shipped-coefficient curve is a sensitivity case.
