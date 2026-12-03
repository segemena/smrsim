# smrsim — a nonlinear dynamic model of a natural-circulation integral pressurized water reactor

`smrsim` is the Python model behind *A nonlinear dynamic model of a natural-circulation
integral pressurized water reactor: three design variants and an open benchmark* (S. E. Arda,
manuscript prepared for *Progress in Nuclear Energy*). It re-derives the
lumped-parameter model of Arda & Holbert, *Prog. Nucl. Energy* 91 (2016) 116-131, re-baselines
it on the two design states that NuScale's licensing applications document, and provides the scripts for the paper's numerical tables and figures.

This is version 1.0.0, the version of the paper. It is archived at
[doi:10.5281/zenodo.24489292](https://doi.org/10.5281/zenodo.24489292).

- **Three parameter variants**, side by side and never aliased: `PLANT_DISSERTATION` /
  `PLANT_MATLAB_2016` (the 2016 model, 160 MWt as described in 2013-2014), `PLANT_DCA2020`
  (the certified 160 MWt module, FSAR Rev. 5) and `PLANT_US460` (the 250 MWt module of the
  standard design approval, FSAR Rev. 2).
- **The model**: point kinetics (one or six delayed-neutron groups, Xe-135 / I-135), a core with
  one fuel and two coolant lumps and a quasi-steady natural-circulation momentum balance, riser and
  downcomer lags, a three-region moving-boundary helical-coil steam generator with
  IAPWS-IF97 properties evaluated live, a two-region pressurizer with a non-equilibrium vapor
  space, the steam valve and a turbine model. 20 states in the 2016 variant, 29 in the two
  later ones. SI units throughout.
- **Every parameter has a provenance code** (printed / read from a figure / derived /
  assumed) in the paper's Appendix A and in the preset docstrings.

## Scope

The benchmark covers the paper's tested cases of the plant without control. It does not establish a continuous validated operating envelope. The disturbance set comprises the isolated-component steps of the 2016 study and the coupled plant's natural
response (reactivity, feedwater temperature, heater and steam-valve steps; the three slow
ramps compared with RELAP5 and the DYSN model). No controller is represented: each input is
held at its value or moved as the case states. The feedwater flow follows the steam flow, as
the printed 2016 assumptions state, in the isolated steam generator cases (Sec. 4 of the paper, which
also gives one result with the feedwater flow fixed: the step in the primary inlet
temperature) and in the natural-response cases (Sec. 5.1); the three ramps of Sec. 5.2 hold
or ramp it as an input, as the compared codes do, and the scripts that compare with the 2016
results also run it held or with the steam flow imposed, as each states. The four
uncontrolled runs of the original Simulink model of the 2016 study are in
`reference/arda2016_simulink_runs.csv` (SI units; the file's header says what it holds): the
figures of the coupled plant draw them, and `validation/validate_plant_stored_runs.py` compares
the 2016 code with them and evaluates the turbine fits of that model against the turbine
equation of the paper. The feedwater temperature step is 15 deg F (8.33 K), inferred from the
stored run and from the files of that model; its size is not stored with the run. The
2016 paper prints it as 7.425 K. The plant model
carries **no trip logic**, no turbine bypass and no multi-module header; controllers, load
following and model-predictive control are the subject of later work.

## Install

```
pip install -e ".[dev]"      # package + matplotlib, pytest, ruff, pyXSteam (the 2016 steam table, for two validation scripts)
```

Python >= 3.10; the runtime dependencies are `numpy`, `scipy` and `iapws` only.

## Use

```python
from smrsim import PLANT_US460, Plant

plant = Plant(PLANT_US460)
x0, u0, plant = plant.steady_state()  # the 250 MWt design point, rhs == 0
t, X = plant.simulate(x0, lambda t: u0, 300.0)  # 300 s at rest (BDF)
print(dict(zip(plant.state_names, X[-1])))
```

Every component (`ReactorCore`, `Pressurizer`, `SteamGenerator`, `Plant`)
exposes `nx, nu, state_names, input_names, rhs(t, x, u), steady_state(...)`, `simulate(...)`
(scipy BDF; `t_breaks=` restarts the integration at input events) and `simulate_euler(...)`
(fixed step, for the MATLAB comparison). Parameters are frozen dataclasses with named presets;
`with_(...)` returns a modified copy. The design-point data of the two later variants (the
100 % point, the part-load flow ladder, the programs, the operating envelope) are in
`smrsim/design_points.py`; the two non-public closures (loop resistance, heat-transfer
multiplier) are fitted to the cited point by `smrsim/calibrate.py`.

## Check

```
ruff check . && ruff format --check .
pytest -m "not slow and not regression"   # the fast suite (minutes)
pytest                                    # adds the slow ladders and the MATLAB regressions (~30 min)
```

The `validation/` scripts are the paper's result scripts; each prints its report and writes a
PNG beside itself (the tracked PNGs are the shipped runs):

```
python validation/validate_core.py                   # Sec. 4: the isolated core against the 2016 MATLAB loop
python validation/validate_pressurizer.py            # Sec. 4: the pressurizer (needs pyXSteam)
python validation/validate_sg_matlab.py              # Sec. 4: the steam generator, 2016 code path
python validation/validate_sg_steady.py              # the SG steady state
python validation/validate_sg_full.py                # the SG full model, the 2016 cases
python validation/validate_plant_matlab.py           # the coupled plant against Complete_Model_Code_3.m (needs pyXSteam)
python validation/validate_plant_steady.py           # the coupled steady state and its envelope
python validation/validate_plant_full.py             # the 2016 transients, eigenvalues, the 4.5.1 baseline
python validation/validate_plant_dca.py              # Sec. 3: the DCA-2020 point, fits, flow ladders; its eigenvalues (the modes: Sec. S6 of the Supplementary Material)
python validation/validate_plant_us460.py            # Sec. 3: the US460 point, ladders, the +12 % step, the power coefficient
python validation/validate_components_dca_us460.py   # Sec. 4: the isolated SG cases on both later variants; the isolated core and pressurizer cases (Sec. S5 of the Supplementary Material, summarized in Sec. 4)
python validation/validate_plant_natural.py          # Sec. 5.1: the four 2016 disturbances on the three variants, uncontrolled
python validation/validate_plant_secondary.py        # the 2016 variant under three steam / feedwater boundary conditions, beside both columns of the 2016 Table 5; the 2016 code path with the feedwater held; the mechanical power of the feedwater temperature step on two bases
python validation/validate_plant_stored_runs.py      # the 2016 code with the feedwater held against the stored runs of the original Simulink model over 300 s; the size of the feedwater step; the pressurizer pressure; the turbine fits of that model against the turbine equation of the paper
python validation/validate_plant_dca_dysn.py         # Sec. 5.2: the three DYSN / RELAP5 ramps on DCA-2020
python validation/validate_d16_void_dp.py            # the SG pressure-derivative term on / off (Supplementary Material); --storage: the six inventory numbers of Sec. 2.4.8
```

`paper/tables/make_*.py` and `paper/figures/make_*.py` regenerate the number-bearing tables
(as LaTeX fragments) and the figures of the paper and of its Supplementary Material from
these scripts; `paper/figures/make_all.py` runs every figure. The four `tests/test_*_cited_numbers.py` modules hold the published numbers
of the models the paper compares with (INL Modelica 2019, HZDR ATHLET 2024, DYSN 2024,
Mahboub Rad 2026), each with its citation; `tests/test_regression_matlab.py` asserts the
2016 code-path reproduction to a relative deviation below 1e-4.

The MATLAB comparisons verify implementation. Full-power and 50-percent flow fits are calibration; remaining flow rows and external code comparisons supply additional numerical evidence. No measured plant-transient validation is supplied. Primary spray mass accounting is internal, while surge/spray thermal transport remains approximate. The sharp-surge descriptor is supported; the smooth surge switch requires direct simulation without primary compressibility. The pressurizer of the two later variants uses an assumed interface relaxation time (30 s), and the steam generator model is defined only while each of its three regions has a positive length (the code raises `SGDomainError` below 0.01 m); Sec. 6 of the paper gives both limits.

## Design data and 2016 material

The design data of the DCA-2020 and US460 variants are the public safety analysis reports
(NuScale Final Safety Analysis Report, Rev. 5, 2020; US460 FSAR, Rev. 2, 2025), available
from the NRC's ADAMS document system under the accession numbers in the paper's reference
list; they are not redistributed. `reference/papers/README.md` links every compared paper by
DOI or open-access URL. `reference/matlab/` (the 2016 MATLAB scripts) and
`reference/dissertation.txt` (the text of the author's 2016 ASU dissertation) are the
author's own and are provided for provenance under the same licence as the package.

## Citing

Cite the software by its archived version, 1.0.0, doi:10.5281/zenodo.24489292 (`CITATION.cff` has the
record), and cite the paper once it is published; until then the model lineage is Arda &
Holbert (2016), doi:10.1016/j.pnucene.2016.03.033.

## Licence

MIT, see `LICENSE`.
