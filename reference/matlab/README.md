# 2016 MATLAB scripts — index

The original scripts behind Arda & Holbert (2016) and the ASU dissertation. **Read-only
provenance**: they are the evidence that the Python port reproduces the 2016 model, and they
are cited in the paper's reproducibility appendix. Nothing in `smrsim/`, `tests/` or
`validation/` opens these files programmatically — they are transcribed by hand into the
validation scripts on purpose (a validation reference must not import the thing it validates).

Do not delete superseded files: the development history is how several of the discrepancies
in `docs/DISCREPANCIES.md` were identified. Do not edit any of them.

Status: **authoritative** (the port is validated against it) · **superseded** (an earlier
build, kept for provenance) · **plotting** (post-processing for the Simulink models. Until
2026-11-28 the `.slx` files were taken as lost; the author found them on that day. They are
his and are not part of the public release; the stored runs of the four uncontrolled cases of
the 2016 paper are in `reference/arda2016_simulink_runs.csv`, in SI units).

## Authoritative

| File | What it is | Used by |
|---|---|---|
| `Complete_Model_Code_3.m` | Whole plant, forward-Euler loop, US units. The reference for the coupled equations, the initial conditions and the SG inverse matrix `ind` at 100 % power. | `validation/validate_plant_matlab.py`; `PLANT_MATLAB_2016` |
| `Reactor_Core_code_3.m` | Isolated core, constant cp, same initial values as `_code_2`. | `smrsim/core.py`, `validation/validate_core.py` |
| `pressurizer2.m` | Isolated pressurizer, "approach 2". | `smrsim/pressurizer.py`, `validation/validate_pressurizer.py` |
| `Steam_Generator_4.m` + `Steam_Generator_4_call.m` | Final isolated SG with the literal `ind` matrix. The call script runs the +5 Btu/lb feedwater step from t = 0 (`D21`). | `validation/validate_sg_matlab.py` |
| `New.m` | SG steady-state heat balance in SI (Appendix B). Its own balance does not close (`D19`). | `validation/validate_sg_steady.py` |
| `Temperature_Profile.m` | Plots the `New.m` primary/metal/secondary profile (Fig. 4.13). | `temperature_profile()` arrays |
| `Reactor_Core_NuScale.m` | Fuel-to-coolant heat-transfer parameter calculation (Appendix A). Source of the 11,252 kg fuel mass that conflicts with the code (`D1`). | Table A.1 cross-check |
| `Steam_Generator_NuScale.m` | SG steady-state heat-transfer calculation in US units — the US counterpart of `New.m`, with slightly different heat-balance inputs. | Appendix B cross-check |

## Superseded (development history)

| File(s) | What it is |
|---|---|
| `Complete_Model_Code.m`, `_2.m` | Earlier plant builds preceding `_3`. |
| `Reactor_Core_code.m`, `_2.m` | Earlier core builds (constant vs non-constant cp). |
| `Reactor_Core.m` + `Reactor_Core_call.m` | ode45 function/driver form of the core (external reactivity 0.01). |
| `Reactor_Core_Tin.m` + `Reactor_Core_Tin_call.m` | Same, with zero external reactivity, driven by an inlet-temperature change. |
| `SG_lsim.m` … `SG_lsim_5.m` | Successive builds of the 10x10 `z` matrix that became `ind`. `_2` feeds the "complete_model" Simulink; `_3` adds primary flow as an input; `_4` uses the primary-temperature relation; `_5` is the last, and is **superseded** by the final `ind` in `Steam_Generator_4.m` — it has opposite signs and (L1+L2) denominators in `z(5,1)`, `z(8,1)` (`D14`; the port follows Table 3.2 and the final `ind`). |
| `Steam_Generator.m`, `_2.m`, `_3.m` + `Steam_Generator_call.m` | Earlier ode45 function forms of the SG. |
| `SG_myowncode.m` | Early hand-rolled SG Euler loop. |
| `matrix1.m`, `matrix2.m` | Scratch work on the 10x10 matrices (`matrix2` holds a linearised A). |

## Plotting only — the scripts that read the output of the Simulink models

Until 2026-11-28 these were the only trace of the Simulink plant, its valve/turbine blocks
and its controllers that the project had; the models and their output files were found on
that day (first paragraph). One thing to know when a number is read from these scripts:
`Simulink_6.m` adds a constant to seven channels before it plots them (for example -0.207 K
to the fuel temperature and -0.003 MPa to the steam pressure), so a LEVEL of a 2016 figure
carries such a constant and a change from the initial state does not. Two of the scripts
mattered for **step 6**, when the valve, turbine and the original PI/PID were rebuilt from
dissertation Ch. 3.6 and Appendix C:

- `Simulink_ctrl.m` — plots of the closed-loop results. The only record of what the original
  controllers actually did.
- `Simulink_6.m` — complete nonlinear model with the steam-valve equation and turbine model
  (the Progress in Nuclear Energy figures).

The rest: `Simulink.m` (core), `_2.m` (SG), `_3.m` (complete model 5), `_4.m` (core + SG, the
Nuclear Engineering and Design figures), `_7.m` (isolated SG), `_preso.m` (comprehensive
exam), `_tuneP.m` (power-tuning overlay), `_iso_rx.m` (isolated core), `_iso_sg.m` (isolated
SG — this is the script that offset-shifts the plots so they start at the Table 4.3 values,
`D21`), `_iso_press.m` (8 lines, pressurizer pressure overlay).
