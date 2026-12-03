# Changelog

The entries below describe public model behavior. The private research diary and review handoffs are not part of the benchmark.

## 1.0.0 - 2026-11-23

First public release, and the version of the model paper. Archived at https://doi.org/10.5281/zenodo.24489292.

- Correct recirculated-spray mass accounting in the physical plant presets while preserving the MATLAB comparison boundary. Primary surge/spray thermal transport remains approximate.
- Initialize coupled derivatives deterministically; handle fractional output endpoints and short integration segments.
- Select the sharp surge-enthalpy branch using the solved compressibility-coupled flow. Explicitly reject unsupported smooth-switch descriptor/compressibility combinations; direct smooth simulation remains available without compressibility.
- Correct two-point flow recalibration when the incoming normalization flow differs from the new full-power target; report independently recomputed achieved flows.
- Add regression coverage for these cases. Separate tuning demonstrations from unused comparison evidence in the numerical-result descriptions.
- Refuse three calls that returned a result of another model state: the plant descriptor pair in the steam generator modes that the direct right-hand side does not solve (`D_mode="frozen"`, `freeze_ho=True`); a program-row steady state whose steam-sink / feedwater switches do not give the solved flow; a constant-average-temperature steady state under a fixed steam sink. Use the shared bounded output grid in the xenon simulation.
- Add a storage block to `validation/validate_d16_void_dp.py` (`--storage`): the change of the secondary inventory with the steam pressure at fixed region lengths, with and without the pressure derivative of the void fraction, at the three full-power points.
- Add `validation/validate_plant_secondary.py`: the 2016 variant under three steam / feedwater boundary conditions, beside both columns of Table 5 of the 2016 paper and the end states of Zhang and Zhong (2026), the 2016 code path with the valve law, which gives the changes of the new-model column when the feedwater flow is held, and the mechanical power of the feedwater temperature step on the heat balance of the 2016 paper and on the turbine equation. A model-to-model comparison; no model behavior changed.
- Add the end states read off the figures of the 2016 study where it prints no number (`validation/validate_plant_full.py`, `FIG`): the valve step, and the pressurizer pressure of the reactivity and feedwater temperature steps. No model behavior changed.
- Add `reference/arda2016_simulink_runs.csv`, the four uncontrolled runs of the original Simulink model of the 2016 study in SI units, and `validation/validate_plant_stored_runs.py`, which compares the 2016 code (valve law, feedwater flow held) with them over the 300 s and explains the pressurizer-pressure discrepancy; the heater-run primary temperature remains an unexplained exception. For the feedwater run the file also has the steam enthalpy that the turbine of that model takes and the wall temperature from which the model forms it, and the script evaluates the turbine fits of the model (Eq. (S3) of the paper's supplement) against the turbine equation of the paper: on the stored run, where the fits return the stored mechanical power and the equation gives a fall for the stored rise, and on two runs of the code. The figures of the coupled plant draw the stored runs as black lines in place of markers.
- The feedwater temperature step of the scripts, tests and figures is 15 deg F (8.33 K), inferred from the stored run and from the files of that model, on all three variants (`validation/validate_plant_full.py`, `DT_SI`); the step that the 2016 paper prints, 7.425 K, stays as the case `tsi_printed` for the comparison with Zhang and Zhong (2026). No model behavior changed: the step is the definition of a case.
- The benchmark is the plant model of the model paper, without control. The actuator and controller code of version 0.6.0, its tests and its validation scripts are not part of it; the top level of the package exports the plant model only.

## 0.6.3 - 2026-11-06

Derive DCA-2020 and US460 fuel-to-coolant conductances from the licensing analyses' volume-average initial fuel temperatures, with provenance and a high-temperature-bias caveat. Historical 2016 conductance retained.

## 0.6.2 - 2026-11-05

Include moving SG-boundary inventory in surge, align pressurizer caloric datums, evaluate SG primary properties at live primary pressure, retain inlet-enthalpy pressure-chain storage terms, correct turbine exit-quality evaluation and check component solver success.

## 0.6.1

Use live density differences for the later variants' buoyancy head, refit the resistance and Reynolds exponent, and preserve the constant-expansion historical option.

## 0.6.0

Add actuator dynamics, two basic controller schemes, source-based design programs and operating-envelope diagnostics. No trip logic or turbine bypass is represented. (The actuator and controller code is not part of the benchmark; see 1.0.0.)

## 0.5.x and earlier

Establish the SI component/plant implementation, MATLAB-equivalence regressions, named DCA-2020/US460 presets, design-data provenance and calibration helpers, SG closure alternatives, six delayed-neutron groups and xenon dynamics.
