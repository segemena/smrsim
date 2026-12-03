"""The 2016 variant without control under three secondary boundary conditions, beside the two
columns of PNE 2016 Table 5 and the end states of Zhang and Zhong (2026) (paper 1, the
Limitations and Supplementary S4; DECISIONS 2026-11-16 W2 (a); D29).

Table 5 of the 2016 paper prints the end states of two steps (+5 cents; feedwater temperature
"+5 %", printed as 7.425 K) for its "old model" (Arda and Holbert, NED 2015) and its "new model"
(PNE 2016). The two columns differ by up to 2.4 MW. The two models do not have the same
secondary boundary condition, and Zhang and Zhong (Ann. Nucl. Energy 228 (2026) 112059), who
built a third model on the same design state, compare with both. This script runs ONE model,
PLANT_DISSERTATION (the paper-1 "2016" variant), under three assignments of the steam and
feedwater flows:

  A  steam_sink="valve_law", feedwater="follow"   m_So = C_L p_S, m_Si = m_So. The assignment
     of paper 1 (Sec. 5): these rows ARE validate_plant_natural's 2016 rows. It is the
     assumption that the 2016 paper states for its steam generator ("perfect feedwater control
     is assumed, that is, feedwater and steam mass flow rates are equal").
  B  steam_sink="fixed", feedwater="follow"       m_So = C_L p_S0 imposed, m_Si = m_So. The
     assignment of Zhang and Zhong (their steam-generator assumption 3: the steam flow is an
     input and the feedwater is equal to it). The 2015 model has the feedwater flow rate as an
     input beside the reactivity and the feedwater temperature (NED 2015 Sec. 7) and no valve.
  C  steam_sink="valve_law", feedwater="fixed"    m_So = C_L p_S, m_Si held. The assignment
     under which the 2016 code path reproduces the isolated steam-generator figures (D20). A
     model that conserves the secondary mass returns to p_S0 here, since C_L p_S = m_Si0 at
     rest.

Cases (steps at t = 20 s, the harness of validate_plant_natural.py, 300 s, BDF):
  rho5c  rho_ext +5 cents (+3.5e-4)
  tsi    T_Si +15 deg F (8.33 K), the step of the stored run of the 2016 study and the step
         of paper 1 since 2026-11-28 (validate_plant_full.DT_SI; the user's Q37 (b)). The
         stored run of the new-model column had it (validate_plant_stored_runs.py), and the
         model file of the 2015 model is saved with the same enthalpy step, so both columns of
         Table 5 are taken to have it; neither size is a stored number.
  tsi_printed  T_Si +7.425 K, the step that the 2016 paper prints. Zhang and Zhong took it,
         so assignment B is run with it too, for the comparison with them alone.
  cl5    C_L +5 %. Under A and C this is the valve step of the 2016 paper. Under B the steam
         flow is C_L p_S0, so the same input is +5 % on the steam AND feedwater flow: the
         feedwater-flow step of NED 2015 Sec. 7.2.3 and of Zhang and Zhong Sec. 3.3.3 (it is
         also validate_plant_full's Sec. 4.5.1 baseline run).

Reference columns (source literals; nothing here is fitted to them):
  TABLE_5 of validate_plant_full.py [P]: the initial, old-model and new-model columns.
  NED_2015 [P]: the feedwater-flow step, which Table 5 does not have.
  ZHANG_ZHONG_2026: end values at 400 s, [P] where the text states the number, otherwise [F]
  read off their Figs. 11, 13 and 15 (read accuracy about 3 % of the axis span).

This is an external numerical-model comparison. It is not a validation against a plant, and
the three reference models share the 2016 design state and parameter set. The end states are
equilibria of the model: `rest` is the largest |dx/dt| / |x0| at 300 s with the stepped input
[1/s], and `settle` is the further power change when the same input is held for 100 s more
(to 400 s, where the figures of Zhang and Zhong end). No model code is changed; the
assignments are existing switches of PlantParams. C needs m_Si0 = C_L0 p_S0 (71.2473 kg/s),
because `steady_state` requires m_Si = m_So at rest and the preset carries the printed
71.25 kg/s.

The 2016 code path (the second block of the report; found on the way, 2026-11-16). The
new-model column is not given by any assignment of the mass-conserving model above. It is
given by the 2016 CODE PATH with the feedwater flow held: PLANT_MATLAB_2016 (the steam
generator of the 2016 scripts with its frozen inverse matrix, D14, and its outlet enthalpy
held, D15; the lump-c_p bookkeeping, D24; the literal 2016 initial state) with the valve
law switched on, as in validate_plant_full's "bridge", but with feedwater="fixed" instead
of "follow". Complete_Model_Code_3.m holds both flows. The Simulink model that produced
Table 5 was taken as lost until 2026-11-28; its stored runs are reference/
arda2016_simulink_runs.csv now, the feedwater flow rate is a held input of that model, and
validate_plant_stored_runs.py compares this code path with the stored runs over the whole
300 s. This block stays what it was, the code beside the PRINTED end states. Both assignments
are run on that code path:

  C  valve law, feedwater flow held      the nine deviations of the reactivity column within
     1.5 units of the last printed digit; the feedwater-temperature column within 0.97 to
     1.03 of each row with every sign (0.87 to 0.92 with the printed step of 7.425 K, the
     step of this script until 2026-11-28); the valve step's "around 161.4 MW" and length
     directions
  A  valve law, feedwater follows        validate_plant_full's bridge (D29)

The literal 2016 initial state is at rest in both to 1e-6 1/s (`rest0`), and a run without
a step moves the power by 0.1 kW in 300 s (`null_dP`), so the deviations from the initial state
are the responses. PNE_2016_TEXT holds the printed statements of Sec. 8.2 that Table 5 does
not have.

Which departure carries the rest (the third block; 2026-11-16, later). Between the
mass-conserving model with the feedwater held (assignment C above) and the 2016 code path
with the feedwater held there are several departures, not one. Three intermediate models are
run, all with the valve law and the feedwater flow held:

  H  the 2016 code path with the outlet enthalpy of its steam generator INTEGRATED
     (freeze_ho=False; D15 switched off, the frozen inverse of D14 kept). It rests with the
     steam flow equal to the feedwater flow and returns the steam pressure to p_S0. So the
     held outlet enthalpy, not the held inverse, is what lets the 2016 steam generator rest
     at a steam flow that differs from its feedwater flow.
  S  the 2016 plant (core, pressurizer, lags, offsets, surge law, lump c_p) with the
     mass-conserving steam generator of the 2016 variant, at its own solved steady state.
  L  the 2016 variant with the lump-c_p bookkeeping alone (PLANT_DISSERTATION_LUMP_CP, D24).

None of H, S and L gives the printed steam pressure and region lengths; only the 2016 code
path as a whole does. For the feedwater-temperature step most of the difference in power
lies outside the steam generator (S is 0.11 MW from the printed change).

The setpoint ramp of dissertation Sec. 4.5.2 under the 2016 controllers was the fourth block
of this script until 2026-11-20. It left with the control section of paper 1 and is
validate_control_ramp.py, a control script that imports the plant assignments of this
script. The control scripts are not part of the benchmark release of the model paper.

The mechanical power of the feedwater-temperature step on two bases (the fourth block;
2026-11-28, DECISIONS of that day, later (7), the condition on its second sentence). The 2016
paper says that the mechanical power of this step RISES by about 0.2 MW and supports it with a
heat balance (its Eqs. 47 and 48): dP_mech = eta_th (dQ_RX + m_Si dh), the change of the reactor
power and the heat that the warmer feedwater brings, times a cycle efficiency of 28.3 %. Paper 1
evaluates the expansion of the steam (its Eq. 53), on which the 2016 variant has a FALL. The
block gives both bases for the four runs of this step (the 2016 variant and the 2016 code path,
the feedwater following and held), to separate the heat-balance estimate from the expansion:

  - on the 2016 variant of paper 1 both bases give a fall: its reactor power falls by more
    than the warmer feedwater brings. This establishes the sign on these two bases, not the
    cause of the difference from the turbine of the Simulink model;
  - on the 2016 code path with the feedwater held the heat balance gives the rise of the 2016
    text and the expansion a fall. The two differ there because that steam generator rests
    with a steam flow below its feedwater flow at a held outlet enthalpy (D15): the heat
    balance of Eq. 48 is not the enthalpy that this steam carries.

The turbine of the Simulink model is neither of these two bases: it takes an algebraic steam
enthalpy and a linear fit of the inlet entropy (D52; paper 1, Supplementary S2 and S4). On
the stored inlet of the feedwater run it gives a rise of 0.096 MW, where the expansion of
paper 1 gives a fall of 0.411 MW, so these two bases alone cannot give the cause of the
difference in sign. No calculation in this script evaluates those fits;
validate_plant_stored_runs.py, its fourth block, does.

The 2016 figure of the mechanical power reads +0.10 MW at 300 s, half of the 0.2 MW of the text
(docs/notes/arda2016_model/arda2016_figure_reads_sec442.py), and the stored run has +0.096 MW
(reference/arda2016_simulink_runs.csv); no basis here returns that value. The heat balance of
the 2016 text is written for the printed step (its 32.6 kJ/kg is the enthalpy rise of 7.6 K),
and the runs here have the step of 15 deg F (35.9 kJ/kg).

`main()` prints the report; there is no figure.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import validate_plant_natural as vpn
from validate_plant_full import T_END, TABLE_5

from smrsim import (
    PLANT_DISSERTATION,
    PLANT_DISSERTATION_LUMP_CP,
    PLANT_MATLAB_2016,
    Plant,
    props,
)

ASSIGNMENTS = {
    "A": dict(steam_sink="valve_law", feedwater="follow"),
    "B": dict(steam_sink="fixed", feedwater="follow"),
    "C": dict(steam_sink="valve_law", feedwater="fixed"),
}
LABEL = {
    "A": "valve law, feedwater follows (paper 1; the assumption the 2016 paper states)",
    "B": "steam flow imposed, feedwater follows (Zhang-Zhong; the 2015 model)",
    "C": "valve law, feedwater flow held (D20)",
}
CASES = ("rho5c", "tsi", "cl5")
T_SETTLE = 100.0  # [s] the stepped input held this much longer for the settle measure
# the nine rows of Table 5, then the channels it does not have
KEYS = (
    "P [MW]",
    "T_F [C]",
    "T_C2 [C]",
    "m_C [kg/s]",
    "L1 [m]",
    "L2 [m]",
    "L3 [m]",
    "p_S [MPa]",
    "T_P1 [C]",
    "T_DR [C]",
    "p_P [MPa]",
)

# NED 2015 Sec. 7.2.3 [P]: "a 3.56 kg/s (i.e., 5%) jump in the feedwater flow rate ... the
# difference in the core thermal power compared to the initial condition is 7 MW ... an
# increase of 10 kg/s" in the primary flow. Deviations from the initial state.
NED_2015 = {"cl5": {"P [MW]": 7.0, "m_C [kg/s]": 10.0}}

# Zhang and Zhong (2026) Secs. 3.3.1-3.3.3, deviations at 400 s. [P]: the feedwater-temperature
# power (-4.09 MW), the flow-step power ("approximately 8 MW") and primary flow (10 kg/s; the
# curve reads 9.9). All other entries [F], Figs. 11, 13 and 15 (panels a-f). T_C2 is their
# core outlet temperature and T_P1 their steam-generator primary outlet temperature.
ZHANG_ZHONG_2026 = {
    "rho5c": {
        "P [MW]": 0.55,
        "T_F [C]": 2.6,
        "T_C2 [C]": 1.52,
        "m_C [kg/s]": 2.5,
        "p_S [MPa]": 0.084,
        "T_P1 [C]": 1.74,
    },
    "tsi": {
        "P [MW]": -4.09,
        "T_F [C]": -6.0,
        "T_C2 [C]": 0.35,
        "m_C [kg/s]": -5.25,
        "p_S [MPa]": 0.098,
        "T_P1 [C]": 1.23,
    },
    "cl5": {
        "P [MW]": 8.0,
        "T_F [C]": 12.0,
        "T_C2 [C]": -0.70,
        "m_C [kg/s]": 9.9,
        "p_S [MPa]": -0.185,
        "T_P1 [C]": -2.46,
    },
}

# The 2016 code path under the valve law (module docstring): PLANT_MATLAB_2016 with the same
# two switches as assignments C and A, and the live turbine of validate_plant_full's bridge.
CODE_PATH = {
    "C": dict(steam_sink="valve_law", feedwater="fixed", turbine="isentropic_live"),
    "A": dict(steam_sink="valve_law", feedwater="follow", turbine="isentropic_live"),
}
# PNE 2016 Sec. 8.2 [P], statements that Table 5 does not have. Sec. 8.2.2 (feedwater
# temperature): "the new equilibrium value of the feedwater flow rate is 70.8 kg/s". Sec. 8.2.4
# (valve +5 %): "the final steady-state value of the thermal power is around 161.4 MW", with "a
# decrease in the lengths of the subcooled and two-phase regions whereas an elongation occurs
# in the superheated region length".
#
# The 70.8 kg/s is printed as the FEEDWATER flow rate, with the inlet subscript (p. 129). Code C
# holds the feedwater flow, so the run has this value in its STEAM flow and not in the printed
# channel: the comparison below is across channels (review 2026-11-20 F07; DISCREPANCIES D29,
# 2026-11-20). The number did not settle whether the paper mislabels the channel or its run let
# the feedwater follow. The stored run does (2026-11-28): the feedwater flow rate is a held
# input of the original model, 71.279 kg/s, and the stored STEAM flow rate of this run ends at
# 70.79 kg/s (reference/arda2016_simulink_runs.csv, the column tsi.m_So).
PNE_2016_TEXT = {"tsi": {"m_feedwater_printed [kg/s]": 70.8}, "cl5": {"P_end [MW]": 161.4}}
# PNE 2016 Sec. 8.2.2 [P], the heat balance of the mechanical power of the feedwater-temperature
# step (Eqs. 47 and 48): "nth is the Rankine cycle thermal efficiency (28.3%)", "the change in
# heat provided by the reactor core (-1.6 MW)", "the difference in the enthalpy of the feedwater
# before and after the disturbance (32.6 kJ/kg)", the feedwater flow rate 70.8 kg/s, and
# "dPmech is 0.2 MW which agrees with the result in Fig. 18". [F]: that figure (dissertation
# Fig. 4.26) reads +0.096 MW at 300 s, +/- 0.002
# (docs/notes/arda2016_model/arda2016_figure_reads_sec442_output.txt).
PNE_2016_HEAT_BALANCE = {
    "eta_th": 0.283,
    "dQ_RX [MW]": -1.6,
    "dh [kJ/kg]": 32.6,
    "m_Si [kg/s]": 70.8,
    "dP_mech text [MW]": 0.2,
    "dP_mech figure [MW]": 0.096,
}
# The intermediate models of the third block (module docstring), all with the valve law and
# the feedwater flow held.
ISOLATION = {
    "H": "the 2016 code path, outlet enthalpy integrated (D15 off)",
    "S": "the 2016 plant with the mass-conserving steam generator",
    "L": "the 2016 variant with the lump-c_p bookkeeping (D24)",
}


def table5_deltas(case, model):
    """PNE 2016 Table 5 [P] end-state deltas from its initial column; model = "old" (the 2015
    model) or "new" (the 2016 model). Table 5 has the rho5c and tsi cases only."""
    col = TABLE_5[case if model == "new" else f"{case}_old"]
    return {k: col[k] - TABLE_5["initial"][k] for k in col}


def plant_params(key):
    """PLANT_DISSERTATION under assignment `key`."""
    pp = PLANT_DISSERTATION.with_(**ASSIGNMENTS[key])
    if pp.feedwater == "fixed":
        pp = pp.with_(m_Si0=pp.C_L0 * pp.p_S0)
    return pp


def run(key, case, steady=None):
    """One assignment, one case: validate_plant_natural.run_case's result with the rest and
    settle measures and the steam flow before and after."""
    x0, u0, pl = steady if steady is not None else Plant(plant_params(key)).steady_state()
    r = vpn.run_case("2016", case, steady=(x0, u0, pl))
    u_end = vpn.make_u(u0, case, pl.p.core.beta)[0](T_END)
    scale = np.maximum(np.abs(x0), 1e-9)
    P = r["x"]["P"]
    r["rest [1/s]"] = float(np.max(np.abs(pl.rhs(T_END, r["X"][-1], u_end)) / scale))
    _, X_more, _, _ = vpn.simulate_aug(pl, r["X"][-1], lambda t: u_end, (), t_end=T_SETTLE)
    r["settle [MW]"] = float((X_more[-1, pl.state_names.index("P")] - P[-1]) / 1e6)
    r["P_peak [MW]"] = float((P.max() - P[0]) / 1e6)
    r["m_S0 [kg/s]"] = float(r["o0"]["m_So"])
    r["m_S_end [kg/s]"] = float(r["ch"]["m_So"][-1])
    r["m_Si_end [kg/s]"] = float(pl.evaluate(r["X"][-1], u_end).m_Si)
    r["rest0 [1/s]"] = float(np.max(np.abs(pl.rhs(0.0, x0, u0)) / scale))
    return r


def compute(assignments=tuple(ASSIGNMENTS), cases=CASES):
    out = {}
    for key in assignments:
        steady = Plant(plant_params(key)).steady_state()
        out[key] = {c: run(key, c, steady) for c in cases}
        if key == "B" and "tsi" in cases:
            out[key]["tsi_printed"] = run(key, "tsi_printed", steady)
    return out


def code_path_params(key):
    """PLANT_MATLAB_2016 with the valve law, the feedwater flow held ("C") or following
    ("A"). Its m_Si0 is C_L0 p_S0, so the held flow is the initial steam flow."""
    return PLANT_MATLAB_2016.with_(**CODE_PATH[key])


def compute_code_path(assignments=tuple(CODE_PATH), cases=CASES):
    """The same cases on the 2016 code path. `steady_state` returns the literal 2016 initial
    state for this preset; `rest0` and `null_dP` (the power change of a run without a step)
    show how near it is to rest under the valve law."""
    return {key: _runs_from(code_path_params(key), key, cases) for key in assignments}


def isolation_params(key):
    """One intermediate model of the third block, valve law and feedwater flow held."""
    held = CODE_PATH["C"]
    if key == "H":
        return PLANT_MATLAB_2016.with_(sg=PLANT_MATLAB_2016.sg.with_(freeze_ho=False), **held)
    if key == "S":
        sg = PLANT_DISSERTATION.sg.with_(cp_P_mode="lump")
        pp = PLANT_MATLAB_2016.with_(sg=sg, x0_override=None, **held)
        return pp.with_(m_Si0=pp.C_L0 * pp.p_S0)
    if key == "L":
        pp = PLANT_DISSERTATION_LUMP_CP.with_(**ASSIGNMENTS["C"])
        return pp.with_(m_Si0=pp.C_L0 * pp.p_S0)
    raise ValueError(key)


def _runs_from(pp, key, cases):
    """The cases of one plant, with the power change of a run without a step attached."""
    x0, u0, pl = Plant(pp).steady_state()
    u0 = np.asarray(u0, float)
    _, X_null, _, _ = vpn.simulate_aug(pl, x0, lambda t, u0=u0: u0, (), t_end=T_END)
    i_P = pl.state_names.index("P")
    null_dP = float((X_null[-1, i_P] - x0[i_P]) / 1e6)
    out = {c: run(key, c, (x0, u0, pl)) for c in cases}
    for r in out.values():
        r["null_dP [MW]"] = null_dP
    return out


def compute_isolation(keys=tuple(ISOLATION), cases=CASES):
    """The intermediate models between assignment C of the 2016 variant and the 2016 code
    path with the feedwater held. H starts from the literal 2016 initial state, where its
    outlet enthalpy is not at rest (`rest0` 1e-5 1/s; `null_dP` shows the size); S and L
    start from their own solved steady states."""
    return {key: _runs_from(isolation_params(key), key, cases) for key in keys}


def mechanical_power_bases(r, T_Si0):
    """The change of the mechanical power of one feedwater-temperature run on the two bases
    (module docstring, the fourth block) [MW]. `heat balance`: PNE 2016 Eqs. (47) and (48) with
    the numbers of the run, eta_th (dP + m_Si dh), where dh is the rise of the feedwater
    enthalpy at the steam pressure of the run before and after the step and m_Si the feedwater
    flow at the end. `expansion`: the turbine power of the run, Eq. (53) of paper 1."""
    p0, p_end = r["x0"]["p_S"], r["x"]["p_S"][-1]
    dh = props.h_pT(p_end, T_Si0 + vpn.DT_SI) - props.h_pT(p0, T_Si0)
    dQ = r["delta"]["P [MW]"] + r["m_Si_end [kg/s]"] * dh / 1e6
    return {
        "dP [MW]": r["delta"]["P [MW]"],
        "m_Si [kg/s]": r["m_Si_end [kg/s]"],
        "m_So [kg/s]": r["m_S_end [kg/s]"],
        "dh [kJ/kg]": dh / 1e3,
        "dQ_boiler [MW]": dQ,
        "heat balance [MW]": PNE_2016_HEAT_BALANCE["eta_th"] * dQ,
        "expansion [MW]": r["delta"]["P_m [MW]"],
    }


def compute_mechanical_power(res, code):
    """The two bases for the four feedwater-temperature runs: the 2016 variant (`res`) and the
    2016 code path (`code`), each with the feedwater following (A) and held (C)."""
    return {
        "smrsim A": mechanical_power_bases(res["A"]["tsi"], plant_params("A").T_Si0),
        "smrsim C": mechanical_power_bases(res["C"]["tsi"], plant_params("C").T_Si0),
        "code A": mechanical_power_bases(code["A"]["tsi"], code_path_params("A").T_Si0),
        "code C": mechanical_power_bases(code["C"]["tsi"], code_path_params("C").T_Si0),
    }


def gaps(res):
    """The statement paper 1 makes, in numbers: the distance of each assignment's power
    change from each Table 5 column [MW], for the two steps that Table 5 has."""
    out = {}
    for case in ("rho5c", "tsi"):
        old = table5_deltas(case, "old")["P [MW]"]
        new = table5_deltas(case, "new")["P [MW]"]
        out[case] = {
            key: {
                "to old [MW]": res[key][case]["delta"]["P [MW]"] - old,
                "to new [MW]": res[key][case]["delta"]["P [MW]"] - new,
                "ratio to new": res[key][case]["delta"]["P [MW]"] / new,
            }
            for key in res
        }
    return out


def main():
    res = compute()
    print(f"PLANT_DISSERTATION, no control, steps at 20 s, end states at {T_END:.0f} s")
    for key in res:
        x0, o0 = res[key]["rho5c"]["x0"], res[key]["rho5c"]["o0"]
        print(
            f"  {key}  {LABEL[key]}: rest state P {x0['P'] / 1e6:.2f} MW, p_S "
            f"{x0['p_S'] / 1e6:.4f} MPa, m_C {o0['m_C']:.1f} kg/s, m_S {o0['m_So']:.4f} kg/s"
        )
    print()
    titles = {
        "rho5c": "rho_ext +5 cents",
        "tsi": f"T_Si +15 deg F ({vpn.DT_SI:.3f} K)",
        "cl5": "C_L +5 % (A, C: the valve step; B: steam and feedwater flow +5 %)",
    }
    for case in CASES:
        cols = {}
        if f"{case}_old" in TABLE_5:
            cols["2015 [P]"] = table5_deltas(case, "old")
        if case in NED_2015:
            cols["2015 [P]"] = NED_2015[case]
        if case != "tsi":  # their feedwater-temperature step is the printed one: below
            cols["Z-Z 2026"] = ZHANG_ZHONG_2026[case]
        cols["smrsim B"] = res["B"][case]["delta"]
        if case in TABLE_5:
            cols["2016 [P]"] = table5_deltas(case, "new")
        cols["smrsim C"] = res["C"][case]["delta"]
        cols["smrsim A"] = res["A"][case]["delta"]
        print(f"case {case}: {titles[case]} -- end-state deviations")
        print(f"  {'':14s}" + "".join(f"{n:>11s}" for n in cols))
        for k in KEYS:
            row = "".join(f"{c[k]:+11.4f}" if k in c else f"{'--':>11s}" for c in cols.values())
            print(f"  {k:14s}" + row)
        for name, fmt in (
            ("P_peak [MW]", "+11.3f"),
            ("m_S_end [kg/s]", "11.4f"),
            ("rest [1/s]", "11.1e"),
            ("settle [MW]", "+11.1e"),
        ):
            row = "".join(
                f"{res[n[-1]][case][name]:{fmt}}" if n.startswith("smrsim") else f"{'--':>11s}"
                for n in cols
            )
            print(f"  {name:14s}" + row)
        print()
    zz, b = ZHANG_ZHONG_2026["tsi"], res["B"]["tsi_printed"]
    print(
        f"case tsi_printed: T_Si +{vpn.DT_SI_PRINTED} K, the printed step and the step of Zhang "
        f"and Zhong -- end-state deviations, assignment B"
    )
    print(f"  {'':14s}{'Z-Z 2026':>11s}{'smrsim B':>11s}")
    for k in KEYS:
        cell = f"{zz[k]:+11.4f}" if k in zz else f"{'--':>11s}"
        print(f"  {k:14s}{cell}{b['delta'][k]:+11.4f}")
    print(f"  {'rest [1/s]':14s}{'--':>11s}{b['rest [1/s]']:11.1e}")
    print(f"  {'settle [MW]':14s}{'--':>11s}{b['settle [MW]']:+11.1e}")
    print()
    print("power change against the two columns of PNE 2016 Table 5 [MW]:")
    for case, g in gaps(res).items():
        old = table5_deltas(case, "old")["P [MW]"]
        new = table5_deltas(case, "new")["P [MW]"]
        print(f"  {case}: old model {old:+.2f}, new model {new:+.2f}")
        for key, v in g.items():
            print(
                f"    {key}: {res[key][case]['delta']['P [MW]']:+.4f}  to old "
                f"{v['to old [MW]']:+.4f}  to new {v['to new [MW]']:+.4f}  "
                f"(ratio to new {v['ratio to new']:.2f})"
            )
    print("  |B - old| < |A - new| for both steps; neither A nor C on this mass-conserving model")
    print("  gives the new-model column")
    p0 = PLANT_DISSERTATION.p_S0
    print()
    print(
        f"C, mass balance at rest: C_L p_S = m_Si0 gives p_S = p_S0 for rho5c and tsi and "
        f"p_S0 (1/1.05 - 1) = {p0 * (1 / 1.05 - 1) / 1e6:+.4f} MPa for cl5"
    )
    print()
    code = compute_code_path()
    report_code_path(res, code)
    print()
    report_isolation(res, code, compute_isolation())
    print()
    report_mechanical_power(compute_mechanical_power(res, code))


def report_mechanical_power(mech):
    """The fourth block: the mechanical power of the feedwater-temperature step on two bases."""
    hb = PNE_2016_HEAT_BALANCE
    dQ = hb["dQ_RX [MW]"] + hb["m_Si [kg/s]"] * hb["dh [kJ/kg]"] / 1e3
    print("THE MECHANICAL POWER OF THE FEEDWATER-TEMPERATURE STEP ON TWO BASES, changes at 300 s")
    print(
        f"  heat balance: PNE 2016 Eqs. (47), (48), eta_th (dP + m_Si dh), eta_th "
        f"{hb['eta_th']}; expansion: the turbine power of the run (Eq. 53 of paper 1)"
    )
    keys = ("dP [MW]", "m_Si [kg/s]", "m_So [kg/s]", "dh [kJ/kg]", "dQ_boiler [MW]")
    head = "".join(f"{k:>16s}" for k in (*keys, "heat balance", "expansion"))
    print(f"  {'':12s}" + head)
    print(
        f"  {'2016 [P]':12s}{hb['dQ_RX [MW]']:+16.4f}{hb['m_Si [kg/s]']:16.4f}{'--':>16s}"
        f"{hb['dh [kJ/kg]']:16.4f}{dQ:+16.4f}{hb['eta_th'] * dQ:+16.4f}{'--':>16s}"
    )
    for name, m in mech.items():
        cells = "".join(f"{m[k]:+16.4f}" if "d" == k[0] else f"{m[k]:16.4f}" for k in keys)
        print(f"  {name:12s}{cells}{m['heat balance [MW]']:+16.4f}{m['expansion [MW]']:+16.4f}")
    print(
        f"  the 2016 text has {hb['dP_mech text [MW]']:+.1f} MW and its figure reads "
        f"{hb['dP_mech figure [MW]']:+.3f} MW [F]"
    )
    a, c = mech["smrsim A"], mech["code C"]
    print(
        f"  smrsim A (paper 1): a fall on both bases, {a['heat balance [MW]']:+.3f} and "
        f"{a['expansion [MW]']:+.3f} MW -- the reactor power falls by {-a['dP [MW]']:.2f} MW, "
        f"the feedwater brings {a['dQ_boiler [MW]'] - a['dP [MW]']:.2f} MW"
    )
    print(
        f"  code C (the 2016 code, feedwater held): {c['heat balance [MW]']:+.3f} MW on the heat "
        f"balance, {c['expansion [MW]']:+.3f} MW on the expansion -- it rests with "
        f"{c['m_So [kg/s]']:.2f} kg/s of steam for {c['m_Si [kg/s]']:.2f} kg/s of feedwater"
    )


def report_isolation(res, code, iso):
    """The third block: the intermediate models between smrsim C and code C."""
    print("WHICH DEPARTURE CARRIES THE REST: valve law, feedwater flow held, no control")
    for key, text in ISOLATION.items():
        r = iso[key]["rho5c"]
        print(
            f"  {key}  {text}: initial P {r['x0']['P'] / 1e6:.2f} MW, p_S "
            f"{r['x0']['p_S'] / 1e6:.4f} MPa; rest0 {r['rest0 [1/s]']:.1e} 1/s, no step: "
            f"{r['null_dP [MW]']:+.4f} MW in {T_END:.0f} s"
        )
    print()
    for case in CASES:
        runs = {
            "code C": code["C"][case],
            "H": iso["H"][case],
            "S": iso["S"][case],
            "L": iso["L"][case],
            "smrsim C": res["C"][case],
        }
        cols = {"2016 [P]": table5_deltas(case, "new")} if case in TABLE_5 else {}
        cols.update({n: r["delta"] for n, r in runs.items()})
        print(f"case {case}: end-state deviations, feedwater flow held in every column")
        print(f"  {'':16s}" + "".join(f"{n:>11s}" for n in cols))
        for k in KEYS:
            row = "".join(f"{c[k]:+11.4f}" if k in c else f"{'--':>11s}" for c in cols.values())
            print(f"  {k:16s}" + row)
        for name, fmt in (
            ("m_S_end [kg/s]", "11.4f"),
            ("m_Si_end [kg/s]", "11.4f"),
            ("rest [1/s]", "11.1e"),
        ):
            row = "".join(f"{runs[n][name]:{fmt}}" if n in runs else f"{'--':>11s}" for n in cols)
            print(f"  {name:16s}" + row)
        print()
    print("  code C rests with a steam flow that differs from its feedwater flow; H, with the")
    print("  outlet enthalpy integrated, does not, and returns the steam pressure to p_S0")


def report_code_path(res, code):
    """The second block: the 2016 code path beside the new-model column of Table 5."""
    print("THE 2016 CODE PATH: PLANT_MATLAB_2016 with the valve law, no control, same harness")
    for key in code:
        r = code[key]["rho5c"]
        x0, o0 = r["x0"], r["o0"]
        print(
            f"  code {key}  feedwater {CODE_PATH[key]['feedwater']}: literal 2016 initial state "
            f"P {x0['P'] / 1e6:.2f} MW, p_S {x0['p_S'] / 1e6:.4f} MPa, m_C {o0['m_C']:.1f} kg/s, "
            f"m_S {o0['m_So']:.4f} kg/s; rest0 {r['rest0 [1/s]']:.1e} 1/s, no step: "
            f"{r['null_dP [MW]']:+.4f} MW in {T_END:.0f} s"
        )
    print()
    for case in CASES:
        runs = {
            "code C": code["C"][case],
            "code A": code["A"][case],
            "smrsim C": res["C"][case],
            "smrsim A": res["A"][case],
        }
        cols = {"2016 [P]": table5_deltas(case, "new")} if case in TABLE_5 else {}
        cols.update({n: r["delta"] for n, r in runs.items()})
        print(f"case {case}: end-state deviations (C: feedwater flow held; A: it follows)")
        print(f"  {'':16s}" + "".join(f"{n:>11s}" for n in cols))
        for k in KEYS:
            row = "".join(f"{c[k]:+11.4f}" if k in c else f"{'--':>11s}" for c in cols.values())
            print(f"  {k:16s}" + row)
        for name, fmt in (
            ("m_S_end [kg/s]", "11.4f"),
            ("m_Si_end [kg/s]", "11.4f"),
            ("rest [1/s]", "11.1e"),
            ("settle [MW]", "+11.1e"),
        ):
            row = "".join(f"{runs[n][name]:{fmt}}" if n in runs else f"{'--':>11s}" for n in cols)
            print(f"  {name:16s}" + row)
        if case in TABLE_5:
            new, d = cols["2016 [P]"], cols["code C"]
            ratios = ", ".join(f"{k.split()[0]} {d[k] / new[k]:.2f}" for k in new)
            print(f"  code C / printed: {ratios}")
        print()
    t, c = PNE_2016_TEXT, code["C"]
    dP = t["cl5"]["P_end [MW]"] - TABLE_5["initial"]["P [MW]"]
    lengths = " / ".join(f"{c['cl5']['delta'][k]:+.3f}" for k in ("L1 [m]", "L2 [m]", "L3 [m]"))
    print(
        f"PNE 2016 text [P]: feedwater-temperature case, FEEDWATER flow at the new equilibrium "
        f"{t['tsi']['m_feedwater_printed [kg/s]']} kg/s -- code C STEAM flow "
        f"{c['tsi']['m_S_end [kg/s]']:.2f}, feedwater held at {c['tsi']['m_Si_end [kg/s]']:.2f} "
        f"kg/s (not the printed channel); code A, the feedwater following, both flows "
        f"{code['A']['tsi']['m_Si_end [kg/s]']:.2f} kg/s"
    )
    print(
        f"  valve step, final power around {t['cl5']['P_end [MW]']} MW = {dP:+.2f} MW from the "
        f"initial column -- code C {c['cl5']['delta']['P [MW]']:+.2f} MW; subcooled and two-phase "
        f"lengths shorter, superheated longer -- code C {lengths} m"
    )


if __name__ == "__main__":
    main()
