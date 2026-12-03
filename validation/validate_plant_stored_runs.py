"""The 2016 code against the stored runs of the original Simulink model of the 2016 study
(paper 1, the Limitations and Supplementary S4; the user's Q38 (a), DECISIONS 2026-11-28,
later (14)).

The figures and Table 5 of Arda and Holbert (2016) came from a Simulink model. Until 2026-11-28
the project had its MATLAB scripts only (reference/matlab/), and smrsim is verified against a
transcription of their loops. The stored runs of the model were found on that day, and
reference/arda2016_simulink_runs.csv holds the four uncontrolled runs of the paper's Sec. 8.2
in SI units (its header says what it is; the models and the original output file are the
author's and do not ship). This script asks one thing: does the 2016 CODE return the runs of the
2016 MODEL over the whole 300 s, and not only the printed end states?

The code: PLANT_MATLAB_2016 with the valve law and the feedwater flow rate HELD
(validate_plant_secondary.code_path_params("C")). The feedwater flow rate is a held input of
the original model (read from the block diagram of the author's model file, which does not
ship; the stored steam flow of the feedwater run ends at 70.79 kg/s for 71.28 kg/s of
feedwater).

Cases, each at 20 s: rho5c (+5 cents), tsi (feedwater temperature +15 deg F), qh (heater +100
kW, 20 to 120 s), cl5 (valve +5 %).

Measure, for each channel that both have: the largest distance between the two changes from
the initial state over the run, in percent of the largest stored excursion. The stored sample
at the instant of the step is left out: the fixed-step solver of the stored run has the step
in its last stage there (the stored power of the reactivity step has moved by 1.8 MW at
20.000 s), and the code steps after that instant.

THE SIZE OF THE FEEDWATER STEP is not stored. The second block runs the case with the step
that the 2016 paper prints, 7.425 K (5 % of 148.5 deg C), and with 15 deg F (5 % of 300 deg F;
the feedwater input of the model is the enthalpy of water at 300.000 deg F, and the earliest
model file is saved with an enthalpy step of 15.4 Btu/lb, the rise of 15 deg F). With 15 deg F
the code is as near to the stored run as in the three other cases; with 7.425 K the largest
distance is 10 to 13 % of the largest stored excursion in the nine channels other than
pressurizer pressure.
This is an inference, not a stored number.

TWO THINGS THAT THE CODE DOES NOT RETURN, and why (the third block):

1. The pressurizer pressure of rho5c, tsi and cl5. The pressurizer of the original model
   differs from the scripts in two places, read from its block diagram (constants below):
   (a) its surge flow rate takes the primary temperature of the BOILING region of the steam
   generator (T_P2) with 23.46 lb/s per deg F/s, where Complete_Model_Code_3.m takes the
   temperature at the steam generator outlet (T_P1) with 22.02; (b) its saturation temperature
   is the linear fit 0.0771 p + 428.23 [deg F, psia], which gives 567.0 deg F at 1800 psia,
   where the steam tables, which the script calls, give 621.1 deg F. `model_pressure` is the
   pressure equation of the model with these two (one ODE); driven by the temperatures of the
   code it returns the stored pressure within 1.3 % in all four cases. The surge term carries
   the valve and feedwater cases and the saturation temperature the reactivity case; with
   both replaced by the script's the equation gives the pressure of the code.
2. The primary temperature at the steam generator outlet of qh. The stored variable is 2.95
   to 2.98 times the code's at every time from 40 s on, while the other channels of that run
   agree within 1 % (the subcooled length 2.4 %), the core inlet side included (T_C1). A
   pulse three times as large returns it. The cause is not known; the comparison alone does
   not show an error in the stored data, and it does not show from which version of the
   model the variable comes.

THE TURBINE OF THE MODEL (the fourth block; paper 1, Sec. 5.1 and Supplementary S2 and S4.2;
the user's Q41 (a), DECISIONS 2026-11-30, later (3)). The mechanical power of the stored
feedwater run RISES by 0.10 MW, where the turbine equation of paper 1, Eq. (53), falls. The
turbine of the original model is not that equation. Read from its block diagram (constants
below), it takes an algebraic steam enthalpy, a linear fit of the inlet entropy, constant
condenser properties and an efficiency of 0.82 (paper 1, Eq. (S3)); the steam enthalpy is
1236 Btu/lb less 0.13 per psi of the steam pressure plus 0.6879 per deg F of the wall
temperature of the boiling region, both from the initial state. The data file has what these
fits take for the feedwater run (tsi.p_S, tsi.T_M2, tsi.h_o, tsi.m_So), so the block shows:

1. The fits return the stored steam enthalpy and the stored mechanical power of the run,
   sample by sample (to the rounding of the file).
2. Eq. (53) with the values of the 2016 variant (0.83, 20 kPa, IAPWS-IF97) on the SAME stored
   inlet pressure, enthalpy and flow rate gives a fall of 0.41 MW.
3. The difference is one coefficient: the entropy fit has 0.01 per Btu/lb of enthalpy, where
   the thermodynamic value at fixed pressure is 1/T, 0.00105 at the inlet state. With 1/T the
   same fits give a fall of 0.40 MW.
4. Applied to a run of the code (its own steam pressure, wall temperature and steam flow
   rate, each from its own initial state), the fits give a rise in both: on the 2016 code
   with the feedwater held they return the stored mechanical power, and on the 2016 variant
   of paper 1 (feedwater following) they give a rise where Eq. (53) gives the fall that the
   paper reports. Between these runs the turbine calculation changes the sign and the plant
   response the size.

This is a check of the code against the stored runs of the model that made the printed results
of 2016. It is not a validation: the code and the model share an author, published model and
parameter set, with the implementation differences documented above.

`main()` prints the report; `compute()` is used by tests/test_plant_stored_runs.py. The figures
of paper 1 draw the stored curves through `load()`.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import validate_plant_natural as vpn
import validate_plant_secondary as vps
from validate_plant_full import DT_SI, DT_SI_PRINTED, T_STEP

from smrsim import Plant, props

FILE = os.path.join(os.path.dirname(__file__), "..", "reference", "arda2016_simulink_runs.csv")
CASES = ("rho5c", "tsi", "qh", "cl5")
L_SG = 73.0 * 0.3048  # [m] the tube length of the 2016 model; L3 = L_SG - L1 - L2
# channel of the comparison: (unit of the report, factor from SI)
CHANNELS = {
    "P": ("MW", 1e-6),
    "T_F": ("K", 1.0),
    "T_C1": ("K", 1.0),
    "T_C2": ("K", 1.0),
    "m_C": ("kg/s", 1.0),
    "L1": ("m", 1.0),
    "L2": ("m", 1.0),
    "p_S": ("kPa", 1e-3),
    "T_P1": ("K", 1.0),
    "p_P": ("kPa", 1e-3),
}
# what the code does not return (module docstring), kept apart in the summary
EXCEPTIONS = {("rho5c", "p_P"), ("tsi", "p_P"), ("cl5", "p_P"), ("qh", "T_P1")}

# The pressurizer of the original model, read from the block diagram of the author's model file
# (private; units of the model: psia, deg F, Btu/lb, ft3/lb, lb/s, kW). Source literals.
PSI, LB = 6894.757293168, 0.45359237  # [Pa], [kg]
PZ_P0 = 1799.96801418763  # [psia] the initial condition of the pressure integrator
PZ_DEN = 59.17  # [ft3] V_s - R m_s (dTsat/dp) / 144 - p m_w (dvf/dp), a constant of the model
PZ_MW0 = 4129.55  # [lb] the water mass, held
PZ_H_HL = 554.17  # [Btu/lb] the enthalpy of an insurge
PZ_H_CL = 457.77  # [Btu/lb] the enthalpy of the spray
PZ_R = 0.370486  # R / 144 [psi ft3 / lb / R]
PZ_GAINS = {"T_C1": 3.795, "T_HL": 23.46, "T_P2": 23.46, "T_DR": 47.22}  # [lb/s per deg F/s]
SCRIPT_SG_TERM = ("T_P1", 22.02)  # Complete_Model_Code_3.m, line 147
T_SAT_TRUE = 621.07  # [deg F] IAPWS-IF97 at 1800 psia, the value that the script calls

# The turbine of the original model, read from the same block diagram (units of the model:
# psia, deg F, Btu/lb, Btu/lb/R, lb/s; the power in MW). Source literals; paper 1, Eq. (S3).
BTU_LB = 2326.0  # [J/kg]
TB_H0 = 1236.0  # [Btu/lb] the steam enthalpy of the initial state
TB_DH_DP = -0.13  # [Btu/lb per psi] its change with the steam pressure
TB_DH_DT = 0.6879  # [Btu/lb per deg F] and with the wall temperature of the boiling region
TB_P0 = 449.8772  # [psia] the pressure about which the entropy fit is written
TB_S0 = 1.5154  # [Btu/lb/R] the entropy fit at the initial state
TB_DS_DP = -0.00023  # [Btu/lb/R per psi]
TB_DS_DH = 0.01  # [1/R] the coefficient of the enthalpy in the entropy fit
TB_HF, TB_HFG = 109.42, 1013.2  # [Btu/lb] the condenser: saturated liquid, latent heat
TB_SF, TB_SFG = 0.2009, 1.68  # [Btu/lb/R] and their entropies
TB_ETA = 0.82  # the efficiency of the block
TB_KJ_BTU = 1.0551  # [kJ/Btu] the unit factor of the block: MW = 1.0551e-3 lb/s Btu/lb


def load(path=FILE):
    """The data file as {"t": t, case: {channel: array}}; L3 is formed from L1 and L2."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    names = lines[0].strip().split(",")
    data = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]])
    out = {"t": data[:, 0]}
    for j, name in enumerate(names[1:], start=1):
        case, channel = name.split(".")
        out.setdefault(case, {})[channel] = data[:, j]
    for case in CASES:
        out[case]["L3"] = L_SG - out[case]["L1"] - out[case]["L2"]
    return out


def _fits(p):
    """The saturation properties of the model: Tsat [deg F], hf, hg [Btu/lb], vf [ft3/lb]."""
    return 0.0771 * p + 428.23, 0.119 * p + 434.05, -0.0667 * p + 1270.7, 4e-6 * p + 0.0175


def _dp_dt(p, m_su, q_kw, t_sat=None, m_sp=0.0):
    t_fit, hf, hg, vf = _fits(p)
    A = PZ_R * ((t_fit if t_sat is None else t_sat) + 460.67) / PZ_DEN
    B = p * vf / PZ_DEN
    k = B * (hg - hf) / (A - B)
    rhs = (hg - hf) / A + B * (hg - hf) / (A * (A - B)) + PZ_MW0 * (0.119 - 0.185 * vf)
    h_su = PZ_H_HL if m_su > 0.0 else hf  # an outsurge leaves as saturated liquid
    return (0.948 * q_kw + (k - hf + h_su) * m_su + (k - hf + PZ_H_CL) * m_sp) / rhs


def model_pressure(t, T, q_kw=None, sg_term=None, t_sat=None):
    """The pressure of the original pressurizer [Pa, change from the start] for the temperatures
    T = {"T_C1", "T_HL", "T_P1", "T_P2", "T_DR"} [degC] on the grid t and the heater power q_kw.
    `sg_term`: (lump, gain) for the steam-generator term of the surge flow rate (default: the
    model's, T_P2 with 23.46); `t_sat`: a held saturation temperature [deg F] in place of the
    model's fit. Explicit midpoint on the grid."""
    gains = dict(PZ_GAINS)
    if sg_term is not None:
        del gains["T_P2"]
        gains[sg_term[0]] = sg_term[1]
    m_su = sum(g * np.gradient(T[k] * 1.8, t) for k, g in gains.items())
    q = np.zeros(len(t)) if q_kw is None else q_kw
    p = np.empty(len(t))
    p[0] = PZ_P0
    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        k1 = _dp_dt(p[i], m_su[i], q[i], t_sat)
        k2 = _dp_dt(p[i] + 0.5 * h * k1, 0.5 * (m_su[i] + m_su[i + 1]), q[i], t_sat)
        p[i + 1] = p[i] + h * k2
    return (p - PZ_P0) * PSI


def run_code(case, steady=None):
    """One case on the 2016 code path with the feedwater held; the result of
    validate_plant_natural.run_case with the grid cleared of the doubled break times."""
    x0, u0, pl = steady if steady is not None else Plant(vps.code_path_params("C")).steady_state()
    r = vpn.run_case("2016", case, steady=(x0, u0, pl))
    keep = np.r_[True, np.diff(r["t"]) > 1e-9]
    names = list(pl.state_names)
    r["tk"] = r["t"][keep]
    r["change"] = {k: r["X"][keep, names.index(k)] - x0[names.index(k)] for k in names}
    r["change"]["m_C"] = np.interp(r["tk"], r["ch"]["t"], r["ch"]["m_C"]) - r["o0"]["m_C"]
    return r


def distance(t, model, t_stored, stored):
    """(largest distance / largest stored excursion [%], model end, stored end, the largest
    stored excursion) of two changes from the initial state; the model on its own grid, the
    stored curve interpolated on it, the instant of the step left out (module docstring)."""
    s = np.interp(t, t_stored, stored - stored[0])
    use = np.abs(t - T_STEP) > 1e-6
    span = np.abs(s[use]).max()
    return 100.0 * np.abs(model - s)[use].max() / span, model[-1], s[-1], span


def compare(r, stored, t_stored):
    """The channels of one run against the stored run: {channel: (distance %, model end,
    stored end, span)} in the units of CHANNELS."""
    out = {}
    for ch, (_, f) in CHANNELS.items():
        d, a, b, span = distance(r["tk"], r["change"][ch], t_stored, stored[ch])
        out[ch] = (d, a * f, b * f, span * f)
    return out


def pressure_block(r, case, stored, t_stored):
    """The stored pressure against the pressure equation of the model, driven by the
    temperatures of the code: with the model's two features, and with each one replaced by the
    script's. Returns {name: (distance %, end [kPa])} and the stored end [kPa]."""
    t = r["tk"]
    names = ("T_C1", "T_HL", "T_P1", "T_P2", "T_DR")
    T = {k: r["change"][k] for k in names}
    q = np.where((t >= T_STEP) & (t < vpn.T_QH_OFF), 100.0, 0.0) if case == "qh" else None
    forms = {
        "the code itself": r["change"]["p_P"],
        "the equation of the model": model_pressure(t, T, q),
        "  with the surge term of the script": model_pressure(t, T, q, sg_term=SCRIPT_SG_TERM),
        "  with the saturation temperature of the script": model_pressure(
            t, T, q, t_sat=T_SAT_TRUE
        ),
        "  with both": model_pressure(t, T, q, sg_term=SCRIPT_SG_TERM, t_sat=T_SAT_TRUE),
    }
    out = {}
    for name, p in forms.items():
        d, a, b, _ = distance(t, p, t_stored, stored["p_P"])
        out[name] = (d, a / 1e3)
    return out, b / 1e3


def model_steam_enthalpy(p_S, T_M2):
    """The steam enthalpy that the turbine of the model takes [Btu/lb]: algebraic in the steam
    pressure [Pa] and the wall temperature of the boiling region [degC], each as its change
    from the first sample."""
    return TB_H0 + TB_DH_DP * (p_S - p_S[0]) / PSI + TB_DH_DT * (T_M2 - T_M2[0]) * 1.8


def model_turbine(p_S, h_o, m_So, p_S0=TB_P0 * PSI, ds_dh=TB_DS_DH):
    """The turbine of the model, paper 1 Eq. (S3): (P_m [W], exhaust enthalpy [Btu/lb]) from
    the steam pressure [Pa], the steam enthalpy [Btu/lb] and the steam flow rate [kg/s].
    `p_S0` [Pa] is the pressure about which the entropy fit is written: the constant of the
    block, or the initial pressure of a run of the code. `ds_dh` stands in the place of the
    coefficient of the enthalpy in that fit."""
    s = TB_S0 + TB_DS_DP * (p_S - p_S0) / PSI + ds_dh * (h_o - TB_H0)
    h_cs = TB_HF + TB_HFG * (s - TB_SF) / TB_SFG
    h_c = h_o - TB_ETA * (h_o - h_cs)
    return 1e3 * TB_KJ_BTU * (m_So / LB) * (h_o - h_c), h_c


def turbine_stored(run, plant=None):
    """The stored feedwater run through the two turbines, without a run of the code. `run` is
    the case "tsi" of load(); `plant` evaluates Eq. (53) of paper 1 (the 2016 variant: 0.83
    and 20 kPa). Pairs are (start, 300 s)."""
    plant = plant if plant is not None else Plant(vpn.DESIGNS["2016"])
    p, m, h = run["p_S"], run["m_So"], run["h_o"] / BTU_LB
    fits, _ = model_turbine(p, h, m)
    ends = (0, -1)
    eq53 = np.array([plant.turbine_power(p[i], run["h_o"][i], m[i])[0] for i in ends])
    T_R = props.T_ph(p[0], run["h_o"][0]) * 1.8  # [R] the inlet state
    thermo, _ = model_turbine(p, h, m, ds_dh=1.0 / T_R)
    work = fits / m
    return {
        "stored P_m [MW]": tuple(run["P_m"][list(ends)] / 1e6),
        "fits P_m [MW]": tuple(fits[list(ends)] / 1e6),
        "fits against stored P_m [MW]": float(np.abs(fits - run["P_m"]).max() / 1e6),
        "fit against stored h_o [Btu/lb]": float(
            np.abs(model_steam_enthalpy(p, run["T_M2"]) - h).max()
        ),
        "Eq. (53) P_m [MW]": tuple(eq53 / 1e6),
        "steam flow [%]": float(100.0 * (m[-1] / m[0] - 1.0)),
        "specific work, fits [%]": float(100.0 * (work[-1] / work[0] - 1.0)),
        "specific work, Eq. (53) [%]": float(100.0 * (eq53[1] / m[-1] / (eq53[0] / m[0]) - 1.0)),
        "inlet T [R]": float(T_R),
        "1/T [1/R]": float(1.0 / T_R),
        "coefficient / (1/T)": float(TB_DS_DH * T_R),
        "exhaust per unit of h_o": TB_HFG * TB_DS_DH / TB_SFG,
        "fits with 1/T, P_m [MW]": tuple(thermo[list(ends)] / 1e6),
    }


def turbine_on_run(r, plant, stored=None, t_stored=None):
    """The fits of the model on one feedwater run of the code: its own steam pressure, wall
    temperature of the boiling region and steam flow rate, each from its own initial state,
    beside the turbine of the run, Eq. (53). With `stored` (the run that this run of the code
    is to return), the distance of the fitted mechanical power from the stored one, as
    `distance` gives it."""
    names = list(plant.state_names)
    keep = np.r_[True, np.diff(r["t"]) > 1e-9]
    t = r["t"][keep]
    p = r["X"][keep, names.index("p_S")]
    h_state = r["X"][keep, names.index("h_o")]
    m = np.interp(t, r["ch"]["t"], r["ch"]["m_So"])
    h = model_steam_enthalpy(p, r["X"][keep, names.index("T_M2")])
    fits, _ = model_turbine(p, h, m, p_S0=p[0])
    out = {
        "dP [MW]": float(r["delta"]["P [MW]"]),
        "steam flow [%]": float(100.0 * (m[-1] / m[0] - 1.0)),
        "dh_o, state [kJ/kg]": float((h_state[-1] - h_state[0]) / 1e3),
        "dh_o, fit [kJ/kg]": float((h[-1] - h[0]) * BTU_LB / 1e3),
        "Eq. (53) dP_m [MW]": float(r["delta"]["P_m [MW]"]),
        "fits dP_m [MW]": float((fits[-1] - fits[0]) / 1e6),
    }
    if stored is not None:
        d, _, b, span = distance(t, fits - fits[0], t_stored, stored["P_m"])
        out.update(
            {
                "stored dP_m [MW]": float(b / 1e6),
                "distance [%]": float(d),
                "largest stored [MW]": float(span / 1e6),
            }
        )
    return out


def compute(cases=CASES, step_size=True, pressure=True, turbine=True):
    """The comparison. `runs`: {case: {channel: (...)}}; `step`: the feedwater case with the
    printed step; `pressure`: the third block; `qh_T_P1_ratio`: (min, max) of stored / code
    between 40 and 300 s; `turbine`: the fourth block (`turbine_stored`, with `code` and
    `variant` from `turbine_on_run`; one more run, the 2016 variant of paper 1)."""
    stored = load()
    ts = stored["t"]
    steady = Plant(vps.code_path_params("C")).steady_state()
    out = {"runs": {}, "pressure": {}}
    for case in cases:
        r = run_code(case, steady)
        if turbine and case == "tsi":
            variant = Plant(vpn.DESIGNS["2016"]).steady_state()
            out["turbine"] = turbine_stored(stored[case], variant[2])
            out["turbine"]["code"] = turbine_on_run(r, steady[2], stored[case], ts)
            out["turbine"]["variant"] = turbine_on_run(
                vpn.run_case("2016", "tsi", steady=variant), variant[2]
            )
        out["runs"][case] = compare(r, stored[case], ts)
        if pressure:
            out["pressure"][case] = pressure_block(r, case, stored[case], ts)
        if case == "qh":
            late = r["tk"] >= 40.0
            s = np.interp(r["tk"], ts, stored[case]["T_P1"] - stored[case]["T_P1"][0])
            ratio = s[late] / r["change"]["T_P1"][late]
            out["qh_T_P1_ratio"] = (float(ratio.min()), float(ratio.max()))
        if case == "tsi":
            out["tsi_flows"] = {
                "stored m_So start [kg/s]": float(stored[case]["m_So"][0]),
                "stored m_So end [kg/s]": float(stored[case]["m_So"][-1]),
                "code m_So end [kg/s]": float(r["ch"]["m_So"][-1]),
                "code m_Si [kg/s]": float(steady[2].evaluate(steady[0], steady[1]).m_Si),
                "stored dP_m [MW]": float((stored[case]["P_m"][-1] - stored[case]["P_m"][0]) / 1e6),
            }
    if step_size and "tsi" in cases:
        out["step"] = compare(run_code("tsi_printed", steady), stored["tsi"], ts)
    return out


TITLE = {
    "rho5c": "reactivity +5 cents",
    "tsi": f"feedwater temperature +15 deg F ({DT_SI:.3f} K)",
    "qh": "heater +100 kW, 20 to 120 s",
    "cl5": "valve +5 %",
}


def _table(rows, mark=()):
    print(
        f"  {'':6s}{'largest stored':>16s}{'end, stored':>14s}{'end, code':>14s}{'distance':>10s}"
    )
    for ch, (d, a, b, span) in rows.items():
        unit = CHANNELS[ch][0]
        flag = "  <- not returned" if ch in mark else ""
        print(f"  {ch:6s}{span:11.4g} {unit:4s}{b:+14.4g}{a:+14.4g}{d:8.1f} %{flag}")


def main():
    res = compute()
    print("THE 2016 CODE (valve law, feedwater flow held) AGAINST THE STORED RUNS OF THE MODEL")
    print("  changes from the initial state over 300 s; distance = largest distance / largest")
    print("  stored excursion; the instant of the step left out")
    for case in CASES:
        print(f"case {case}: {TITLE[case]}")
        _table(res["runs"][case], mark=[ch for c, ch in EXCEPTIONS if c == case])
        print()
    rows = [
        (c, ch, v[0])
        for c in CASES
        for ch, v in res["runs"][c].items()
        if (c, ch) not in EXCEPTIONS
    ]
    worst = sorted(rows, key=lambda x: -x[2])[:4]
    print(
        f"  {len(rows)} channels outside the four named ones: the largest distances are "
        + ", ".join(f"{d:.1f} % ({c} {ch})" for c, ch, d in worst)
    )
    f = res["tsi_flows"]
    print(
        f"  the feedwater run: stored steam flow {f['stored m_So start [kg/s]']:.3f} -> "
        f"{f['stored m_So end [kg/s]']:.3f} kg/s, code {f['code m_So end [kg/s]']:.3f} kg/s at "
        f"the end, feedwater held at {f['code m_Si [kg/s]']:.3f} kg/s; stored mechanical power "
        f"{f['stored dP_m [MW]']:+.3f} MW"
    )
    print()
    print("THE SIZE OF THE FEEDWATER STEP: the same case with the step that the 2016 paper prints")
    print(f"case tsi_printed: feedwater temperature +{DT_SI_PRINTED} K")
    _table(res["step"], mark=["p_P"])
    a, b = res["runs"]["tsi"], res["step"]
    print(
        "  end change, code / stored, with 15 deg F: "
        + ", ".join(f"{ch} {a[ch][1] / a[ch][2]:.3f}" for ch in a if ch != "p_P")
    )
    print(
        f"  end change, code / stored, with {DT_SI_PRINTED} K:  "
        + ", ".join(f"{ch} {b[ch][1] / b[ch][2]:.3f}" for ch in b if ch != "p_P")
    )
    print(f"  the two steps: {DT_SI:.4f} / {DT_SI_PRINTED} = {DT_SI / DT_SI_PRINTED:.3f}")
    print()
    print("THE PRESSURIZER PRESSURE: the pressure equation of the model, driven by the")
    print("temperatures of the code (end change in kPa; distance as above)")
    for case in CASES:
        forms, stored_end = res["pressure"][case]
        print(f"case {case}: stored {stored_end:+.2f} kPa")
        for name, (d, end) in forms.items():
            print(f"  {name:48s}{end:+10.2f} kPa{d:8.1f} %")
    print(
        f"  the fit of the model gives a saturation temperature of {_fits(1800.0)[0]:.1f} deg F "
        f"at 1800 psia; the steam tables give {T_SAT_TRUE:.1f}"
    )
    lo, hi = res["qh_T_P1_ratio"]
    print()
    print(
        f"THE HEATER PULSE, T_P1: stored / code between 40 and 300 s is {lo:.3f} to {hi:.3f}; "
        f"the other channels of the run are within "
        f"{max(v[0] for ch, v in res['runs']['qh'].items() if ch != 'T_P1'):.1f} %"
    )
    print()
    report_turbine(res["turbine"])


def report_turbine(tb):
    def pair(key):
        a, b = tb[key]
        return f"{a:.6f} -> {b:.6f} MW ({b - a:+.4f})"

    print("THE TURBINE OF THE MODEL, the feedwater run (paper 1, Eq. (S3), against its Eq. (53))")
    print(f"  stored mechanical power                        {pair('stored P_m [MW]')}")
    print(f"  the fits of the model on the stored inlet      {pair('fits P_m [MW]')}")
    print(
        f"    largest distance from the stored power {tb['fits against stored P_m [MW]']:.1e} MW; "
        f"the stored steam enthalpy from its fit {tb['fit against stored h_o [Btu/lb]']:.1e} Btu/lb"
    )
    print(f"  Eq. (53), 0.83 and 20 kPa, on the stored inlet {pair('Eq. (53) P_m [MW]')}")
    w_fit, w_eq = tb["specific work, fits [%]"], tb["specific work, Eq. (53) [%]"]
    print(
        f"    steam flow rate {tb['steam flow [%]']:+.2f} %; specific work: the fits "
        f"{w_fit:+.2f} %, Eq. (53) {w_eq:+.2f} %"
    )
    print(
        f"  the coefficient of the enthalpy in the entropy fit is {TB_DS_DH}; at the inlet state "
        f"({tb['inlet T [R]']:.1f} R) 1/T = {tb['1/T [1/R]']:.6f}: {tb['coefficient / (1/T)']:.2f} "
        f"times; the isentropic exhaust enthalpy changes {tb['exhaust per unit of h_o']:.2f} "
        "times as much as the steam enthalpy"
    )
    print(f"  the fits with 1/T in its place                 {pair('fits with 1/T, P_m [MW]')}")
    for key, name in (
        ("code", "the 2016 code, feedwater held"),
        ("variant", "the 2016 variant of paper 1, feedwater following"),
    ):
        r = tb[key]
        print(
            f"  {name}: reactor power {r['dP [MW]']:+.3f} MW, steam flow rate "
            f"{r['steam flow [%]']:+.2f} %, steam enthalpy {r['dh_o, state [kJ/kg]']:+.2f} kJ/kg "
            f"(its state) and {r['dh_o, fit [kJ/kg]']:+.2f} (the fit of the model)"
        )
        print(
            f"    Eq. (53) of the run {r['Eq. (53) dP_m [MW]']:+.4f} MW; the fits of the model "
            f"{r['fits dP_m [MW]']:+.4f} MW"
        )
        if "distance [%]" in r:
            print(
                f"    the stored run {r['stored dP_m [MW]']:+.4f} MW; the fits on the run of the "
                f"code are within {r['distance [%]']:.1f} % of its largest excursion "
                f"({r['largest stored [MW]']:.4f} MW) over the 300 s"
            )


if __name__ == "__main__":
    main()
