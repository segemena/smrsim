"""Natural (uncontrolled) response of the coupled plant, all three variants: the four
disturbances of PNE 2016 Sec. 8.2 (paper 1 Part 3, figures 10-12; figure plan Q5, agreed
2026-09-20 -- docs/DECISIONS.md "Decisions taken (2026-09-20)").

Assignment (one for all three variants, the presets' defaults -- like for like with the
step-4c 2016 runs of validate_plant_full.py, which stays the step-4c record):
  steam_sink="valve_law", feedwater="follow", turbine="isentropic_live", no control.

Variants: 2016 = PLANT_DISSERTATION, DCA2020 = PLANT_DCA2020, US460 = PLANT_US460.

Cases (steps at t = 20 s, 300 s, BDF; the same step on every variant -- reactivity in
cents and the valve in percent, the temperature and the heater power absolute):
  rho5c  rho_ext +5 cents (0.05 beta of the variant)
  tsi    T_Si +15 deg F (8.33 K) on all three: the step of the stored run of the 2016 study
         (validate_plant_full.DT_SI, so the 2016 rows stay identical; the user's Q37 (b),
         DECISIONS 2026-11-28, later (12)). Until 2026-11-28 the step was the +7.425 K that the
         2016 paper prints (5 % of its 148.5 C), which is the case "tsi_printed" now. A
         temperature difference is the disturbance -- 5 % of each variant's own Celsius value
         (+7.445 / +6.056 K, the runs until 2026-10-03) is unit-dependent (DECISIONS
         2026-09-20, later, item 2)
  qh     Q_h +100 kW between 20 and 120 s (an absolute pulse, as printed)
  cl5    C_L +5 %

Harness: validate_plant_full.simulate_aug generalised to nx states -- the same piecewise
BDF call with the two conservation quadratures (z1' = m_su + m_sp, z2' = m_Si - m_So), the
plant's default_atol + [1e-8, 1e-8]. For the 20-state 2016 plant this is the step-4c call
term by term, so its rows equal validate_plant_full's (tests/test_plant_natural.py). The SG
residual of the tsi case is not a leak: the secondary inventory is algebraic in T_Si, and
the report prints the jump the stepped input gives it at the rest state beside the residual
(they agree).

Insurge check (`insurge_sign`, the last block of the report): on the rho5c case the
primary pressure FALLS on the 2016 variant and RISES on the two later ones. The cause is
not the equilibrium / non-equilibrium vapour model but the riser subcooling: each variant's
pressurizer run alone, in its EQUILIBRIUM form, with +2 kg/s for 100 s at the plant's rest
T_HL gives the same sign split. The equilibrium pressure equation's insurge term is
m_su (h_HL - h_f + k), k = B h_fg / (A - B): the pressure rises when the compression k
exceeds the heat h_f - h_HL the insurge takes to reach saturation.

No reference curve exists for the DCA2020 / US460 rows: they are the model's own natural
response, reported; the 2016 rows carry the PNE 2016 Table 5 end states (D29: directions
agree, magnitudes 1.4-2x). `main()` prints the end-state deltas and writes
validate_plant_natural.png.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy.integrate import solve_ivp
from validate_plant_full import CENT, DT_SI, DT_SI_PRINTED, T_END, T_STEP, TABLE_5

from smrsim import PLANT_DCA2020, PLANT_DISSERTATION, PLANT_US460, Plant, Pressurizer, props

DESIGNS = {"2016": PLANT_DISSERTATION, "DCA2020": PLANT_DCA2020, "US460": PLANT_US460}
CASES = ("rho5c", "tsi", "qh", "cl5")
T_QH_OFF = 120.0
Q_H_PULSE = 1e5  # [W]
REL_STEP = 0.05  # the valve step
M_INSURGE, T_INSURGE = 2.0, 100.0  # [kg/s], [s] the insurge check (validate_components')
STATES = ("P", "T_F", "T_C2", "T_HL", "T_DR", "L1", "L2", "p_S", "T_P1", "p_P")
OUTPUTS = ("P_m", "m_su", "rho", "m_C", "m_So", "L3", "superheat", "T_So", "T_avg")


def make_u(u0, case, beta):
    """u(t) for one case; returns (u_of_t, discontinuity times)."""
    u0 = np.asarray(u0, float)

    def at(t):
        u = u0.copy()
        if t >= T_STEP:
            if case == "rho5c":
                u[0] += CENT * beta
            elif case == "tsi":
                u[3] += DT_SI
            elif case == "tsi_printed":
                u[3] += DT_SI_PRINTED
            elif case == "qh":
                u[1] = Q_H_PULSE if t < T_QH_OFF else 0.0
            elif case == "cl5":
                u[2] *= 1.0 + REL_STEP
            else:
                raise ValueError(case)
        return u

    return at, ((T_STEP, T_QH_OFF) if case == "qh" else (T_STEP,))


def simulate_aug(pl, x0, u_of_t, breaks, t_end=T_END, dt_out=0.1, rtol=1e-7):
    """validate_plant_full.simulate_aug for a plant of any state count (the input held per
    segment, as there)."""
    nx = pl.nx

    def rhs(t, xz, u):
        e = pl.evaluate(xz[:nx], u)
        return np.concatenate([e.dx, [e.m_su + u[5], e.m_Si - e.m_So]])

    atol = np.concatenate([pl.default_atol(), [1e-8, 1e-8]])
    edges = [0.0, *[b for b in breaks if b < t_end], t_end]
    ts, Xs = [], []
    xz = np.concatenate([np.asarray(x0, float), [0.0, 0.0]])
    for a, b in zip(edges[:-1], edges[1:]):
        t_eval = np.arange(a, b - 1e-12, dt_out)
        sol = solve_ivp(
            rhs,
            (a, b),
            xz,
            method="BDF",
            t_eval=np.append(t_eval, b),
            rtol=rtol,
            atol=atol,
            args=(u_of_t(0.5 * (a + b)),),
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        ts.append(sol.t)
        Xs.append(sol.y.T)
        xz = sol.y[:, -1]
    t = np.concatenate(ts)
    XZ = np.vstack(Xs)
    return t, XZ[:, :nx], XZ[:, nx], XZ[:, nx + 1]


def channels(pl, t, X, u_of_t, stride=5):
    """Algebraic outputs on the 0.5-s grid (outputs() costs ~10 ms per call)."""
    idx = np.unique(np.r_[0 : len(t) : stride, len(t) - 1])
    out = {k: np.empty(len(idx)) for k in OUTPUTS}
    for j, i in enumerate(idx):
        o = pl.outputs(X[i], u_of_t(t[i]))
        for k in OUTPUTS:
            out[k][j] = o[k]
    out["t"] = t[idx]
    return out


def run_case(name, case, steady=None):
    """One variant, one case. `steady` = (x0, u0, plant) if already solved. Returns the
    trajectory (t, X by state name in `x`), the algebraic channels `ch` (0.5-s grid), the
    initial outputs `o0`, the end-state deltas and the conservation residuals."""
    x0, u0, pl = steady if steady is not None else Plant(DESIGNS[name]).steady_state()
    u_of_t, breaks = make_u(u0, case, pl.p.core.beta)
    t, X, z_su, z_inv = simulate_aug(pl, x0, u_of_t, breaks)
    ch = channels(pl, t, X, u_of_t)
    o0 = pl.outputs(x0, u0)
    i = {k: pl.state_names.index(k) for k in (*STATES, "m_l", "m_v")}
    m_pz = X[:, i["m_l"]] + X[:, i["m_v"]]
    inv_end = pl.outputs(X[-1], u_of_t(t[-1]))["m_S_inventory"]
    # the inventory is algebraic in T_Si (the subcooled mean density): the stepped input
    # moves it at the rest state with no flow imbalance (the step-4c property,
    # tests/test_plant_transients.py) -- the tsi case's residual is this jump
    inv_jump = pl.outputs(x0, u_of_t(T_STEP))["m_S_inventory"] - o0["m_S_inventory"]
    delta = {
        "P [MW]": (X[-1, i["P"]] - x0[i["P"]]) / 1e6,
        "P [%]": 100.0 * (X[-1, i["P"]] / x0[i["P"]] - 1.0),
        "P_m [MW]": (ch["P_m"][-1] - o0["P_m"]) / 1e6,
        "T_F [C]": X[-1, i["T_F"]] - x0[i["T_F"]],
        "T_C2 [C]": X[-1, i["T_C2"]] - x0[i["T_C2"]],
        "T_HL [C]": X[-1, i["T_HL"]] - x0[i["T_HL"]],
        "T_DR [C]": X[-1, i["T_DR"]] - x0[i["T_DR"]],
        "T_P1 [C]": X[-1, i["T_P1"]] - x0[i["T_P1"]],
        "m_C [kg/s]": ch["m_C"][-1] - o0["m_C"],
        "m_C [%]": 100.0 * (ch["m_C"][-1] / o0["m_C"] - 1.0),
        "L1 [m]": X[-1, i["L1"]] - x0[i["L1"]],
        "L2 [m]": X[-1, i["L2"]] - x0[i["L2"]],
        "L3 [m]": ch["L3"][-1] - o0["L3"],
        "p_S [MPa]": (X[-1, i["p_S"]] - x0[i["p_S"]]) / 1e6,
        "p_P [MPa]": (X[-1, i["p_P"]] - x0[i["p_P"]]) / 1e6,
    }
    P = X[:, i["P"]]
    return {
        "t": t,
        "X": X,
        "x": {k: X[:, i[k]] for k in STATES},
        "x0": {k: float(x0[i[k]]) for k in STATES},
        "ch": ch,
        "o0": {k: float(o0[k]) for k in OUTPUTS},
        "delta": delta,
        "extrema": {
            "P_prompt [%]": 100.0 * (P[(t >= T_STEP) & (t <= T_STEP + 5.0)].max() / P[0] - 1.0),
            "rho_end": ch["rho"][-1],
            "superheat_min [K]": ch["superheat"].min(),
            "p_P_max [MPa]": (X[:, i["p_P"]].max() - x0[i["p_P"]]) / 1e6,
            # the largest power deviation over the run and its time (the qh case's bound in
            # paper 1 Sec. 5.1: the 2016 line peaks during the pulse; H-7, 2026-11-06)
            "dP_abs_max [%]": 100.0 * (P / P[0] - 1.0)[np.argmax(np.abs(P / P[0] - 1.0))],
            "t_dP_abs_max [s]": t[np.argmax(np.abs(P / P[0] - 1.0))],
            "m_su_abs_max [kg/s]": np.abs(ch["m_su"]).max(),
        },
        "conservation": {
            "pz residual [kg]": (m_pz[-1] - m_pz[0]) - z_su[-1],
            "SG residual [kg]": (inv_end - o0["m_S_inventory"]) - z_inv[-1],
            "SG input jump [kg]": inv_jump,
        },
    }


def table5_deltas(case):
    """PNE 2016 Table 5 end-state deltas [P] (new-model column) for the 2016 markers."""
    return {k: TABLE_5[case][k] - TABLE_5["initial"][k] for k in TABLE_5[case]}


def insurge_sign(name, steady=None):
    """One variant's pressurizer ALONE, in the equilibrium form, at the plant's rest state
    (module docstring): the riser subcooling T_sat(p_P0) - T_HL0 [K], the two terms whose
    difference sets the sign of the insurge response, h_f - h_HL and k = B h_fg / (A - B)
    [kJ/kg], and the pressure change for +2 kg/s over 100 s at T_HL0 [kPa]."""
    x0, _, pl = steady if steady is not None else Plant(DESIGNS[name]).steady_state()
    p0, T_HL, T_DR = (float(x0[pl.state_names.index(k)]) for k in ("p_P", "T_HL", "T_DR"))
    pz = Pressurizer(pl.p.pressurizer.with_(vapor="equilibrium"))
    xp, _ = pz.steady_state(p_P=p0, T_HL=T_HL, T_DR=T_DR)
    A, B, _, h_f, h_fg, _ = pz.coefficients(*xp)
    h_HL, _ = pz.enthalpies(p0, T_HL, T_DR)
    _, X = pz.simulate(xp, lambda t: (0.0, M_INSURGE, 0.0, T_HL, T_DR), T_INSURGE, dt_out=1.0)
    return {
        "T_sat - T_HL [K]": props.T_sat(p0) - 273.15 - T_HL,
        "h_f - h_HL [kJ/kg]": (h_f - h_HL) / 1e3,
        "k [kJ/kg]": B * h_fg / (A - B) / 1e3,
        "dp_P [kPa]": (X[-1, 0] - p0) / 1e3,
    }


def compute(designs=tuple(DESIGNS), cases=CASES):
    out = {}
    for name in designs:
        steady = Plant(DESIGNS[name]).steady_state()
        out[name] = {c: run_case(name, c, steady) for c in cases}
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = compute()
    keys = ("P [%]", "P [MW]", "T_F [C]", "T_C2 [C]", "T_P1 [C]", "T_HL [C]", "T_DR [C]")
    keys += ("m_C [%]", "m_C [kg/s]", "p_S [MPa]", "p_P [MPa]", "L1 [m]", "L2 [m]", "L3 [m]")
    keys += ("P_m [MW]",)
    for c in CASES:
        print(f"case {c}: end-state deltas at {T_END:.0f} s")
        print(f"  {'':12s}" + "".join(f"{n:>12s}" for n in res))
        for k in keys:
            print(f"  {k:12s}" + "".join(f"{res[n][c]['delta'][k]:+12.4f}" for n in res))
        for k in ("P_prompt [%]", "rho_end", "superheat_min [K]"):
            print(f"  {k:18s}" + "".join(f"{res[n][c]['extrema'][k]:+12.4g}" for n in res))
        for k in ("dP_abs_max [%]", "t_dP_abs_max [s]", "m_su_abs_max [kg/s]"):
            print(f"  {k:18s}" + "".join(f"{res[n][c]['extrema'][k]:+12.4f}" for n in res))
        for k in ("pz residual [kg]", "SG residual [kg]", "SG input jump [kg]"):
            print(f"  {k:18s}" + "".join(f"{res[n][c]['conservation'][k]:+12.2e}" for n in res))
        if c in TABLE_5:
            d = table5_deltas(c)
            print("  PNE 2016 Table 5 [P]: " + ", ".join(f"{k} {v:+.3f}" for k, v in d.items()))
        print()
    ins = {n: insurge_sign(n) for n in DESIGNS}
    print(
        f"insurge check (the p_P sign of rho5c): each pressurizer alone, equilibrium form, "
        f"+{M_INSURGE:g} kg/s for {T_INSURGE:g} s at the plant's rest T_HL"
    )
    print(f"  {'':20s}" + "".join(f"{n:>12s}" for n in ins))
    for k in next(iter(ins.values())):
        print(f"  {k:20s}" + "".join(f"{ins[n][k]:+12.2f}" for n in ins))
    print("  dp_P > 0 where k > h_f - h_HL: the compression exceeds the insurge's subcooling")
    print()

    fig, ax = plt.subplots(4, 4, figsize=(16, 12), sharex=True)
    for r, c in enumerate(CASES):
        for name, rr in res.items():
            d = rr[c]
            ax[r, 0].plot(d["t"], 100.0 * (d["x"]["P"] / d["x0"]["P"] - 1.0), label=name)
            ax[r, 1].plot(d["ch"]["t"], 100.0 * (d["ch"]["m_C"] / d["o0"]["m_C"] - 1.0))
            ax[r, 2].plot(d["t"], (d["x"]["p_S"] - d["x0"]["p_S"]) / 1e3)
            ax[r, 3].plot(d["t"], (d["x"]["p_P"] - d["x0"]["p_P"]) / 1e3)
        ax[r, 0].set_ylabel(f"{c}\ndP [%]")
        ax[r, 1].set_ylabel("dm_C [%]")
        ax[r, 2].set_ylabel("dp_S [kPa]")
        ax[r, 3].set_ylabel("dp_P [kPa]")
    ax[0, 0].legend()
    for a in ax[-1]:
        a.set_xlabel("t [s]")
    fig.suptitle("Natural response, three variants (deviations from the initial steady state)")
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(__file__), "validate_plant_natural.png"), dpi=110)


if __name__ == "__main__":
    main()
