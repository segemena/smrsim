"""Coupled-plant transients (step 4c): the four dissertation Sec. 4.4.2 cases, the
eigenvalue analysis, conservation checks, and the Sec. 4.5.1 uncontrolled baseline.

References: dissertation Sec. 4.4.2 / 4.5.1; PNE 2016 paper Sec. 8.2, Figs. 7-18 and
Table 5 (exact post-transient end states for the rho and T_Si cases,
reference/papers/README.md). All steps at t = 20 s, 300 s, BDF.

Cases:
  rho5c  rho_ext +5 cents (+3.5e-4)         -> P 161.4 MW, p_S up, p_P DOWN (insurge of
                                               subcooled liquid), L3 up, L2 down
  tsi    T_Si +15 deg F (8.33 K)            -> P 158.4 MW, rho min ~ -1.78e-5, L1 down,
                                               p_S down, m_C -2.6 kg/s. The 2016 paper prints
                                               the step as +5 % of 148.5 C, 7.425 K; its
                                               stored run had 15 deg F (DT_SI below)
  qh     Q_h +100 kW between 20 and 120 s   -> p_P up, HELD after 120 s (PNE Fig. 17),
                                               small +P
  cl5    C_L +5 %                           -> p_S dips, P_m prompt jump, m_su < 0,
                                               p_P down to a new level, P ~161.4 MW

Models:
  A "dissertation": PLANT_DISSERTATION (enthalpy-form energy bookkeeping, live
    properties, isentropic turbine). P_m is compared as DEVIATIONS (D28: the paper's
    P_mech level 45.4 MW is eta_th-calibrated; the Table C.1 enthalpy chain gives 47.6).
  B "bridge": PLANT_MATLAB_2016 with the valve law and follow feedwater switched on
    (the .m fixed both flows; the paper's Simulink had the valve). Reported, not asserted:
    its SG carries the frozen inv(D) linearisation (D14) and frozen h_o (D15).

Sec. 4.5.1 baseline (for step 6): "a 5 % step increase in the load", uncontrolled,
settles at ~166 MW with P_m +1.7 MW and p_P falling. That is NOT the cl5 case (161.4 MW):
166 MW corresponds to the steam FLOW held at +5 % (steam_sink="fixed", C_L x 1.05), which
this script runs alongside cl5 to confirm the reading.

Conservation (augmented quadratures integrated by the same BDF call):
  z1' = m_su + m_sp   vs  the pressurizer mass change  (target < 1e-6 kg relative to run)
  z2' = m_Si - m_So   vs  the SG secondary inventory change

`main()` prints everything and writes validate_plant_full.png.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.integrate import solve_ivp

from smrsim import PLANT_DISSERTATION, PLANT_MATLAB_2016, Plant

T_STEP = 20.0
T_END = 300.0
CENT = 0.05  # 5 cents in beta units
# The feedwater-temperature step [K]. DT_SI is the step of the case "tsi" in every script of
# the repository since 2026-11-28 (the user's Q37 (b), DECISIONS of that day, later (12)): 15
# deg F, 5 % of the 300 deg F of the feedwater, the step of the stored run of the 2016 study
# (reference/arda2016_simulink_runs.csv; the size is an inference from that run and from the
# model files, validation/validate_plant_stored_runs.py). DT_SI_PRINTED is the step that the
# 2016 paper and the dissertation print, 5 % of 148.5 deg C; Zhang and Zhong (2026) took it,
# and the case "tsi_printed" keeps it for the comparison with them.
DT_SI = 15.0 / 1.8
DT_SI_PRINTED = 7.425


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
                u[1] = 1e5 if t < 120.0 else 0.0
            elif case == "cl5":
                u[2] *= 1.05
            else:
                raise ValueError(case)
        return u

    return at, ((T_STEP, 120.0) if case == "qh" else (T_STEP,))


def simulate_aug(pl, x0, u_of_t, breaks, t_end=T_END, dt_out=0.1, rtol=1e-7):
    """BDF over [0, t_end] split at the input discontinuities, with two quadrature
    states: z1' = m_su + m_sp, z2' = m_Si - m_So. The input is held per segment (its
    midpoint value): the solver evaluates the right-hand side at a segment's end, in its
    first-step probe and in its last step, and u_of_t there is the next segment's input."""

    def rhs(t, xz, u):
        e = pl.evaluate(xz[:20], u)
        return np.concatenate([e.dx, [e.m_su + u[5], e.m_Si - e.m_So]])

    atol = np.concatenate(
        [
            [1e2, 1e2, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6],
            [1e-7, 1e-7, 1.0, 1e-2],
            [1e-6] * 6,
            [1e-2, 1e-6, 1e-6],
            [1e-8, 1e-8],
        ]
    )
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
    return t, XZ[:, :20], XZ[:, 20], XZ[:, 21]


def channels(pl, t, X, u_of_t, stride=5):
    """Algebraic outputs along the (subsampled) trajectory: outputs() costs ~10 ms/call,
    so the 0.1 s state grid is thinned to 0.5 s for the algebraic channels."""
    idx = np.unique(np.r_[0 : len(t) : stride, len(t) - 1])
    out = {k: np.empty(len(idx)) for k in ("P_m", "m_su", "rho", "m_C", "m_So", "L3", "superheat")}
    for j, i in enumerate(idx):
        o = pl.outputs(X[i], u_of_t(t[i]))
        for k in out:
            out[k][j] = o[k]
    out["t"] = t[idx]
    return out


def run_case(pl, x0, u0, case, dt_out=0.1):
    beta = pl.p.core.beta
    u_of_t, breaks = make_u(u0, case, beta)
    t, X, z_su, z_inv = simulate_aug(pl, x0, u_of_t, breaks, dt_out=dt_out)
    ch = channels(pl, t, X, u_of_t)
    o0 = pl.outputs(x0, u0)
    m_pz = X[:, 18] + X[:, 19]
    inv = np.array([pl.outputs(X[i], u_of_t(t[i]))["m_S_inventory"] for i in (0, n_last(t))])
    r = {
        "t": t,
        "X": X,
        "ch": ch,
        "end": {
            "P [MW]": X[-1, 0] / 1e6,
            "T_F [C]": X[-1, 2],
            "T_C2 [C]": X[-1, 4],
            "m_C [kg/s]": ch["m_C"][-1],
            "L1 [m]": X[-1, 7],
            "L2 [m]": X[-1, 8],
            "L3 [m]": ch["L3"][-1],
            "p_S [MPa]": X[-1, 9] / 1e6,
            "T_P1 [C]": X[-1, 14],
            "p_P [MPa]": X[-1, 17] / 1e6,
        },
        "delta": {
            "P [MW]": (X[-1, 0] - x0[0]) / 1e6,
            "P_m [MW]": (ch["P_m"][-1] - o0["P_m"]) / 1e6,
            "T_F [C]": X[-1, 2] - x0[2],
            "T_C2 [C]": X[-1, 4] - x0[4],
            "T_P1 [C]": X[-1, 14] - x0[14],
            "m_C [kg/s]": ch["m_C"][-1] - o0["m_C"],
            "L1 [m]": X[-1, 7] - x0[7],
            "L2 [m]": X[-1, 8] - x0[8],
            "L3 [m]": ch["L3"][-1] - o0["L3"],
            "p_S [MPa]": (X[-1, 9] - x0[9]) / 1e6,
            "p_P [MPa]": (X[-1, 17] - x0[17]) / 1e6,
        },
        "extrema": {
            "P_max [MW]": X[:, 0].max() / 1e6,
            "P_prompt [MW]": X[(t >= T_STEP) & (t <= T_STEP + 5.0), 0].max() / 1e6,
            "rho_min": ch["rho"].min(),
            "rho_max": ch["rho"].max(),
            "rho_end": ch["rho"][-1],
            "m_su_max [kg/s]": ch["m_su"].max(),
            "m_su_min [kg/s]": ch["m_su"].min(),
        },
        "conservation": {
            "pz mass change [kg]": m_pz[-1] - m_pz[0],
            "integral m_su [kg]": z_su[-1],
            "pz residual [kg]": (m_pz[-1] - m_pz[0]) - z_su[-1],
            "SG inventory change [kg]": inv[1] - inv[0],
            "integral (m_Si - m_So) [kg]": z_inv[-1],
            "SG residual [kg]": (inv[1] - inv[0]) - z_inv[-1],
        },
    }
    return r


def n_last(t):
    return len(t) - 1


def eigen_report(pl, x0, u0):
    lam = np.linalg.eigvals(pl.jacobian(x0, u0))
    lam = lam[np.argsort(np.abs(lam))]
    re_max_rest = float(np.max(lam.real[1:]))  # excluding the smallest-|.| mode
    return {
        "n": len(lam),
        "min_abs": float(np.abs(lam[0])),
        "second_min_abs": float(np.abs(lam[1])),
        "max_re": float(np.max(lam.real)),
        "max_re_excl_smallest": re_max_rest,
        "fastest": float(np.min(lam.real)),
        "eigs_sorted_by_abs": lam,
    }


# PNE 2016 Table 5 [P], every column. "initial": the one initial column of the table (the
# Simulink-settled state, D21). "rho5c" / "tsi": the NEW-model columns (the 2016 model).
# "rho5c_old" / "tsi_old": the OLD-model columns (the 2015 model, NED 2015), added 2026-11-16 and
# read against the PDF page; the table gives the old model no initial column of its own, so
# its deviations are taken from the same one. The table bolds L1 (rho) and L3, p_S (T_Si): the
# rows where the two models move in opposite directions.
TABLE_5 = {
    "initial": {
        "P [MW]": 160.07,
        "T_F [C]": 504.1,
        "T_C2 [C]": 291.00,
        "m_C [kg/s]": 708.0,
        "L1 [m]": 2.899,
        "L2 [m]": 17.60,
        "L3 [m]": 1.749,
        "p_S [MPa]": 3.100,
        "T_P1 [C]": 249.49,
    },
    "rho5c": {
        "P [MW]": 161.42,
        "T_F [C]": 507.5,
        "T_C2 [C]": 292.53,
        "m_C [kg/s]": 708.4,
        "L1 [m]": 2.885,
        "L2 [m]": 17.35,
        "L3 [m]": 2.015,
        "p_S [MPa]": 3.148,
        "T_P1 [C]": 250.85,
    },
    "tsi": {
        "P [MW]": 158.50,
        "T_F [C]": 502.1,
        "T_C2 [C]": 291.15,
        "m_C [kg/s]": 705.4,
        "L1 [m]": 2.785,
        "L2 [m]": 17.86,
        "L3 [m]": 1.600,
        "p_S [MPa]": 3.078,
        "T_P1 [C]": 249.96,
    },
    "rho5c_old": {
        "P [MW]": 160.46,
        "T_F [C]": 506.3,
        "T_C2 [C]": 292.69,
        "m_C [kg/s]": 708.7,
        "L1 [m]": 2.923,
        "L2 [m]": 17.50,
        "L3 [m]": 1.827,
        "p_S [MPa]": 3.196,
        "T_P1 [C]": 251.07,
    },
    "tsi_old": {
        "P [MW]": 156.07,
        "T_F [C]": 499.0,
        "T_C2 [C]": 291.41,
        "m_C [kg/s]": 702.1,
        "L1 [m]": 2.823,
        "L2 [m]": 17.64,
        "L3 [m]": 1.786,
        "p_S [MPa]": 3.136,
        "T_P1 [C]": 250.63,
    },
}
# PNE 2016 figure readings [F], deviations from the initial value. "qh": Fig. 17, the
# pressurizer pressure raised by the heater pulse and held after it (D29;
# tests/test_plant_transients.py asserts it). Until 2026-11-28 paper 1 drew these reads as open
# markers; the stored runs of the 2016 study take their place in its figures
# (reference/arda2016_simulink_runs.csv), and the reads stay as a check: each is within 1.2 %
# of the stored change.
# "rho5c", "tsi", "cl5" (2026-11-28, DECISIONS of that day, later (6)): the changes at 300 s
# that Table 5 does not print, read off the same figures in the author's copy of the
# dissertation (its Figs. 4.14 to 4.26 are Figs. 7 to 18 of the paper): the pressurizer
# pressure of the reactivity and feedwater-temperature steps, and the valve step, which the
# table does not have. Deviations from the level of each figure before the step. Two
# independent reads agree within their accuracy: Code's pixel read, which returns the 27 printed
# values of Table 5 (docs/notes/arda2016_model/arda2016_figure_reads_sec442.py; these are its
# values), and the read of the Claude app (reference/handoffs/
# FIGURE_READ_2026-11-28_dissertation_sec442_app.md). The mechanical power is left out: the
# figure plots it on another basis than Eq. (53) of paper 1 (D28).
FIG = {
    "qh": {"p_P [MPa]": 0.115},
    "rho5c": {"p_P [MPa]": -0.0831},
    "tsi": {"p_P [MPa]": -0.0123},
    "cl5": {
        "P [MW]": 1.297,
        "T_F [C]": 1.618,
        "T_C1 [C]": -0.289,
        "T_C2 [C]": -0.161,
        "m_C [kg/s]": 2.237,
        "L1 [m]": -0.0755,
        "L2 [m]": -0.2454,
        "L3 [m]": 0.3213,
        "p_S [MPa]": -0.0858,
        "T_P1 [C]": -0.422,
        "p_P [MPa]": -0.0632,
    },
}


def compute(cases=("rho5c", "tsi", "qh", "cl5"), bridge=True, baseline=True, eigen=True):
    out = {}
    x0, u0, pl = Plant(PLANT_DISSERTATION).steady_state()
    out["x0"], out["u0"], out["plant"] = x0, u0, pl
    out["P_m0 [MW]"] = pl.outputs(x0, u0)["P_m"] / 1e6
    out["cases"] = {c: run_case(pl, x0, u0, c) for c in cases}
    # deviations vs PNE 2016 Table 5 (deltas, since the absolute L3 differs under the
    # enthalpy form -- D24)
    out["table5"] = {}
    for c in ("rho5c", "tsi"):
        if c in out["cases"]:
            ours = out["cases"][c]
            out["table5"][c] = {
                k: {
                    "paper delta": TABLE_5[c][k] - TABLE_5["initial"][k],
                    "port delta": ours["delta"].get(k, float("nan")),
                    "paper end": TABLE_5[c][k],
                    "port end": ours["end"][k],
                }
                for k in TABLE_5[c]
                if k in ours["delta"] or k in ours["end"]
            }
    if bridge:
        p16 = PLANT_MATLAB_2016.with_(
            steam_sink="valve_law", feedwater="follow", turbine="isentropic_live"
        )
        pb = Plant(p16)
        xb, ub, _ = pb.steady_state()  # literal 2016 initial state (x0_override)
        out["bridge"] = {c: run_case(pb, xb, ub, c) for c in cases}
    if baseline:
        # Sec. 4.5.1 read as steam FLOW held at +5 %: steam_sink="fixed" fixes
        # m_So = C_L p_S0, so the cl5 factor becomes a flow step; feedwater follows.
        x5, u5, p5 = Plant(PLANT_DISSERTATION.with_(steam_sink="fixed")).steady_state()
        out["baseline_451"] = run_case(p5, x5, u5, "cl5")
        out["baseline_451"]["note"] = (
            "m_So +5 % held (uncontrolled): dissertation Sec. 4.5.1 reports ~166 MW, "
            "P_m +1.7 MW, p_P falling; the cl5 valve case reaches only ~161.4 MW"
        )
    if eigen:
        out["eigen"] = {"dissertation (feedwater follow)": eigen_report(pl, x0, u0)}
        # follow -> the SG inventory mode survives coupling (zero eigenvalue);
        # feedwater="input" with matched m_Si0 removes it
        p_in = PLANT_DISSERTATION.with_(
            feedwater="input", m_Si0=PLANT_DISSERTATION.C_L0 * PLANT_DISSERTATION.p_S0
        )
        xi, ui, pi = Plant(p_in).steady_state()
        out["eigen"]["dissertation (feedwater input)"] = eigen_report(pi, xi, ui)
        pm = Plant(PLANT_MATLAB_2016)
        xm, um, _ = pm.steady_state()
        out["eigen"]["matlab_2016 (at the 2016 state)"] = eigen_report(pm, xm, um)
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = compute()
    print(f"P_m nominal = {res['P_m0 [MW]']:.2f} MW (deviation basis, D28)\n")
    for c, r in res["cases"].items():
        print(f"case {c}:")
        print("  end:   " + "  ".join(f"{k} {v:.4g}" for k, v in r["end"].items()))
        print("  delta: " + "  ".join(f"{k} {v:+.4g}" for k, v in r["delta"].items()))
        print("  extrema: " + "  ".join(f"{k} {v:.4g}" for k, v in r["extrema"].items()))
        cons = r["conservation"]
        print(
            f"  conservation: pz residual {cons['pz residual [kg]']:.2e} kg, "
            f"SG residual {cons['SG residual [kg]']:.2e} kg"
        )
    print("\nvs PNE 2016 Table 5 (deltas; absolute L3 differs under the enthalpy form, D24):")
    for c, tab in res["table5"].items():
        print(f"  {c}:")
        for k, v in tab.items():
            print(
                f"    {k:12s} paper {v['paper delta']:+8.3f}  port {v['port delta']:+8.3f}"
                f"   (end: paper {v['paper end']:8.3f}  port {v['port end']:8.3f})"
            )
    if "bridge" in res:
        print("\n2016 bridge (valve law + follow; frozen inv(D) SG, reported only):")
        for c, r in res["bridge"].items():
            print(f"  {c}: " + "  ".join(f"{k} {v:+.4g}" for k, v in r["delta"].items()))
    if "baseline_451" in res:
        r = res["baseline_451"]
        print(f"\nSec. 4.5.1 baseline -- {r['note']}")
        print("  end:   " + "  ".join(f"{k} {v:.4g}" for k, v in r["end"].items()))
        print("  delta: " + "  ".join(f"{k} {v:+.4g}" for k, v in r["delta"].items()))
    if "eigen" in res:
        print("\neigenvalues at 100 %:")
        for name, e in res["eigen"].items():
            print(
                f"  {name}: min|l| {e['min_abs']:.2e}, 2nd {e['second_min_abs']:.2e}, "
                f"max Re (excl. smallest) {e['max_re_excl_smallest']:.2e}, "
                f"fastest {e['fastest']:.1f} 1/s"
            )

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    keys = [
        ("P", None, "P [MW]", 1e-6),
        ("p_S", 9, "p_S [MPa]", 1e-6),
        ("p_P", 17, "p_P [MPa]", 1e-6),
        ("P_m", None, "P_m [MW]", 1e-6),
        ("L3", None, "L3 [m]", 1.0),
        ("m_su", None, "m_su [kg/s]", 1.0),
    ]
    for ax, (name, idx, label, scale) in zip(axes.flat, keys):
        for c, r in res["cases"].items():
            if idx is not None:
                ax.plot(r["t"], r["X"][:, idx] * scale, label=c)
            elif name == "P":
                ax.plot(r["t"], r["X"][:, 0] * scale, label=c)
            else:
                ax.plot(r["ch"]["t"], r["ch"][name] * scale, label=c)
        ax.set_xlabel("t [s]")
        ax.set_ylabel(label)
        ax.grid(True)
    axes.flat[0].legend()
    fig.suptitle("PLANT_DISSERTATION, Sec. 4.4.2 cases (step at t = 20 s)")
    fig.tight_layout()
    png = os.path.join(os.path.dirname(__file__), "validate_plant_full.png")
    fig.savefig(png, dpi=120)
    print("\nplot:", png)


if __name__ == "__main__":
    main()
