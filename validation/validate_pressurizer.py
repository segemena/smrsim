"""Validate smrsim.pressurizer against pressurizer2.m / Complete_Model_Code_3.m (approach 2).

Scenarios = dissertation Section 4.3 / Figure 4.12 (isolated pressurizer, no control):
  heater    +100 kW electric heater,  t = 20..120 s
  insurge   +2 kg/s surge flow,       t = 20..120 s
  outsurge  -2 kg/s surge flow,       t = 20..120 s
  spray     +2 kg/s spray flow,       t = 20..120 s

Three runs per scenario:
  A. verbatim Python transcription of the pressurizer2.m Euler loop (US units, XSteamUS
     replaced by pyXSteam in its FLS unit system -- the Python port of the same XSteam
     library, independent of the `iapws` package the model uses; review 2026-08-25, R7d.
     The two IF97 implementations agree to ~1e-8 at 1700-1900 psia)        -> reference
  B. smrsim Pressurizer, PRESSURIZER_MATLAB_2016 preset, forward Euler dt=5 ms -> must match A
  C. same preset, scipy BDF                                                  -> Euler error
  D. PRESSURIZER_DISSERTATION_C1 (full model: masses integrated, live properties), BDF
     -> shows what the 2016 simplifications change

Note on the heater step: the MATLAB code converts kW -> Btu/s with 0.948 (exact 0.94782).
The reference loop keeps 0.948; the SI runs are given the identical heat 94.8 Btu/s
(= 100.019 kW) so the comparison tests the equations, not that rounding.

`compute()` returns the per-scenario deviations (used by tests/test_regression_matlab.py);
`main()` prints the report and writes validate_pressurizer.png.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pyXSteam.XSteam import XSteam

from smrsim import PRESSURIZER_DISSERTATION_C1, PRESSURIZER_MATLAB_2016, Pressurizer
from smrsim import units as U

T_END, DT, T_ON, T_OFF = 200.0, 0.005, 20.0, 120.0
KG_S_TO_LB_S = 1.0 / U.LB_TO_KG
SCENARIOS = {  # (Q [kW], m_su [kg/s], m_sp [kg/s])
    "heater": (100.0, 0.0, 0.0),
    "insurge": (0.0, 2.0, 0.0),
    "outsurge": (0.0, -2.0, 0.0),
    "spray": (0.0, 0.0, 2.0),
}


# ---- XSteamUS stand-in: pyXSteam, FLS unit system (psi, F, Btu/lb, ft^3/lb) --------------
_XS = XSteam(XSteam.UNIT_SYSTEM_FLS)


def Tsat_p(P):  # F
    return _XS.tsat_p(P)


def vL_p(P):  # ft^3/lb
    return _XS.vL_p(P)


def vV_p(P):
    return _XS.vV_p(P)


def hL_p(P):  # Btu/lb
    return _XS.hL_p(P)


def hV_p(P):
    return _XS.hV_p(P)


def h_pT(P, T):  # Btu/lb, T in F
    return _XS.h_pt(P, T)


def matlab_reference(Q_kw, Ws_lb, Wsp_lb):
    """pressurizer2.m loop, verbatim, with the step applied at T_ON and removed at T_OFF."""
    delt = DT
    P = 1800.0
    Q = 0.0
    Wsp = 0.0
    Ws = 0.0
    Tsat = Tsat_p(P)
    vf = vL_p(P)
    hf = hL_p(P)
    hg = hV_p(P)  # (.m also evaluates vV_p; unused)
    mw = 4129.55
    ms = 458.57
    Vs = 102.0
    R = 53.35
    hfP = 0.119
    vfP = 4e-6
    TsatP = 0.0771  # (.m also defines vgP = -0.0002, unused)
    hhl = h_pT(1800, 555.1)
    hcl = h_pT(1800, 474)
    A = (R * (Tsat + 460.67) / (Vs - R * ms * TsatP / 144 - P * mw * vfP)) / 144
    B = P * vf / (Vs - R * ms * TsatP / 144 - P * mw * vfP)
    rows = []
    t = 0.0
    while t <= T_END + 1e-9:
        if T_ON - 0.001 < t < T_ON + 0.001:
            Q += Q_kw
            Ws += Ws_lb
            Wsp += Wsp_lb
        if T_OFF - 0.001 < t < T_OFF + 0.001:
            Q -= Q_kw
            Ws -= Ws_lb
            Wsp -= Wsp_lb
        h = hhl if Ws >= 0 else hf
        RHS = mw * (hfP - vf * 144 / 778.17) + (hg - hf) / A + B * (hg - hf) / (A * (A - B))
        dP = (
            Q * 0.948
            + (h - hf + B * (hg - hf) / (A - B)) * Ws
            + (hcl - hf + B * (hg - hf) / (A - B)) * Wsp
        ) / RHS
        P = P + delt * dP
        vf = vL_p(P)
        hf = hL_p(P)
        hg = hV_p(P)
        A = (R * (Tsat + 460.67) / (Vs - R * ms * TsatP / 144 - P * mw * vfP)) / 144
        B = P * vf / (Vs - R * ms * TsatP / 144 - P * mw * vfP)
        rows.append((t, P))
        t += delt
    return np.array(rows)


def run_si(model, x0, u0, Q_W, m_su, m_sp, euler, dt_out=DT):
    def u(t):
        on = T_ON - 0.001 < t and not (T_OFF - 0.001 < t)
        return (Q_W * on, m_su * on, m_sp * on, u0[3], u0[4])

    if euler:
        return model.simulate_euler(x0, u, T_END, dt=DT)
    return model.simulate(x0, u, T_END, dt_out=dt_out)


def compute(scenarios=None, with_bdf=True, with_full=None):
    """Run A and B for each scenario (plus C when with_bdf, D when with_full; with_full
    defaults to with_bdf); return a results dict.

    results["scenarios"][name] has: rel_abs (max |p_B - p_ref| / |p_ref|), rel_resp
    (max |dp_B - dp_ref| / max |dp_ref|, i.e. relative to the response amplitude),
    dp_end_ref_MPa; with_bdf adds euler_vs_bdf_Pa; with_full adds dp_end_full_MPa,
    dm_l_full_kg, dm_v_full_kg (full model D, BDF, 0.1 s output). Raw trajectories are kept
    under "traj" for plotting. Top-level keys "x0m", "x0f", "pz_m", "pz_f" give the initial
    states and models.
    """
    with_full = with_bdf if with_full is None else with_full
    scenarios = SCENARIOS if scenarios is None else scenarios
    pz_m = Pressurizer(PRESSURIZER_MATLAB_2016)
    pz_f = Pressurizer(PRESSURIZER_DISSERTATION_C1)
    x0m, u0m = pz_m.steady_state()
    x0f, u0f = pz_f.steady_state()
    results = {"x0m": x0m, "x0f": x0f, "pz_m": pz_m, "pz_f": pz_f, "scenarios": {}}
    for name, (Q_kw, m_su, m_sp) in scenarios.items():
        ref = matlab_reference(Q_kw, m_su * KG_S_TO_LB_S, m_sp * KG_S_TO_LB_S)
        Q_W = Q_kw * 0.948 * U.BTU_TO_J  # same heat as the MATLAB loop (see docstring)
        tB, XB = run_si(pz_m, x0m, u0m, Q_W, m_su, m_sp, euler=True)

        # MATLAB stores post-update state at time t; ours stores pre-update -> shift by one
        n = min(len(ref), len(XB) - 1)
        p_ref = ref[:n, 1]
        p_B = XB[1 : n + 1, 0] / U.PSI_TO_PA
        dp_ref, dp_B = p_ref - 1800.0, p_B - 1800.0
        r = {
            "rel_abs": float(np.max(np.abs(p_B - p_ref) / np.abs(p_ref))),
            "rel_resp": float(np.max(np.abs(dp_B - dp_ref)) / np.max(np.abs(dp_ref))),
            "dp_end_ref_MPa": float((p_ref[-1] - 1800.0) * U.PSI_TO_PA / 1e6),
            "traj": {"n": n, "ref": ref, "tB": tB, "XB": XB, "dp_ref": dp_ref, "dp_B": dp_B},
        }
        if with_bdf:
            tC, XC = run_si(pz_m, x0m, u0m, Q_W, m_su, m_sp, euler=False)
            r["euler_vs_bdf_Pa"] = float(np.max(np.abs(XB[:, 0] - XC[:, 0])))
            r["traj"].update({"tC": tC, "XC": XC})
        if with_full:
            tD, XD = run_si(pz_f, x0f, u0f, Q_kw * 1e3, m_su, m_sp, euler=False, dt_out=0.1)
            r.update(
                {
                    "dp_end_full_MPa": float((XD[-1, 0] - x0f[0]) / 1e6),
                    "dm_l_full_kg": float(XD[-1, 1] - x0f[1]),
                    "dm_v_full_kg": float(XD[-1, 2] - x0f[2]),
                }
            )
            r["traj"].update({"tD": tD, "XD": XD})
        results["scenarios"][name] = r
    return results


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = compute()
    x0m, x0f, pz_m, pz_f = (res[k] for k in ("x0m", "x0f", "pz_m", "pz_f"))
    print(
        f"MATLAB preset: p0={x0m[0] / 1e6:.4f} MPa  m_l0={x0m[1]:.1f} kg  m_v0={x0m[2]:.2f} kg  "
        f"V_T={pz_m.p.V_T:.3f} m3  R_eff={pz_m.R:.2f} J/kg/K"
    )
    print(
        f"Table C.1 preset: p0={x0f[0] / 1e6:.4f} MPa  m_l0={x0f[1]:.1f} kg  m_v0={x0f[2]:.2f} kg  "
        f"V_T={pz_f.p.V_T:.3f} m3  R_eff={pz_f.R:.2f} J/kg/K  (Z*R_steam)"
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (name, r) in zip(axes.flat, res["scenarios"].items()):
        tj = r["traj"]
        n, ref, tB, dp_ref, dp_B = tj["n"], tj["ref"], tj["tB"], tj["dp_ref"], tj["dp_B"]
        tr = ref[:n, 0]
        ax.plot(tr, dp_ref * U.PSI_TO_PA / 1e6, "k", lw=3, label="MATLAB Euler (ref)")
        ax.plot(
            tB[1 : n + 1],
            dp_B * U.PSI_TO_PA / 1e6,
            "r--",
            lw=1.5,
            label="smrsim Euler, 2016 preset",
        )
        ax.plot(
            tj["tC"], (tj["XC"][:, 0] - x0m[0]) / 1e6, "b:", lw=1.5, label="smrsim BDF, 2016 preset"
        )
        ax.plot(
            tj["tD"],
            (tj["XD"][:, 0] - x0f[0]) / 1e6,
            "g-",
            lw=1.2,
            label="smrsim BDF, full model (C.1)",
        )
        ax.set_title(name)
        ax.set_ylabel("p_P - p_P0 [MPa]")
        ax.set_xlabel("time [s]")
        ax.grid(True)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Isolated pressurizer, dissertation Fig. 4.12 scenarios (step on 20 s, off 120 s)")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_pressurizer.png")
    fig.savefig(out, dpi=120)

    print("\nB (SI Euler, 2016 preset) vs A (MATLAB Euler):")
    print(
        f"  {'scenario':10s} {'rel|p|':>9s} {'rel(dp)':>9s} {'Euler-BDF[Pa]':>14s} "
        f"{'dp_end ref[MPa]':>16s} {'dp_end full[MPa]':>17s} {'dm_l full[kg]':>14s} "
        f"{'dm_v full[kg]':>14s}"
    )
    for name, r in res["scenarios"].items():
        print(
            f"  {name:10s} {r['rel_abs']:9.2e} {r['rel_resp']:9.2e} {r['euler_vs_bdf_Pa']:14.3f} "
            f"{r['dp_end_ref_MPa']:16.4f} {r['dp_end_full_MPa']:17.4f} "
            f"{r['dm_l_full_kg']:14.2f} {r['dm_v_full_kg']:14.3f}"
        )
    print("\nDissertation Sec. 4.3.1: heater step leaves pressure ~0.12 MPa above initial.")
    print("plot:", out)


if __name__ == "__main__":
    main()
