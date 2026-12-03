"""Validate smrsim.core against Reactor_Core_code_3.m (isolated core, 1-cent rod step at t=10 s).

Three runs:
  A. verbatim Python transcription of the MATLAB Euler loop (US units)  -> reference
  B. smrsim ReactorCore, CORE_MATLAB_2016 preset, forward Euler dt=0.005 -> should match A to
     rounding of unit conversions
  C. smrsim ReactorCore, same preset, scipy BDF                          -> shows Euler error

`compute()` returns the deviations and trajectories (used by tests/test_regression_matlab.py);
`main()` prints the report and writes validate_core.png.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from smrsim import CORE_MATLAB_2016, ReactorCore
from smrsim import units as U

T_END, DT, T_STEP, RHO_STEP_CENTS = 130.0, 0.005, 10.0, 1.0


def matlab_reference():
    """Reactor_Core_code_3.m Euler loop, transcribed verbatim (US customary units)."""
    beta, lam, clam = 0.007, 0.1, 20e-6
    alphac, alphaf, f = -1e-4, -1.2e-5, 0.975
    mf, Ufc, Afc, mc = 22677.0, 199.7632, 6275.7, 3231.6
    thex, acc, H, alpha = 1.0326e-3, 32.174, 25.9547, 1.412e-3
    power, Pre, Tf, T1, Oin, T2 = 160.0, 560000.0, 939.575, 514.993, 474.0, 555.9861
    cf, cc, q = 0.1115, 1.1844, 48.711
    Rext = 0.0
    rows = []
    t = 0.0
    while t <= T_END + 1e-9:
        if 9.999 < t < 10.001:
            Rext += 0.01 * RHO_STEP_CENTS
        wc = np.sqrt(2 * q * thex * acc * H * (T1 - Oin) / alpha)
        Ro = (
            Rext * beta
            + (alphac / 2) * (T1 - 514.993)
            + (alphac / 2) * (T2 - 555.9861)
            + alphaf * (Tf - 939.575)
        )
        dpower = Ro * (power / clam) - beta * power / clam + Pre * lam
        dPre = (beta / clam) * power - lam * Pre
        dTf = (f / (mf * cf)) * (3412000 / 3600) * power - ((Ufc * Afc) / (mf * cf)) * (
            1 / 3600
        ) * (Tf - T1)
        dT1 = (
            ((1 - f) / (2 * mc * cc)) * (3412000 / 3600) * power
            + ((Ufc * Afc) / (2 * mc * cc)) * (1 / 3600) * (Tf - T1)
            - (wc / mc) * (T1 - Oin)
        )
        dT2 = (
            ((1 - f) / (2 * mc * cc)) * (3412000 / 3600) * power
            + ((Ufc * Afc) / (2 * mc * cc)) * (1 / 3600) * (Tf - T1)
            - (wc / mc) * (T2 - T1)
        )
        power += dpower * DT
        Pre += dPre * DT
        Tf += dTf * DT
        T1 += dT1 * DT
        T2 += dT2 * DT
        rows.append((t, power, Tf, T1, T2, wc, Ro))
        t += DT
    return np.array(rows)


def _rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))


def compute(with_bdf=True):
    """Run A (MATLAB ref), B (SI Euler) and optionally C (SI BDF); return a results dict.

    Keys: rel (dict name -> max rel deviation B vs A), final_ref / final_B (dict), and the raw
    trajectories needed for plotting. Temperatures in the rel/final dicts are in degF, flow in
    lb/s, to compare like with like against the MATLAB loop.
    """
    ref = matlab_reference()
    core = ReactorCore(CORE_MATLAB_2016)
    p = core.p
    x0 = np.array(
        [
            160e6,
            0.007 / (20e-6 * 0.1) * 160e6,
            U.F_to_C(939.575),
            U.F_to_C(514.993),
            U.F_to_C(555.9861),
        ]
    )
    T_Ci = U.F_to_C(474.0)

    def u(t):  # same step logic as MATLAB: applied from the step that lands in (9.999, 10.001)
        rho = 0.01 * RHO_STEP_CENTS * p.beta if t > 9.999 else 0.0
        return (rho, T_Ci, p.p_P0)

    tB, XB = core.simulate_euler(x0, u, T_END, dt=DT)
    tC, XC = core.simulate(x0, u, T_END, dt_out=DT) if with_bdf else (None, None)

    # MATLAB stores post-update state at time t; our Euler stores pre-update -> shift by one
    n = min(len(ref), len(XB) - 1)
    P_ref, Tf_ref, T1_ref, T2_ref, wc_ref = (
        ref[:n, 1],
        ref[:n, 2],
        ref[:n, 3],
        ref[:n, 4],
        ref[:n, 5],
    )
    P_B = XB[1 : n + 1, 0] / 1e6
    Tf_B, T1_B, T2_B = (U.C_to_F(XB[1 : n + 1, k]) for k in (2, 3, 4))
    wc_B = np.array([core.flow(XB[i, 3], XB[i, 4], T_Ci) for i in range(n)]) / U.LB_TO_KG

    pairs = {
        "P": (P_B, P_ref),
        "T_F [F]": (Tf_B, Tf_ref),
        "T_C1 [F]": (T1_B, T1_ref),
        "T_C2 [F]": (T2_B, T2_ref),
        "m_C [lb/s]": (wc_B, wc_ref),
    }
    out = {
        "rel": {k: _rel(a, b) for k, (a, b) in pairs.items()},
        "final_ref": {k: float(b[-1]) for k, (a, b) in pairs.items()},
        "final_B": {k: float(a[-1]) for k, (a, b) in pairs.items()},
        "n": n,
        "ref": ref,
        "T_Ci": T_Ci,
        "tB": tB,
        "XB": XB,
        "tC": tC,
        "XC": XC,
        "wc_B": wc_B,
    }
    if with_bdf:
        out["euler_vs_bdf_MW"] = float(np.max(np.abs(XB[:, 0] - XC[:, 0])) / 1e6)
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = compute()
    print("B (SI Euler) vs A (MATLAB Euler) max relative deviation:")
    for name, v in r["rel"].items():
        print(f"  {name:11s} {v:.2e}")
    fr, fb = r["final_ref"], r["final_B"]
    print("\nFinal values (t=130 s), MATLAB reference vs SI port:")
    print(f"  P    {fr['P']:.4f} MW   | {fb['P']:.4f} MW")
    print(
        f"  T_F  {fr['T_F [F]']:.3f} F  | {fb['T_F [F]']:.3f} F  ({U.F_to_C(fb['T_F [F]']):.2f} C)"
    )
    print(f"  T_C1 {fr['T_C1 [F]']:.3f} F  | {fb['T_C1 [F]']:.3f} F")
    print(f"  T_C2 {fr['T_C2 [F]']:.3f} F  | {fb['T_C2 [F]']:.3f} F")
    print(
        f"  m_C  {fr['m_C [lb/s]']:.2f} lb/s | {fb['m_C [lb/s]']:.2f} lb/s "
        f"({fb['m_C [lb/s]'] * U.LB_TO_KG:.1f} kg/s)"
    )
    print(f"\nEuler(dt=5 ms) vs BDF max |dP| = {r['euler_vs_bdf_MW']:.4f} MW")

    ref, n, tB, XB, tC, XC, wc_B = (r[k] for k in ("ref", "n", "tB", "XB", "tC", "XC", "wc_B"))
    tr = ref[:n, 0]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    ax[0, 0].plot(tr, ref[:n, 1], "k", lw=3, label="MATLAB Euler (ref)")
    ax[0, 0].plot(tB[1:], XB[1:, 0] / 1e6, "r--", lw=1.5, label="smrsim Euler")
    ax[0, 0].plot(tC, XC[:, 0] / 1e6, "b:", lw=1.5, label="smrsim BDF")
    ax[0, 0].set_ylabel("Power [MW]")
    ax[0, 0].legend()
    ax[0, 1].plot(tr, U.F_to_C(ref[:n, 2]), "k", lw=3)
    ax[0, 1].plot(tC, XC[:, 2], "b:", lw=1.5)
    ax[0, 1].set_ylabel("T_F [°C]")
    ax[1, 0].plot(tr, U.F_to_C(ref[:n, 3]), "k", lw=3, label="T_C1")
    ax[1, 0].plot(tC, XC[:, 3], "b:", lw=1.5)
    ax[1, 0].plot(tr, U.F_to_C(ref[:n, 4]), "k", lw=3, label="T_C2")
    ax[1, 0].plot(tC, XC[:, 4], "b:", lw=1.5)
    ax[1, 0].set_ylabel("Coolant [°C]")
    ax[1, 0].legend()
    ax[1, 1].plot(tr, ref[:n, 5] * U.LB_TO_KG, "k", lw=3)
    ax[1, 1].plot(tr, wc_B * U.LB_TO_KG, "r--", lw=1.5)
    ax[1, 1].set_ylabel("m_C [kg/s]")
    for a in ax.flat:
        a.grid(True)
        a.set_xlabel("time [s]")
    fig.suptitle("Isolated core, +1 cent rod step at t=10 s: MATLAB reference vs Python port")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_core.png")
    fig.savefig(out, dpi=120)
    print("plot:", out)


if __name__ == "__main__":
    main()
