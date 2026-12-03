"""Validate smrsim.steam_generator (2016 code path) against Steam_Generator_4.m.

Isolated SG, dissertation Sec. 4.2: four independent 1 % step disturbances at t = 20 s
  case 1  primary inlet temperature  T_Pi + 2.9 degC  (+5.22 F)
  case 2  primary flow               m_P  + 7 kg/s    (+15.43 lb/s)
  case 3  feedwater temperature      T_Si + 1.5 degC  (h_i recomputed)
  case 4  steam valve opening        m_So and m_Si + 1 % (perfect feedwater control)

Runs per case:
  A. verbatim Python transcription of Steam_Generator_4.m (US units, literal `ind`, linear
     property fits), forward Euler dt = 5 ms as in Complete_Model_Code_3.m      -> reference
  B. smrsim SteamGenerator, SG_MATLAB_2016 preset (D_mode="matlab_ind"), Euler 5 ms -> must
     match A to rounding of the unit conversions
  C. same preset, scipy BDF                                                -> Euler error

The initial state is the one of Complete_Model_Code_3.m (L1 9.4989 ft, L2 58.0033 ft,
pS 450.1275 psia, ho 1243.8 Btu/lb, ...), which is NOT exactly Table 4.3 (2.90/17.60/1.75 m,
3.1 MPa) -- the Simulink plots of the dissertation were shifted by constant offsets
(Simulink_iso_sg.m). Nothing is shifted here. The feedwater enthalpy hi = 270.4635 Btu/lb of
the code is h(450.1275 psia, 300 F); both A and B evaluate it with iapws from T_Si, so the
case-3 step is applied identically. `compute()` is used by tests/test_regression_matlab.py.

The reference constants below (`IND_2016`, `X0_2016_US`, `U0_US`, `L_FT`) are transcribed
here, independently of smrsim.steam_generator, from Steam_Generator_4.m lines 24-34 and
Complete_Model_Code_3.m lines 39-53. They must NOT be imported from the package: the
comparison is only a check if the two transcriptions are separate (review 2026-08-25, R5).
tests/test_regression_matlab.py asserts that the two copies agree entry by entry.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from smrsim import SG_MATLAB_2016, SteamGenerator, props
from smrsim import units as U

T_END, DT, T_STEP = 200.0, 0.005, 20.0
L_FT = 73.0  # Complete_Model_Code_3.m:39  L = 73;
U0_US = dict(Tpi=555.1706, mpi=1561.5, msi=157.143, mso=157.143, TSi_F=300.0)

# Steam_Generator_4.m lines 24-34 / Complete_Model_Code_3.m lines 99-109, verbatim (US units)
IND_2016 = np.zeros((10, 10))
IND_2016[0, 0:4] = [-1.2872e-04, 4.6421e-05, 9.5168e-05, -0.0196]  # ind(1,1..4)
IND_2016[1, 0:4] = [9.7191e-04, -3.463e-04, -4.9283e-04, 0.2292]  # ind(2,1..4)
IND_2016[2, 0:4] = [3.6864e-05, 0.0031, 0.0064, -1.3255]  # ind(3,1..4)
IND_2016[3, 0:4] = [0.0062, -0.0012, 0.2428, 1.1051]  # ind(4,1..4)
IND_2016[4, 0:4] = [-7.7799e-04, 2.8058e-4, 5.7521e-04, -0.1185]  # ind(5,1..4); ind(5,5) = 1
IND_2016[6, 0:4] = [0.004, -0.0014, -0.0019, 0.9892]  # ind(7,1..4); ind(7,7) = 1
IND_2016[7, 0:4] = [-7.1245e-04, 2.5694e-04, 5.2676e-04, -0.1085]  # ind(8,1..4); ind(8,8) = 1
IND_2016[9, 0:4] = [0.003, -0.0011, -0.0014, 0.7564]  # ind(10,1..4); ind(10,10) = 1
for _k in range(4, 10):
    IND_2016[_k, _k] = 1.0  # ind(5,5), ind(6,6), ..., ind(10,10) = 1

# Complete_Model_Code_3.m lines 44-53: L1, L2 [ft], pS [psia], ho [Btu/lb], Tm1..3, Tp1..3 [F]
X0_2016_US = (
    9.4989,  # L1 = 9.4989;
    58.0033,  # L2 = 58.0033;
    450.1275,  # pS = 450.1275;
    1243.8,  # ho = 1243.8;
    463.9013,  # Tm1 = 463.9013;
    521.3345,  # Tm2 = 521.3345;
    547.2716,  # Tm3 = 547.2716;
    481.4203,  # Tp1 = 481.4203;
    534.0132,  # Tp2 = 534.0132;
    553.8418,  # Tp3 = 553.8418;
)
CASES = {  # name: (dTpi [F], dmpi [lb/s], dTSi [F], valve factor)
    "T_Pi +2.9C": (2.9 * 1.8, 0.0, 0.0, 1.0),
    "m_P +7 kg/s": (0.0, 7.0 / U.LB_TO_KG, 0.0, 1.0),
    "T_Si +1.5C": (0.0, 0.0, 1.5 * 1.8, 1.0),
    "valve +1%": (0.0, 0.0, 0.0, 1.01),
}


def h_pT_US(P_psia, T_F):  # XSteamUS('h_pT') stand-in, Btu/lb
    return props.h_pT(P_psia * U.PSI_TO_PA, U.F_to_C(T_F)) / U.BTU_LB_TO_J_KG


def matlab_rhs(s, Tpi, mpi, msi, mso, hi):
    """Steam_Generator_4.m, verbatim (dsdt4 = 0 as in the code)."""
    s1, s2, s3, s4, s5, s6, s7, s8, s9, s10 = s
    L = L_FT
    ind = IND_2016
    RHS1 = msi * (hi - 0.2535 * s3 - 323.23) + 32.1951 * s1 * (
        s5 - (195.7 + 0.117887 * s3 + 0.4784 * hi)
    )
    RHS2 = (
        msi * (0.2535 * s3 + 323.23)
        - mso * (-0.004 * s3 + 1207)
        + 32.014 * s2 * (s6 - (0.2241 * s3 + 355.48))
    )
    RHS3 = mso * (-0.004 * s3 + 1207 - s4) + 16.784 * (L - s1 - s2) * (
        s7 - (-542.9 + 0.21452 * s3 + 0.746 * s4)
    )
    RHS4 = msi - mso
    RHS5 = 5.57978 * (s8 - s5) - 1.14 * (s5 - (195.7 + 0.117887 * s3 + 0.4784 * hi))
    RHS6 = 5.711 * (s9 - s6) - 1.1143 * (s6 - (0.2241 * s3 + 355.48))
    RHS7 = 5.796 * (s10 - s7) - 0.5793 * (s7 - (-542.9 + 0.21452 * s3 + 0.746 * s4))
    RHS8 = (3.96e-4) * mpi * ((2 * (s8 * s2 + s9 * s1) / (s1 + s2)) - 2 * s8) - 0.055 * s1 * (
        s8 - s5
    )
    RHS9 = (6.89e-5) * mpi * (
        -s8 * s2 / (s1 + s2)
        + s9 * ((L - s1 - s2) / (L - s1) - s1 / (s1 + s2))
        + s10 * s2 / (L - s1)
    ) - (9.261e-3) * s2 * (s9 - s6)
    RHS10 = (7.49e-4) * mpi * (Tpi - (s9 * (L - s1 - s2) + s10 * s2) / (L - s1)) - 0.09861 * (
        L - s1 - s2
    ) * (s10 - s7)
    R = [RHS1, RHS2, RHS3, RHS4, RHS5, RHS6, RHS7, RHS8, RHS9, RHS10]
    ds = [sum(ind[i, j] * R[j] for j in range(10)) for i in range(10)]
    ds[3] = 0.0
    return np.array(ds)


def matlab_reference(dTpi, dmpi, dTSi, kv):
    """Euler loop as in Complete_Model_Code_3.m (state stored after the update)."""
    s = np.array(X0_2016_US, float)
    rows = []
    t = 0.0
    while t <= T_END + 1e-9:
        on = t > T_STEP - 0.001
        Tpi = U0_US["Tpi"] + dTpi * on
        mpi = U0_US["mpi"] + dmpi * on
        hi = h_pT_US(X0_2016_US[2], U0_US["TSi_F"] + dTSi * on)
        f = kv if on else 1.0
        s = s + DT * matlab_rhs(s, Tpi, mpi, U0_US["msi"] * f, U0_US["mso"] * f, hi)
        rows.append((t, *s))
        t += DT
    return np.array(rows)


def port_inputs(dTpi, dmpi, dTSi, kv):
    T_Pi0, m_P0 = U.F_to_C(U0_US["Tpi"]), U0_US["mpi"] * U.LB_TO_KG
    T_Si0, m_S0 = U.F_to_C(U0_US["TSi_F"]), U0_US["msi"] * U.LB_TO_KG

    def u(t):
        on = t > T_STEP - 0.001
        f = kv if on else 1.0
        return (
            m_S0 * f,
            m_S0 * f,
            T_Si0 + dTSi / 1.8 * on,
            T_Pi0 + dTpi / 1.8 * on,
            m_P0 + dmpi * U.LB_TO_KG * on,
        )

    return u


def to_us(X):
    """SI state trajectory -> US units of the MATLAB code."""
    Y = X.copy()
    Y[:, 0:2] /= U.FT_TO_M
    Y[:, 2] /= U.PSI_TO_PA
    Y[:, 3] /= U.BTU_LB_TO_J_KG
    Y[:, 4:] = U.C_to_F(X[:, 4:])
    return Y


def compute(cases=None, with_bdf=True):
    cases = CASES if cases is None else cases
    sg = SteamGenerator(SG_MATLAB_2016)
    x0, _ = sg.steady_state()
    out = {"cases": {}, "x0": x0, "sg": sg}
    for name, (dTpi, dmpi, dTSi, kv) in cases.items():
        ref = matlab_reference(dTpi, dmpi, dTSi, kv)
        u = port_inputs(dTpi, dmpi, dTSi, kv)
        tB, XB = sg.simulate_euler(x0, u, T_END, dt=DT)
        YB = to_us(XB)
        n = min(len(ref), len(YB) - 1)
        S_ref, S_B = ref[:n, 1:], YB[1 : n + 1]  # MATLAB stores post-update state at t
        S0 = np.array(X0_2016_US)
        rel_abs = np.max(np.abs(S_B - S_ref) / np.abs(S_ref), axis=0)
        resp = np.max(np.abs(S_ref - S0), axis=0)
        rel_resp = np.max(np.abs(S_B - S_ref), axis=0) / np.where(resp > 0, resp, np.inf)
        r = {
            "rel_abs": rel_abs,
            "rel_resp": rel_resp,
            "ref_end": S_ref[-1],
            "B_end": S_B[-1],
            "resp_amplitude": resp,
            "traj": {"t": ref[:n, 0], "ref": S_ref, "tB": tB, "XB": XB},
        }
        if with_bdf:
            tC, XC = sg.simulate(x0, u, T_END, dt_out=0.05)
            YC = to_us(XC)
            iB = np.searchsorted(tB, tC)
            r["euler_vs_bdf"] = np.max(np.abs(YB[iB] - YC), axis=0)
            r["traj"].update({"tC": tC, "XC": XC})
        out["cases"][name] = r
    return out


NAMES = (
    "L1 [ft]",
    "L2 [ft]",
    "pS [psia]",
    "ho [Btu/lb]",
    "Tm1 [F]",
    "Tm2 [F]",
    "Tm3 [F]",
    "Tp1 [F]",
    "Tp2 [F]",
    "Tp3 [F]",
)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = compute()
    x0 = res["x0"]
    print(
        f"2016 initial state (SI): L1 {x0[0]:.4f} m  L2 {x0[1]:.4f} m  "
        f"L3 {22.25 - x0[0] - x0[1]:.4f} m  pS {x0[2] / 1e6:.4f} MPa  ho {x0[3] / 1e3:.1f} kJ/kg"
    )
    d0 = res["sg"].rhs(0.0, x0, port_inputs(0, 0, 0, 1.0)(0.0))
    print(f"initial drift |dx/dt|: L1 {d0[0]:.2e} m/s, pS {d0[2]:.2e} Pa/s, T_M1 {d0[4]:.2e} K/s")
    for name, r in res["cases"].items():
        print(f"\n{name}: B (SI, matlab_ind, Euler) vs A (MATLAB Euler)")
        print(
            f"  {'state':12s} {'rel|x|':>9s} {'rel(dx)':>9s} {'amplitude':>10s} {'ref end':>10s} "
            f"{'B end':>10s} {'Euler-BDF':>10s}"
        )
        for k, nm in enumerate(NAMES):
            print(
                f"  {nm:12s} {r['rel_abs'][k]:9.2e} {r['rel_resp'][k]:9.2e} "
                f"{r['resp_amplitude'][k]:10.4f} {r['ref_end'][k]:10.4f} {r['B_end'][k]:10.4f} "
                f"{r['euler_vs_bdf'][k]:10.2e}"
            )

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    panels = [
        (0, "L1 [m]", U.FT_TO_M, 0.0),
        (1, "L2 [m]", U.FT_TO_M, 0.0),
        (2, "p_S [MPa]", U.PSI_TO_PA / 1e6, 0.0),
        (7, "T_P1 (outlet lump) [degC]", 1 / 1.8, 0.0),
        (9, "T_P3 [degC]", 1 / 1.8, 0.0),
        (4, "T_M1 [degC]", 1 / 1.8, 0.0),
    ]
    styles = ["b", "g", "r", "k"]
    for ax, (k, lab, sc, _) in zip(axes.flat, panels):
        for (name, r), st in zip(res["cases"].items(), styles):
            tj = r["traj"]
            ax.plot(
                tj["t"], (tj["ref"][:, k] - X0_2016_US[k]) * sc, st, lw=2.5, label=f"{name} MATLAB"
            )
            ax.plot(
                tj["tB"][1:],
                (to_us(tj["XB"])[1:, k] - X0_2016_US[k]) * sc,
                st + "--",
                lw=1,
                alpha=0.8,
            )
            ax.plot(tj["tC"], (to_us(tj["XC"])[:, k] - X0_2016_US[k]) * sc, st + ":", lw=1)
        ax.set_ylabel(lab + " - initial")
        ax.set_xlabel("time [s]")
        ax.grid(True)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(
        "Isolated SG, 2016 code path: MATLAB Euler (solid) vs smrsim Euler (dashed) vs BDF (dotted)"
    )
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_sg_matlab.png")
    fig.savefig(out, dpi=120)
    print("\nplot:", out)


if __name__ == "__main__":
    main()
