"""Validate smrsim.plant (2016 code path) against Complete_Model_Code_3.m.

Coupled single-module plant, forward Euler 5 ms, 300 s, four cases at t = 20 s:
  case 1  rho_ext + 5 cents                       (the script's saved case)
  case 2  h_i + 5 Btu/lb  (feedwater enthalpy; applied through T_Si in the port)
  case 3  m_So and m_Si + 1 %  (feedwater follows steam flow)
  case 4  Q_h + 100 kW for 20-120 s  (the heater term exists in the loop)
None of these is a Ch. 4 figure: the .m has no valve law and no turbine (step4-plant.md 4.7, 4a).

Runs per case:
  A. verbatim Python transcription of the Complete_Model_Code_3.m Euler loop (US units,
     literal `ind` from validation/validate_sg_matlab.py -- the independent transcription --
     XSteamUS replaced by pyXSteam in FLS units, one-step lag on the surge flow)  -> reference
  B. smrsim Plant, PLANT_MATLAB_2016, simulate_euler(lag_surge=True), dt = 5 ms -> must match
     A to < 1e-4 (max rel. deviation on every state and on x - x0)
  C. same preset, scipy BDF                                                  -> Euler error

Deliberate difference from the .m: hi is evaluated as h(450.1275 psia, 300 F) = 270.4637
Btu/lb on both sides instead of the literal 270.4635 (as in validate_sg_matlab.py), so the
comparison tests the equations rather than that rounding. `compute()` is used by
tests/test_regression_matlab.py.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pyXSteam.XSteam import XSteam
from scipy.optimize import brentq

from smrsim import PLANT_MATLAB_2016, Plant, props
from smrsim import units as U
from validation.validate_sg_matlab import IND_2016

T_END, DT, T_STEP, T_OFF = 300.0, 0.005, 20.0, 120.0
_XS = XSteam(XSteam.UNIT_SYSTEM_FLS)
CASES = {  # name: (dRext [$], dhi [Btu/lb], flow factor, Q [kW])
    "rho_ext +5 cents": (0.05, 0.0, 1.0, 0.0),
    "h_i +5 Btu/lb": (0.0, 5.0, 1.0, 0.0),
    "m_So +1 % (m_Si = m_So)": (0.0, 0.0, 1.01, 0.0),
    "Q_h +100 kW, 20-120 s": (0.0, 0.0, 1.0, 100.0),
}
NAMES = (
    "P [MW]",
    "T_F [F]",
    "T_C1 [F]",
    "T_C2 [F]",
    "T_HL [F]",
    "L1 [ft]",
    "L2 [ft]",
    "p_S [psia]",
    "T_M1 [F]",
    "T_M2 [F]",
    "T_M3 [F]",
    "T_P1 [F]",
    "T_P2 [F]",
    "T_P3 [F]",
    "T_DR [F]",
    "C [MW]",
    "p_P [psia]",
)
# plant state index for each reference channel, and the SI -> US conversion
_IDX = [0, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15, 16, 6, 1, 17]
_HI0 = _XS.h_pt(450.1275, 300.0)  # Btu/lb (code: 270.4635)


def matlab_reference(dRext, dhi, kflow, Q_kw):
    """Complete_Model_Code_3.m lines 6-173, verbatim (US units), hooks at t = 20 s."""
    delt = DT
    beta, lam, clam = 0.007, 0.1, 20e-6
    Rext = 0.0
    alphac, alphaf, alphap, f = -1e-4, -1.2e-5, 0.6e-6, 0.975
    mf, Ufc, Afc, mc = 22677.0, 199.7632, 6275.7, 3231.6
    thex, acc, H, alpha = 1.0326e-3, 32.174, 25.9547, 1.412e-3
    pres = 1850.0
    power, Pre = 159.9365, 559777.746917036
    Tf, T1, T2, Tin = 939.4165, 515.0085, 555.9913, 474.0257
    L = 73.0
    Tpi = 555.1706
    msi = mso = 157.143
    hi = _HI0
    L1, L2, pS, ho = 9.4989, 58.0033, 450.1275, 1243.8
    Tm1, Tm2, Tm3 = 463.9013, 521.3345, 547.2716
    Tp1, Tp2, Tp3 = 481.4203, 534.0132, 553.8418
    pP = 1799.88
    Q = 0.0
    Wsp = 0.0
    Ws = 0.0
    Tsat = _XS.tsat_p(pP)
    vf = _XS.vL_p(pP)
    hf = _XS.hL_p(pP)
    hg = _XS.hV_p(pP)
    mw, ms, Vs = 4129.55, 458.57, 102.0
    R, hfP, vfP, TsatP = 53.35, 0.119, 4e-6, 0.0771
    hhl = _XS.h_pt(1800.0, 555.1)
    hcl = _XS.h_pt(1800.0, 474.0)
    A = (R * (Tsat + 460.67) / (Vs - R * ms * TsatP / 144 - pP * mw * vfP)) / 144
    B = pP * vf / (Vs - R * ms * TsatP / 144 - pP * mw * vfP)
    ind = IND_2016
    rows = []
    t = 0.0
    while t <= T_END + 1e-9:
        if T_STEP - 0.001 < t < T_STEP + 0.001:
            Rext += dRext
            hi += dhi
            msi *= kflow
            mso *= kflow
            Q += Q_kw
        if T_OFF - 0.001 < t < T_OFF + 0.001:
            Q -= Q_kw
        h = hhl if Ws >= 0 else hf
        cc = _XS.Cp_pt(pres, T1)
        cf = 1e-8 * Tf**2 - 6e-5 * Tf + 0.155
        q = _XS.rho_pt(pres, T1)
        wc = np.sqrt(2 * q * thex * acc * H * (T1 - Tin) / alpha)
        Ro = (
            Rext * beta
            + (alphac / 2) * (T1 - 515.0085)
            + (alphac / 2) * (T2 - 555.9913)
            + alphaf * (Tf - 939.4165)
            + alphap * (pP - 1799.88)
        )
        RHS1 = msi * (hi - 0.2535 * pS - 323.23) + 32.1951 * L1 * (
            Tm1 - (195.7 + 0.117887 * pS + 0.4784 * hi)
        )
        RHS2 = (
            msi * (0.2535 * pS + 323.23)
            - mso * (-0.004 * pS + 1207)
            + 32.014 * L2 * (Tm2 - (0.2241 * pS + 355.48))
        )
        RHS3 = mso * (-0.004 * pS + 1207 - ho) + 16.784 * (L - L1 - L2) * (
            Tm3 - (-542.9 + 0.21452 * pS + 0.746 * ho)
        )
        RHS4 = msi - mso
        RHS5 = 5.57978 * (Tp1 - Tm1) - 1.14 * (Tm1 - (195.7 + 0.117887 * pS + 0.4784 * hi))
        RHS6 = 5.711 * (Tp2 - Tm2) - 1.1143 * (Tm2 - (0.2241 * pS + 355.48))
        RHS7 = 5.796 * (Tp3 - Tm3) - 0.5793 * (Tm3 - (-542.9 + 0.21452 * pS + 0.746 * ho))
        RHS8 = (3.96e-4) * wc * ((2 * (Tp1 * L2 + Tp2 * L1) / (L1 + L2)) - 2 * Tp1) - 0.055 * L1 * (
            Tp1 - Tm1
        )
        RHS9 = (6.89e-5) * wc * (
            -Tp1 * L2 / (L1 + L2)
            + Tp2 * ((L - L1 - L2) / (L - L1) - L1 / (L1 + L2))
            + Tp3 * L2 / (L - L1)
        ) - (9.261e-3) * L2 * (Tp2 - Tm2)
        RHS10 = (7.49e-4) * wc * (Tpi - (Tp2 * (L - L1 - L2) + Tp3 * L2) / (L - L1)) - 0.09861 * (
            L - L1 - L2
        ) * (Tp3 - Tm3)
        dpower = Ro * (power / clam) - (beta * power) / clam + Pre * lam
        dPre = (beta / clam) * power - lam * Pre
        dTf = (f / (mf * cf)) * (3412000 / 3600) * power - ((Ufc * Afc) / (mf * cf)) * (
            1 / 3600
        ) * (Tf - T1)
        dT1 = (
            ((1 - f) / (2 * mc * cc)) * (3412000 / 3600) * power
            + ((Ufc * Afc) / (2 * mc * cc)) * (1 / 3600) * (Tf - T1)
            - (wc / mc) * (T1 - Tin)
        )
        dT2 = (
            ((1 - f) / (2 * mc * cc)) * (3412000 / 3600) * power
            + ((Ufc * Afc) / (2 * mc * cc)) * (1 / 3600) * (Tf - T1)
            - (wc / mc) * (T2 - T1)
        )
        dTpi = (T2 - Tpi - 0.8207) / 10.13
        R_ = [RHS1, RHS2, RHS3, RHS4, RHS5, RHS6, RHS7, RHS8, RHS9, RHS10]
        ds = [sum(ind[i, j] * R_[j] for j in range(10)) for i in range(10)]
        dL1, dL2, dpS = ds[0], ds[1], ds[2]
        dTm1, dTm2, dTm3, dTp1, dTp2, dTp3 = ds[4], ds[5], ds[6], ds[7], ds[8], ds[9]
        dTin = (Tp1 - Tin - 7.3946) / 30.8
        RHS = mw * (hfP - vf * 144 / 778.17) + (hg - hf) / A + B * (hg - hf) / (A * (A - B))
        dpP = (
            Q * 0.948
            + (h - hf + B * (hg - hf) / (A - B)) * Ws
            + (hcl - hf + B * (hg - hf) / (A - B)) * Wsp
        ) / RHS
        Ws = dT1 * 3.795 + dTpi * 23.46 + dTp1 * 22.02 + dTin * 47.22
        power += dpower * delt
        Pre += dPre * delt
        Tf += dTf * delt
        T1 += dT1 * delt
        T2 += dT2 * delt
        Tpi += dTpi * delt
        L1 += dL1 * delt
        L2 += dL2 * delt
        pS += dpS * delt
        Tm1 += dTm1 * delt
        Tm2 += dTm2 * delt
        Tm3 += dTm3 * delt
        Tp1 += dTp1 * delt
        Tp2 += dTp2 * delt
        Tp3 += dTp3 * delt
        Tin += dTin * delt
        pP += delt * dpP
        vf = _XS.vL_p(pP)
        hf = _XS.hL_p(pP)
        hg = _XS.hV_p(pP)
        A = (R * (Tsat + 460.67) / (Vs - R * ms * TsatP / 144 - pP * mw * vfP)) / 144
        B = pP * vf / (Vs - R * ms * TsatP / 144 - pP * mw * vfP)
        rows.append(
            (t, power, Tf, T1, T2, Tpi, L1, L2, pS, Tm1, Tm2, Tm3, Tp1, Tp2, Tp3, Tin, Pre, pP)
        )
        t += delt
    return np.array(rows)


def _T_Si_for_hi(hi_btu):
    """Feedwater temperature [degC] giving h(p_S0, T) = hi [Btu/lb] with the port's props."""
    p_S0 = PLANT_MATLAB_2016.p_S0
    target = hi_btu * U.BTU_LB_TO_J_KG
    return brentq(lambda T: props.h_pT(p_S0, T) - target, 100.0, 200.0, xtol=1e-10)


def port_setup(dRext, dhi, kflow, Q_kw):
    """(PlantParams, u(t)) for the case."""
    params = PLANT_MATLAB_2016.with_(feedwater="follow") if kflow != 1.0 else PLANT_MATLAB_2016
    T_Si0 = _T_Si_for_hi(_HI0)
    T_Si1 = _T_Si_for_hi(_HI0 + dhi)
    beta = params.core.beta
    Q_W = Q_kw * 0.948 * U.BTU_TO_J  # the code's kW -> Btu/s factor, as in validate_pressurizer

    def u(t):
        on = t > T_STEP - 0.001
        heater = on and not (t > T_OFF - 0.001)
        return (
            dRext * beta * on,
            Q_W * heater,
            params.C_L0 * (kflow if on else 1.0),
            T_Si1 if on else T_Si0,
            params.m_Si0,
            0.0,
            params.p_S0,
        )

    return params, u


def to_us(X):
    """Plant state trajectory (SI) -> the 17 reference channels in the code's units."""
    Y = np.empty((X.shape[0], len(_IDX)))
    for k, i in enumerate(_IDX):
        col = X[:, i]
        if i in (0, 1):
            Y[:, k] = col / 1e6
        elif i in (7, 8):
            Y[:, k] = col / U.FT_TO_M
        elif i in (9, 17):
            Y[:, k] = col / U.PSI_TO_PA
        else:
            Y[:, k] = U.C_to_F(col)
    return Y


def _run_pair(spec):
    """(t, reference channels, port channels, x0, tB, XB, plant, u) for one case."""
    ref = matlab_reference(*spec)
    params, u = port_setup(*spec)
    plant = Plant(params)
    x0, _, _ = plant.steady_state()
    tB, XB = plant.simulate_euler(x0, u, T_END, dt=DT, lag_surge=True)
    YB = to_us(XB)
    n = min(len(ref), len(YB) - 1)
    return ref[:n, 0], ref[:n, 1:], YB[1 : n + 1], x0, tB, XB, plant, u


def compute(cases=None, with_bdf=True):
    """Per case: rel_abs = max |x_B - x_ref| / |x_ref| over states and time; rel_resp = the
    same deviation relative to the response amplitude, where the response of each code is
    measured against its OWN undisturbed run (the 2016 initial state is not an exact
    equilibrium of either code and the two drift apart by ~4e-7 because their IF97
    implementations differ by 4e-7 in cp; that drift is not part of the response to the
    disturbance -- the dissertation figures plot deviations the same way). rel_resp_raw is
    the uncorrected version, relative to the initial state."""
    cases = CASES if cases is None else cases
    out = {"cases": {}}
    _, S_ref0, S_B0, *_ = _run_pair((0.0, 0.0, 1.0, 0.0))
    for name, spec in cases.items():
        t_, S_ref, S_B, x0, tB, XB, plant, u = _run_pair(spec)
        n = min(len(S_ref), len(S_ref0))
        S_ref, S_B = S_ref[:n], S_B[:n]
        S0 = to_us(x0[None, :])[0]
        rel_abs = np.max(np.abs(S_B - S_ref) / np.abs(S_ref), axis=0)
        resp_raw = np.max(np.abs(S_ref - S0), axis=0)
        rel_resp_raw = np.max(np.abs(S_B - S_ref), axis=0) / np.where(
            resp_raw > 0, resp_raw, np.inf
        )
        d_ref, d_B = S_ref - S_ref0[:n], S_B - S_B0[:n]
        resp = np.max(np.abs(d_ref), axis=0)
        rel_resp = np.max(np.abs(d_B - d_ref), axis=0) / np.where(resp > 0, resp, np.inf)
        r = {
            "rel_abs": rel_abs,
            "rel_resp": rel_resp,
            "rel_resp_raw": rel_resp_raw,
            "ref_end": S_ref[-1],
            "B_end": S_B[-1],
            "resp_amplitude": resp,
            "x0": x0,
            "traj": {"t": t_[:n], "ref": S_ref, "tB": tB, "XB": XB},
        }
        if with_bdf:
            tC, XC = plant.simulate(x0, u, T_END, dt_out=0.05)
            YC = to_us(XC)
            iB = np.searchsorted(tB, tC)
            r["euler_vs_bdf"] = np.max(np.abs(to_us(XB)[iB] - YC), axis=0)
            r["traj"].update({"tC": tC, "XC": XC})
        out["cases"][name] = r
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = compute()
    for name, r in res["cases"].items():
        print(f"\n{name}: B (SI, PLANT_MATLAB_2016, Euler + lagged surge) vs A (MATLAB Euler)")
        print(
            f"  {'state':12s} {'rel|x|':>9s} {'rel(dx)':>9s} {'raw':>9s} {'amplitude':>10s} "
            f"{'ref end':>11s} {'B end':>11s} {'Euler-BDF':>10s}"
        )
        for k, nm in enumerate(NAMES):
            print(
                f"  {nm:12s} {r['rel_abs'][k]:9.2e} {r['rel_resp'][k]:9.2e} "
                f"{r['rel_resp_raw'][k]:9.2e} {r['resp_amplitude'][k]:10.4f} "
                f"{r['ref_end'][k]:11.4f} {r['B_end'][k]:11.4f} {r['euler_vs_bdf'][k]:10.2e}"
            )
        print(
            f"  worst: rel|x| {r['rel_abs'].max():.2e}  rel(dx) {r['rel_resp'].max():.2e}  "
            f"(raw, vs the initial state: {r['rel_resp_raw'].max():.2e})"
        )

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    panels = [
        (0, "P [MW]"),
        (3, "T_C2 [F]"),
        (7, "p_S [psia]"),
        (5, "L1 [ft]"),
        (14, "T_DR [F]"),
        (16, "p_P [psia]"),
    ]
    styles = ["b", "g", "r", "k"]
    for ax, (k, lab) in zip(axes.flat, panels):
        for (name, r), st in zip(res["cases"].items(), styles):
            tj = r["traj"]
            S0 = to_us(r["x0"][None, :])[0]
            ax.plot(tj["t"], tj["ref"][:, k] - S0[k], st, lw=2.5, label=f"{name} MATLAB")
            ax.plot(tj["tB"][1:], to_us(tj["XB"])[1:, k] - S0[k], st + "--", lw=1, alpha=0.8)
            ax.plot(tj["tC"], to_us(tj["XC"])[:, k] - S0[k], st + ":", lw=1)
        ax.set_ylabel(lab + " - initial")
        ax.set_xlabel("time [s]")
        ax.grid(True)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(
        "Coupled plant, 2016 path: MATLAB Euler (solid) vs smrsim Euler (dashed) vs BDF (dotted)"
    )
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_plant_matlab.png")
    fig.savefig(out, dpi=120)
    print("\nplot:", out)


if __name__ == "__main__":
    main()
