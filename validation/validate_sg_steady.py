"""Validate the SG steady-state heat-transfer structure against New.m (dissertation App. B.2.1).

New.m is a marching steady-state calculation in SI at 100 % power: given the region lengths
(2.89 / 17.6 / 1.76 m), inlet/outlet conditions and the correlations of Eqs. 3.41-3.42 it
computes the primary, tube-metal and secondary temperature profile of Fig. 4.13.

Checks (asserted in tests/test_regression_matlab.py):
  1. `htc_tube_bank`, `htc_tube_inside` reproduce New.m's H1-H3, H_s1, H_s3 exactly when fed
     the same fluid properties, and `ua_effective` reproduces New.m's metal averages
     T_m = (T_mi + T_mo)/2 (< 1e-10 / < 1e-6).
  2. With New.m's effective conductances, lengths, cp values, h_o and its *closed* heat
     balance (T_Pi = T_pi_cal = 290.63 C, not the 291.1 C input: New.m's balance does not
     close), the dynamic model's primary rows f8..f10 vanish at New.m's temperatures
     (|f|/Q < 1e-4) and `temperature_profile` returns New.m's T_p / T_m arrays (< 1e-10).
Reported, not asserted (no reference of equal precision exists):
  3. Metal rows f5..f7 and secondary rows f1..f3 at New.m's state: New.m's secondary
     average temperatures come from the correlations (T_s1 = T_m1i - Q/(H A)), the dynamic
     model's from the enthalpy averages T(p, h1), T(p, h3); the implied region lengths.
  4. Free `steady_state()` with New.m's conductances and with `htc="correlation"` (iapws
     transport properties instead of New.m's hard-coded conductivities and XSteam
     viscosity): region lengths vs Table 4.3.

XSteam is replaced by iapws (IAPWS-IF97); New.m's viscosity my_pT is replaced by the iapws
IAPWS-2008 viscosity in the transcription (both A and B use it), so check 1 is exact.
New.m's wall resistance uses d_i + 2 t = 1.60 cm as the outer diameter while its flow and
area calculations use d_o = 1.5875 cm; the port carries that as `d_wall_o`.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from smrsim import SG_DISSERTATION_B1, SteamGenerator, props
from smrsim.steam_generator import htc_tube_bank, htc_tube_inside, ua_effective


# ---- XSteam stand-ins (SI: bar, degC, kJ/kg, kg/m3, Pa s) ----------------------------------
def h_pT(P_bar, T):
    return props.h_pT(P_bar * 1e5, T) / 1e3


def Cp_pt(P_bar, T):
    return props.cp_pT(P_bar * 1e5, T) / 1e3


def rho_pT(P_bar, T):
    return props.rho_pT(P_bar * 1e5, T)


def my_pT(P_bar, T):
    return props.mu_pT(P_bar * 1e5, T)


def _region_primary(G_p, P_p, T_p, L_k, Q_p, c_p, k_p, k_t, do, St, Sl, N, di, t):
    """One primary-side + wall block of New.m (identical algebra for the three regions)."""
    G_pc = G_p / N
    rho_p = rho_pT(P_p, T_p)
    A_pc = St * Sl - math.pi * (do / 2) ** 2
    V_pc = L_k * A_pc / 10000
    m_p = V_pc * rho_p
    v_p = (G_pc * L_k) / m_p
    v_mp = (St / (St - do)) * v_p
    mu_p = my_pT(P_p, T_p)
    Re_p = 0.01 * do * v_mp * rho_p / mu_p
    Pr_p = 1000 * c_p * mu_p / k_p
    Nu_p = 0.021 * Re_p**0.84 * Pr_p**0.36
    H = Nu_p * k_p / (do * 0.01)
    A_ph = (math.pi * do * L_k) / 100
    A_pht = N * A_ph
    T_mo = T_p - (Q_p / (H * A_pht)) * 1000
    R_t = (1 / (2 * math.pi * k_t * L_k)) * math.log((di / 2 + t) / (di / 2))
    H_t = 1 / (R_t * A_ph)
    T_mi = T_mo - (Q_p / (H_t * A_pht)) * 1000
    return H, H_t, T_mo, T_mi, (G_p, rho_p, mu_p, k_p, c_p * 1e3)


def _region_secondary(G_s, P_s, T_ref, L_k, Q_p, k_s, T_mi, mu_override, di, N):
    """Secondary single-phase block of New.m (subcooled with iapws viscosity, superheated
    with New.m's hard-coded steam viscosity)."""
    G_st = G_s / N
    rho_s = rho_pT(P_s, T_ref)
    A_sc = math.pi * (di / 2) ** 2 / 10000
    V_sc = L_k * A_sc
    m_s = V_sc * rho_s
    v_s = (G_st * L_k) / m_s
    mu_s = my_pT(P_s, T_ref) if mu_override is None else mu_override
    c_s = Cp_pt(P_s, T_ref)
    Re_s = 0.01 * di * v_s * rho_s / mu_s
    Pr_s = 1000 * c_s * mu_s / k_s
    Nu_s = 0.023 * Re_s**0.8 * Pr_s**0.4
    H_s = Nu_s * k_s / (di * 0.01)
    A_sh = (math.pi * di * L_k) / 100
    A_sht = N * A_sh
    T_s = T_mi - (Q_p / (H_s * A_sht)) * 1000
    return H_s, T_s, (G_s, rho_s, mu_s, k_s, c_s * 1e3)


def new_m():
    """New.m, verbatim algebra (SI), returns a dict of everything it computes."""
    G_p = 708
    P_p = 124.1
    T_pi = 291.1
    T_po = 245.5
    h_pi = h_pT(P_p, T_pi)
    h_po = h_pT(P_p, T_po)
    Q_p = G_p * (h_pi - h_po) / 1000
    G_s = 71.25
    P_s = 31
    T_so = 263.8
    T_si = 148.9
    h_so = h_pT(P_s, T_so)
    h_si = h_pT(P_s, T_si)
    Q_s = G_s * (h_so - h_si) / 1000
    h_s12 = props.sat_liquid(P_s * 1e5)[1] / 1e3
    Q_p1 = -(h_si - h_s12) * G_s
    c_p1 = Cp_pt(P_p, 249)
    T_p12 = Q_p1 / (c_p1 * G_p) + T_po
    h_s23 = props.sat_vapor(P_s * 1e5)[1] / 1e3
    Q_p2 = -(h_s12 - h_s23) * G_s
    c_p2 = Cp_pt(P_p, 278)
    T_p23 = Q_p2 / (c_p2 * G_p) + T_p12
    Q_p3 = -(h_s23 - h_so) * G_s
    c_p3 = Cp_pt(P_p, 290)
    T_pi_cal = Q_p3 / (c_p3 * G_p) + T_p23
    L_1, L_2, L_3 = 2.89, 17.6, 1.76
    T_p1 = (T_po + T_p12) / 2
    T_p2 = (T_p12 * (L_1 + L_2) - T_p1 * L_2) / L_1
    T_p3 = (T_p23 * (L_2 + L_3) - T_p2 * L_3) / L_2
    do, N, di, t = 1.5875, 1012, 1.42, 0.09
    St, Sl = do * 1.8, do * 1.5
    k_p = (0.630075, 0.601028, 0.573095)
    k_t = (16.16, 16.73, 16.92)
    H1, H_t1, T_m1o, T_m1i, pp1 = _region_primary(
        G_p, P_p, T_p1, L_1, Q_p1, c_p1, k_p[0], k_t[0], do, St, Sl, N, di, t
    )
    H2, H_t2, T_m2o, T_m2i, pp2 = _region_primary(
        G_p, P_p, T_p2, L_2, Q_p2, c_p2, k_p[1], k_t[1], do, St, Sl, N, di, t
    )
    H3, H_t3, T_m3o, T_m3i, pp3 = _region_primary(
        G_p, P_p, T_p3, L_3, Q_p3, c_p3, k_p[2], k_t[2], do, St, Sl, N, di, t
    )
    H_s1, T_s1, ps1 = _region_secondary(G_s, P_s, 194, L_1, Q_p1, 0.657239, T_m1i, None, di, N)
    H_s3, T_s3, ps3 = _region_secondary(
        G_s, P_s, 250, L_3, Q_p3, 0.047217458, T_m3i, 0.000017321, di, N
    )
    T_s12 = props.T_sat(P_s * 1e5) - 273.15
    T_s23 = T_s12
    L = 22.25
    T_m1 = (T_m1i + T_m1o) / 2
    T_m2 = (T_m2i + T_m2o) / 2
    T_m3 = (T_m3i + T_m3o) / 2
    T_m12 = (L_2 * T_m1 + L_1 * T_m2) / (L_1 + L_2)
    T_m23 = (L_3 * T_m2 + L_2 * T_m3) / (L_2 + L_3)
    T_mi = 2 * T_m1 - T_m12
    T_mo = 2 * T_m3 - T_m23
    return dict(
        Q_p=Q_p,
        Q_s=Q_s,
        Q=(Q_p1, Q_p2, Q_p3),
        T_pi_cal=T_pi_cal,
        c_p=(c_p1, c_p2, c_p3),
        L=(L_1, L_2, L_3),
        T_p_avg=(T_p1, T_p2, T_p3),
        T_m_avg=(T_m1, T_m2, T_m3),
        T_p=np.array([T_po, T_p1, T_p12, T_p23, T_p3, T_pi]),
        T_m=np.array([T_mi, T_m1, T_m12, T_m23, T_m3, T_mo]),
        T_s=np.array([T_si, T_s1, T_s12, T_s23, T_s3, T_so]),
        Length=np.array([0, L_1 / 2, L_1, L_1 + L_2, (L + L_1 + L_2) / 2, L]),
        H_o=(H1, H2, H3),
        H_t=(H_t1, H_t2, H_t3),
        H_s=(H_s1, None, H_s3),
        props_p=[pp1, pp2, pp3],
        props_s=[ps1, None, ps3],
        h_so=h_so * 1e3,
        h_si=h_si * 1e3,
        inputs=dict(m_S=G_s, T_Si=T_si, T_Pi=T_pi, m_P=G_p, p_S=P_s * 1e5),
        geom=dict(
            do=do * 1e-2,
            di=di * 1e-2,
            dwall=(di + 2 * t) * 1e-2,
            St=St * 1e-2,
            Sl=Sl * 1e-2,
            N=N,
            k_t=k_t,
        ),
    )


def compute():
    ref = new_m()
    g = ref["geom"]
    dw = g["dwall"]  # New.m's wall resistance uses d_i + 2 t = 1.60 cm, not d_o = 1.5875 cm
    # 1. correlation helpers vs New.m
    H_o = [htc_tube_bank(*ref["props_p"][k], g["do"], g["St"], g["Sl"], g["N"]) for k in range(3)]
    H_s = [
        htc_tube_inside(*ref["props_s"][k], g["di"], g["N"]) if ref["props_s"][k] else None
        for k in range(3)
    ]
    rel_H_o = max(abs(H_o[k] / ref["H_o"][k] - 1) for k in range(3))
    rel_H_s = max(abs(H_s[k] / ref["H_s"][k] - 1) for k in (0, 2))
    # effective per-length conductances implied by New.m (wall half-resistance folded in)
    UA_o = tuple(
        ua_effective(ref["H_o"][k], g["do"], g["k_t"][k], dw, g["di"], g["N"]) for k in range(3)
    )
    UA_i1 = ua_effective(ref["H_s"][0], g["di"], g["k_t"][0], dw, g["di"], g["N"])
    UA_i3 = ua_effective(ref["H_s"][2], g["di"], g["k_t"][2], dw, g["di"], g["N"])
    T_sat = ref["T_s"][2]  # two-phase: back-calculated from New.m's Q2 and metal average
    UA_i2 = ref["Q"][1] * 1e3 / (ref["L"][1] * (ref["T_m_avg"][1] - T_sat))
    T_m_from_UA = [
        ref["T_p_avg"][k] - ref["Q"][k] * 1e3 / (UA_o[k] * ref["L"][k]) for k in range(3)
    ]
    rel_Tm = max(abs(T_m_from_UA[k] - ref["T_m_avg"][k]) / ref["T_m_avg"][k] for k in range(3))
    # 2. dynamic model with New.m's closures at New.m's state
    params = SG_DISSERTATION_B1.with_(
        htc="constant",
        UA_o=UA_o,
        UA_i=(UA_i1, UA_i2, UA_i3),
        cp_P=tuple(c * 1e3 for c in ref["c_p"]),
        d_o=g["do"],
        d_i=g["di"],
        d_wall_o=dw,
        N=g["N"],
        k_M=g["k_t"],
    )
    sg = SteamGenerator(params)
    inp = ref["inputs"]
    u_cal = np.array([inp["m_S"], inp["m_S"], inp["T_Si"], ref["T_pi_cal"], inp["m_P"]])
    u = np.array([inp["m_S"], inp["m_S"], inp["T_Si"], inp["T_Pi"], inp["m_P"]])
    x = np.array(
        [ref["L"][0], ref["L"][1], inp["p_S"], ref["h_so"], *ref["T_m_avg"], *ref["T_p_avg"]]
    )
    Qw = np.array(ref["Q"]) * 1e3
    f_cal = sg.forcing(x, u_cal)
    f = sg.forcing(x, u)
    resid_primary = np.abs(f_cal[7:10]) / Qw
    resid_metal = np.abs(f[4:7]) / Qw
    resid_secondary = np.abs(f[0:3]) / Qw
    z, T_p, T_m, T_s = sg.temperature_profile(x, u)
    rel_profile = max(
        np.max(np.abs(T_p - ref["T_p"]) / ref["T_p"]), np.max(np.abs(T_m - ref["T_m"]) / ref["T_m"])
    )
    out_ = sg.outputs(x, u)
    T_S_model = (out_["T_S1"], out_["Tsat"], out_["T_S3"])
    L_implied = [Qw[k] / (params.UA_i[k] * (ref["T_m_avg"][k] - T_S_model[k])) for k in range(3)]
    # 3. free steady states: New.m conductances (constant) and correlations
    kw = dict(m_S=inp["m_S"], T_Si=inp["T_Si"], T_Pi=inp["T_Pi"], m_P=inp["m_P"], p_S=inp["p_S"])
    x_ss, u_ss = sg.steady_state(x_guess=x, **kw)
    sg_corr = SteamGenerator(params.with_(htc="correlation"))
    x_corr, _ = sg_corr.steady_state(x_guess=x_ss, **kw)
    return dict(
        ref=ref,
        H_o=H_o,
        H_s=H_s,
        rel_H_o=rel_H_o,
        rel_H_s=rel_H_s,
        UA_o=UA_o,
        UA_i=(UA_i1, UA_i2, UA_i3),
        rel_Tm=rel_Tm,
        f=f,
        f_cal=f_cal,
        resid_primary=resid_primary,
        resid_metal=resid_metal,
        resid_secondary=resid_secondary,
        rel_profile=rel_profile,
        L_implied=L_implied,
        T_S_model=T_S_model,
        x_newm=x,
        u=u,
        sg=sg,
        x_ss=x_ss,
        sg_corr=sg_corr,
        x_corr=x_corr,
        profile=(z, T_p, T_m, T_s),
    )


def _fmt(v):
    return " ".join(f"{a:.3e}" for a in v)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = compute()
    ref = r["ref"]
    B1 = SG_DISSERTATION_B1
    print(
        f"New.m heat balance: Q_p = {ref['Q_p']:.3f} MW, Q_s = {ref['Q_s']:.3f} MW, "
        f"T_pi_cal = {ref['T_pi_cal']:.3f} C (input 291.1: balance does not close)"
    )
    print("New.m region heats Q1..3 [MW]: " + " ".join(f"{q / 1e3:.4f}" for q in ref["Q"]))
    print(f"HTC helpers vs New.m: primary max rel {r['rel_H_o']:.1e}, secondary {r['rel_H_s']:.1e}")
    print(
        "Effective UA_o [W/m/K]: "
        + " ".join(f"{v:9.1f}" for v in r["UA_o"])
        + "   (2016 code: "
        + " ".join(f"{v:9.1f}" for v in B1.UA_o)
        + ")"
    )
    print(
        "Effective UA_i [W/m/K]: "
        + " ".join(f"{v:9.1f}" for v in r["UA_i"])
        + "   (2016 code: "
        + " ".join(f"{v:9.1f}" for v in B1.UA_i)
        + ")"
    )
    print(f"metal averages from UA_o vs New.m: rel {r['rel_Tm']:.1e}")
    print(f"temperature profile arrays vs New.m: rel {r['rel_profile']:.1e}")
    print(f"primary rows |f8..f10|/Q at New.m state (T_Pi = T_pi_cal): {_fmt(r['resid_primary'])}")
    print(f"metal rows   |f5..f7|/Q  (model T_S from h_avg vs New.m):  {_fmt(r['resid_metal'])}")
    print(
        f"secondary    |f1..f3|/Q:                                   {_fmt(r['resid_secondary'])}"
    )
    print(
        "secondary averages: model T(p,h) "
        + " ".join(f"{v:.2f}" for v in r["T_S_model"])
        + " C;  New.m "
        + " ".join(f"{v:.2f}" for v in ref["T_s"][[1, 2, 4]])
        + " C"
    )
    print(
        "lengths that would zero f1..f3 with New.m temperatures [m]: "
        + " ".join(f"{v:.3f}" for v in r["L_implied"])
        + "   (New.m 2.89 17.60 1.76)"
    )
    for lab, sg, xs in (
        ("New.m UA (constant)", r["sg"], r["x_ss"]),
        ("correlations + iapws transport", r["sg_corr"], r["x_corr"]),
    ):
        o = sg.outputs(xs, r["u"])
        print(
            f"free steady state, {lab}: L = {xs[0]:.3f} {xs[1]:.3f} {o['L3']:.3f} m, "
            f"T_So = {o['T_So']:.2f} C, T_Po = {o['T_Po']:.2f} C"
        )
    print("Table 4.3: L = 2.90 17.60 1.75 m, T_So 264 C, T_Po 246 C")

    xc = r["x_corr"]
    zc, T_pc, T_mc, T_sc = r["sg_corr"].temperature_profile(xc, r["u"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ref["Length"], ref["T_p"], "r", lw=3, label="primary (New.m)")
    ax.plot(ref["Length"], ref["T_s"], "b--", lw=3, label="secondary (New.m)")
    ax.plot(ref["Length"], ref["T_m"], "k:", lw=3, label="tube metal (New.m)")
    ax.plot(zc, T_pc, "r.-", lw=1, ms=8, label="smrsim steady_state, correlations")
    ax.plot(zc, T_sc, "b.-", lw=1, ms=8)
    ax.plot(zc, T_mc, "k.-", lw=1, ms=8)
    ax.set_xlabel("tube length [m]")
    ax.set_ylabel("temperature [degC]")
    ax.grid(True)
    ax.legend()
    ax.set_title("SG steady-state temperature profile at 100 % (Fig. 4.13)")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_sg_steady.png")
    fig.savefig(out, dpi=120)
    print("plot:", out)


if __name__ == "__main__":
    main()
