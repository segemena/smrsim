"""Paper-1 Part 3 (hand-off H-D4 of the DYSN note, docs/notes/dysn2024/; 2026-09-17): the three
natural-response ramps of Fakhraei et al. (2024, Prog. Nucl. Energy 170:105128, "DYSN",
Figs. 10-15) on PLANT_DCA2020 in their assignment, next to their DYSN and RELAP5 traces -- the
only RELAP5-benchmarked natural-response transients on the DCA point in print (note P-3).

Assignment [P] (their Table 5, DYSN column): 160 MW, p_S 3.448 MPa, m_S 67.07 kg/s, T_fw
421.87 K, p_P 12.76 MPa; `Plant.steady_state` with T_avg free (the note's plant row: T_HL /
T_DR 4.2 / 4.9 K above theirs, because their printed point is open by 2 % -- note F-1).
Valve and feedwater fixed, no control, no protection: their conditions. The ramps [P]
(Figs. 10 / 12 / 14): over 200-500 s, hold to 1500 s, back over 1500-1800 s, 2500 s --
(1) external reactivity 0 -> -35 pcm, (2) feedwater 67.07 -> 70.4 kg/s (+5 %), (3) feedwater
temperature -10 K. Two coefficient sets: the shipped CORE_DCA2020 (MTC = the full-power
band midpoint) and THEIR BOC set (Table 6: Doppler -2.934e-5 /K = ALPHA_F_DCA2020_CH15, the
least-negative best estimate; MTC = 0). The published DYSN-RELAP5 agreement is an agreement
at MTC = 0 (note F-2), so paper 1's Part 3 states the MTC of every run and shows the BOC
set as the sensitivity (P-3).

Reported: the deviations from each model's own initial value at the times the figures are
read [F] (their RELAP5 curves sit on offset axes, note S-2), side by side; and the BUOYANCY
CHECK on every run (D40): the loop's IAPWS head rho(T_DR) - rho(T_HL) against the flow law's
own driving term (ReactorCore.head, per CoreParams.buoyancy_head) between rest and 1500 s,
with the T_avg shift and the flow change next to DYSN's and RELAP5's. Since step 5e
(2026-09-18) PLANT_DCA2020 drives with the live-density head and the gap is ~0; the
constant-beta_t form's temperature-level dependence had the wrong sign (a run that cools the
loop gained a spurious flow rise: +1.03..+1.13 %-points of head per kelvin), pinned on the
pre-5e variant in tests/test_dysn2024_cited_numbers.py as D40's record. The flow's sign now
follows the codes'; its magnitude sits below theirs by the thermal-centre shift (D41).

Reproduces the note's Sec. 6 table (its script, docs/notes/dysn2024/dysn2024_closure.py, is
the study-note record; this file does not import it -- the release ships validation/, not
the notes, docs/RELEASE_CHECKLIST.md Sec. 6); tests/test_dysn2024_cited_numbers.py pins the
headline numbers.

Run:  python validation/validate_plant_dca_dysn.py   (~1.5 min; writes validate_plant_dca_dysn.png)
"""

from __future__ import annotations

import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# one BLAS thread (review 2026-09-09 R5; the note's script met a one-off SGDomainError inside
# BDF's initial-step probe under a multithreaded BLAS), set before numpy is imported
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

from smrsim import CORE_DCA2020, PLANT_DCA2020, Plant, props  # noqa: E402

K0 = 273.15
# their assignment [P] (Table 5, DYSN column)
P_DY, P_S_DY, M_S_DY, T_FW_DY, P_P_DY = 160e6, 3.448e6, 67.07, 421.87 - K0, 12.76e6
M_C_DY = {"DYSN": 587.41, "RELAP5": 587.5}  # [kg/s] their primary flows at rest [P]
# their BOC set [P] (Table 6)
DTC_BOC, MTC_BOC = -2.934e-5, 0.0  # [1/K]
# the ramps [P] (Figs. 10 / 12 / 14)
RHO_RAMP = -3.5e-4
FW_RAMP = (67.07, 70.4)  # [kg/s]
T_FW_RAMP = (421.87 - K0, 411.87 - K0)  # [degC]
T_END, DT = 2500.0, 2.0
BREAKS = (200.0, 500.0, 1500.0, 1800.0)
EVERY = 5  # outputs (T_So, m_C, superheat) every EVERY-th 2-s sample

# [F] readings of Figs. 11 / 13 / 15 (the note's Sec. 2.3; 220-dpi renders, +-0.3 MW, +-0.3 K,
# +-0.5 kg/s, +-0.03 MPa): deviations from each code's own initial value
FIG = {
    "rho -35 pcm": {
        "DYSN": dict(dP_500=-7.4, dP_1500=-5.8, dP_peak=1.5, dP_2500=0.1, dTout=-5.7,
                     dTin=-5.0, dTso=-27.0, dmC_500=-4.1, dmC_1500=-2.0, dmC_peak=2.4,
                     dpP=-0.38, dpP_2500=-0.11),
        "RELAP5": dict(dP_500=-7.0, dP_1500=-5.0, dP_peak=1.5, dP_2500=-0.8, dTout=-6.1,
                       dTin=-6.7, dTso=-22.5, dmC_500=-5.5, dmC_1500=-2.2, dmC_peak=2.5,
                       dpP=-0.46, dpP_2500=0.64),
    },
    "feedwater +5 %": {
        "DYSN": dict(dP_1500=3.1, dP_2500=1.0, dTout=-2.8, dTin=-4.0, dTso=-24.2,
                     dmC_1500=4.2, dpP=-0.24, dpP_2500=-0.03),
        "RELAP5": dict(dP_1500=2.7, dP_2500=-0.7, dTout=-4.7, dTin=-6.0, dTso=-23.8,
                       dmC_1500=8.3, dpP=-0.36, dpP_2500=0.51),
    },
    "feedwater -10 K": {
        "DYSN": dict(dP_1500=1.7, dP_2500=0.4, dTout=-1.5, dTin=-2.2, dTso=-5.2,
                     dmC_1500=2.4, dpP=-0.14, dpP_2500=0.0),
        "RELAP5": dict(dP_1500=1.9, dP_2500=-0.6, dTout=-3.3, dTin=-4.4, dTso=-11.5,
                       dmC_1500=4.4, dpP=-0.26, dpP_2500=0.34),
    },
}  # fmt: skip
UNITS = dict(dP_500="MW", dP_1500="MW", dP_peak="MW", dP_2500="MW", dTout="K", dTin="K",
             dTso="K", dmC_500="kg/s", dmC_1500="kg/s", dmC_peak="kg/s", dpP="MPa",
             dpP_2500="MPa")  # fmt: skip


def _ramp(t, t1, t2, a, b):
    if t <= t1:
        return a
    if t >= t2:
        return b
    return a + (b - a) * (t - t1) / (t2 - t1)


def trapezoid(t, v0, v1):
    """v0 -> v1 over 200-500 s, hold, back over 1500-1800 s (Figs. 10 / 12 / 14)."""
    if t < 1500.0:
        return _ramp(t, 200.0, 500.0, v0, v1)
    return _ramp(t, 1500.0, 1800.0, v1, v0)


# the input vector (rho_ext, Q_h, C_L, T_Si, m_Si, m_sp, p_H) around the rest inputs u0
CASES = {
    "rho -35 pcm": lambda t, u0: np.array(
        [trapezoid(t, 0.0, RHO_RAMP), 0.0, u0[2], u0[3], u0[4], 0.0, u0[6]]
    ),
    "feedwater +5 %": lambda t, u0: np.array(
        [0.0, 0.0, u0[2], u0[3], trapezoid(t, *FW_RAMP), 0.0, u0[6]]
    ),
    "feedwater -10 K": lambda t, u0: np.array(
        [0.0, 0.0, u0[2], trapezoid(t, *T_FW_RAMP), u0[4], 0.0, u0[6]]
    ),
}
SETS = {
    "shipped": PLANT_DCA2020.with_(feedwater="input", m_Si0=M_S_DY),
    "DYSN BOC set": PLANT_DCA2020.with_(
        feedwater="input", m_Si0=M_S_DY, core=CORE_DCA2020.with_(alpha_F=DTC_BOC, alpha_C=MTC_BOC)
    ),
}


def heads(pl, x):
    """(IAPWS head rho(T_DR) - rho(T_HL), the flow law's driving term ReactorCore.head at the
    core lumps and the downcomer inlet) [kg/m3] at state x: the loop's buoyancy with live
    densities against what the model's law sees (D40 / D35)."""
    T_C1, T_C2, T_HL, T_DR, p_P = x[3], x[4], x[5], x[6], x[17]
    iapws = props.rho_pT(p_P, T_DR) - props.rho_pT(p_P, T_HL)
    model = pl.core.head(T_C1, T_C2, T_DR, p_P)
    return float(iapws), float(model)


def run(set_name, case):
    """One 2500-s ramp in their assignment; the deviations at the read times, the traces and
    the buoyancy check."""
    pl = Plant(SETS[set_name])
    uf = CASES[case]
    with warnings.catch_warnings():
        # trial states outside the SG domain (the root iteration's and BDF's; D23's class):
        # numpy / iapws RuntimeWarnings, nothing on the converged state or the accepted steps
        warnings.simplefilter("ignore", RuntimeWarning)
        x0, u0, pl = pl.steady_state(
            P=P_DY, p_S=P_S_DY, C_L=M_S_DY / P_S_DY, T_Si=T_FW_DY, p_P=P_P_DY
        )
        t0 = time.time()
        t, X = pl.simulate(x0, lambda tt: uf(tt, u0), t_end=T_END, dt_out=DT, t_breaks=BREAKS)
        runtime = time.time() - t0
    i = {tt: int(np.argmin(np.abs(t - tt))) for tt in (500.0, 1500.0, 2500.0)}
    sub = range(0, len(t), EVERY)
    outs = [pl.outputs(X[k], uf(t[k], u0)) for k in sub]
    ts = t[::EVERY]
    o0 = pl.outputs(x0, u0)
    mC = np.array([o["m_C"] for o in outs]) - o0["m_C"]
    Tso = np.array([o["T_So"] for o in outs]) - o0["T_So"]
    dP = (X[:, 0] - X[0, 0]) / 1e6
    late = t >= 1500.0
    i_pk = int(np.argmax(dP[late])) + int(np.argmax(late))
    j = {tt: int(np.argmin(np.abs(ts - tt))) for tt in (500.0, 1500.0)}
    h0, h1 = heads(pl, X[0]), heads(pl, X[i[1500.0]])
    return {
        "runtime [s]": runtime,
        "t": t,
        "dP": dP,
        "dT_HL": X[:, 5] - X[0, 5],
        "dT_DR": X[:, 6] - X[0, 6],
        "ts": ts,
        "dT_So": Tso,
        "dm_C": mC,
        "dP_500": dP[i[500.0]],
        "dP_1500": dP[i[1500.0]],
        "dP_peak": dP[i_pk],
        "t_peak": t[i_pk],
        "dP_2500": dP[i[2500.0]],
        "dP_min": dP.min(),
        "t_min": t[int(np.argmin(dP))],
        "dTout": X[i[1500.0], 5] - X[0, 5],
        "dTin": X[i[1500.0], 6] - X[0, 6],
        "dTso": Tso[j[1500.0]],
        "dmC_500": mC[j[500.0]],
        "dmC_1500": mC[j[1500.0]],
        "dmC_peak": mC[ts >= 1500.0].max(),
        "dpP": (X[i[1500.0], 17] - X[0, 17]) / 1e6,
        "dpP_2500": (X[i[2500.0], 17] - X[0, 17]) / 1e6,
        "L1": (X[0, 7], X[i[1500.0], 7]),
        "L2": (X[0, 8], X[i[1500.0], 8]),
        "L3_min": float((pl.sg.p.L - X[:, 7] - X[:, 8]).min()),
        "superheat_min": min(o["superheat"] for o in outs),
        "m_C0": o0["m_C"],
        "dT_avg_1500": 0.5 * (X[i[1500.0], 5] - X[0, 5] + X[i[1500.0], 6] - X[0, 6]),
        "head_iapws": (h0[0], h1[0]),
        "head_model": (h0[1], h1[1]),
        "x_rest": X[0].copy(),  # the two states the head check reads (a caller may re-read)
        "x_1500": X[i[1500.0]].copy(),
    }


def compute():
    t0 = time.time()
    res = {(s, c): run(s, c) for s in SETS for c in CASES}
    res["elapsed"] = time.time() - t0
    return res


def main():
    res = compute()
    print(
        f"PLANT_DCA2020 in the DYSN assignment (160 MW, p_S {P_S_DY / 1e6:.3f} MPa, m_S {M_S_DY} "
        f"kg/s, T_fw {T_FW_DY:.2f} C, p_P {P_P_DY / 1e6:.2f} MPa; T_avg free), fixed valve and "
        "feedwater, no control; ramps 200-500 s, back 1500-1800 s, 2500 s"
    )
    for (s, c), r in ((k, v) for k, v in res.items() if k != "elapsed"):
        print(
            f"  [{s}] {c}: {r['runtime [s]']:.0f} s; dP min {r['dP_min']:+.2f} MW at "
            f"{r['t_min']:.0f} s, peak after 1500 s {r['dP_peak']:+.2f} at {r['t_peak']:.0f} s; "
            f"L1 {r['L1'][0]:.2f} -> {r['L1'][1]:.2f} m, L2 {r['L2'][0]:.2f} -> {r['L2'][1]:.2f} m "
            f"(1500 s), L3 min {r['L3_min']:.2f} m, superheat min {r['superheat_min']:.1f} K"
        )
    print(
        "\nside by side: deviations from each model's own initial value "
        "(DYSN / RELAP5 [F], smrsim [D])"
    )
    for c in CASES:
        print(f"  {c}:")
        print(
            f"    {'quantity':12s} {'DYSN [F]':>9s} {'RELAP5 [F]':>11s} {'shipped':>9s} "
            f"{'BOC set':>9s}"
        )
        for k, unit in UNITS.items():
            if k not in FIG[c]["DYSN"]:
                continue
            a, b = res[("shipped", c)][k], res[("DYSN BOC set", c)][k]
            print(
                f"    {k:12s} {FIG[c]['DYSN'][k]:+9.2f} {FIG[c]['RELAP5'][k]:+11.2f} {a:+9.2f} "
                f"{b:+9.2f}   {unit}"
            )
    r3 = res[("DYSN BOC set", "feedwater -10 K")]
    print(
        f"  their text [P]: subcooled 3.15 -> 3.44 m (+0.29) and two-phase +~1 m on the -10 K "
        f"ramp; smrsim BOC set L1 {r3['L1'][0]:.2f} -> {r3['L1'][1]:.2f} m "
        f"({r3['L1'][1] - r3['L1'][0]:+.2f}), L2 {r3['L2'][1] - r3['L2'][0]:+.2f} m"
    )
    print(
        "\nbuoyancy check (D40), rest -> 1500 s: the IAPWS head rho(T_DR) - rho(T_HL) against the "
        f"flow law's driving term (buoyancy_head {SETS['shipped'].core.buoyancy_head!r}, "
        f"buoyancy_dT {SETS['shipped'].core.buoyancy_dT!r}); flow change next to DYSN / "
        "RELAP5 [F]"
    )
    print(
        f"  {'run':34s} {'dT_avg [K]':>10s} {'IAPWS head':>18s} {'model head':>18s} "
        f"{'head gap':>9s} {'flow':>7s} {'DYSN':>7s} {'RELAP5':>7s}"
    )
    for (s, c), r in ((k, v) for k, v in res.items() if k != "elapsed"):
        (i0, i1), (m0, m1) = r["head_iapws"], r["head_model"]
        di, dm = (i1 / i0 - 1) * 100, (m1 / m0 - 1) * 100
        flow = r["dmC_1500"] / r["m_C0"] * 100
        fd, fr = (FIG[c][code]["dmC_1500"] / M_C_DY[code] * 100 for code in ("DYSN", "RELAP5"))
        print(
            f"  {s + ', ' + c:34s} {r['dT_avg_1500']:+10.2f} {i0:7.2f} -> {i1:6.2f} "
            f"{m0:6.2f} -> {m1:6.2f}   {dm - di:+7.1f}% {flow:+6.2f}% {fd:+6.2f}% {fr:+6.2f}%"
        )
    print(
        "  head gap = the model's head change minus the IAPWS head change [%-points]: the "
        "spurious buoyancy a loop-level shift gives the constant-beta_t form (~0 for live_rho)"
    )
    print(f"\nelapsed {res['elapsed']:.0f} s")
    # figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    cols = (  # (trace, time base, column title, the read keys at their times)
        (
            "dP",
            "t",
            "power P - P0 [MW]",
            (("dP_500", 500.0), ("dP_1500", 1500.0), ("dP_2500", 2500.0)),
        ),
        (
            "dT_HL",
            "t",
            "T_HL (solid) / T_DR (dashed) [K]; open markers: inlet",
            (("dTout", 1500.0),),
        ),
        ("dT_So", "ts", "steam temperature T_So - T_So,0 [K]", (("dTso", 1500.0),)),
        (
            "dm_C",
            "ts",
            "primary flow m_C - m_C0 [kg/s]",
            (("dmC_500", 500.0), ("dmC_1500", 1500.0)),
        ),
    )
    styles = {"shipped": dict(color="C0"), "DYSN BOC set": dict(color="C1")}
    marks = {"DYSN": dict(marker="o", color="k"), "RELAP5": dict(marker="s", color="C3")}
    for row, c in enumerate(CASES):
        for col, (key, tkey, title, reads) in enumerate(cols):
            ax = axes[row, col]
            for s in SETS:
                r = res[(s, c)]
                lab = "smrsim, shipped MTC" if s == "shipped" else "smrsim, their BOC set (MTC 0)"
                ax.plot(r[tkey], r[key], label=lab, **styles[s])
                if key == "dT_HL":
                    ax.plot(r["t"], r["dT_DR"], ls="--", lw=1, **styles[s])
            for code, mk in marks.items():
                pts = [(tt, FIG[c][code][k]) for k, tt in reads if k in FIG[c][code]]
                if pts:
                    ax.plot(*zip(*pts), ls="none", ms=7, label=f"{code} [F]", **mk)
            if key == "dT_HL":  # the core-inlet readings on the dashed lines
                for code, mk in marks.items():
                    ax.plot(1500.0, FIG[c][code]["dTin"], ls="none", ms=7, mfc="none", **mk)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(title, fontsize=10)
            if row == 2:
                ax.set_xlabel("t [s]")
        axes[row, 0].set_ylabel(f"({row + 1}) {c}\n[MW]")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(
        "Fakhraei et al. 2024 (DYSN, RELAP5) natural-response ramps on PLANT_DCA2020 in their "
        "assignment -- paper-1 Part 3"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    png = os.path.join(os.path.dirname(__file__), "validate_plant_dca_dysn.png")
    fig.savefig(png, dpi=100)
    print("wrote", png)


if __name__ == "__main__":
    main()
