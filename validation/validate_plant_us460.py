"""PLANT_US460 (step 5b): re-run the calibration fits at the US460 point (with the
f-consistency check against the DCA fit), compare the coupled steady state with the FSAR
Rev. 2 design point, walk the Table 5.1-2 flow ladder on the constant-T_avg program, report
the eigenstructure, and run the +12 % steam-flow step (App. D.4, 15.1.3): a monotone rise
to a plateau, whose 90 % rise time is reported NEXT TO the FSAR's 49 s time-to-peak as a
labelled qualitative number (NRELAP5 with conservative biases from 95 % power is not a data
point, and the model has no peak to time -- review 2026-09-02 R3 / W3). Sources:
reference/nuscale_design_data/DESIGN_DATA_SURVEY_2026-08-27.md Sec. 2, App. C.

Sections of compute():
  1. Fits: fit_conductances from SG_US460_UNFITTED (f_US460 vs f_DCA = the 5b falsifiable
     consistency check, proposal Sec. 5.4), fit_loop_resistance / fit_flow_law_exponent
     from CORE_US460, against the frozen preset literals.
  2. Coupled steady state at 250 MW vs the FSAR pair and the SG temperature profile
     (plot-only terminal mode since W4, 2026-09-02, as the DCA figure).
  3. Flow ladder (20/50/75/100 % -> 407.6/564.8/654.5/726.8 kg/s): flow law alone and the
     coupled plant on the T_avg = 282.22 C program. Finding: p_S RISES at part load on
     this design (the DCA slides down) and 20 % has no three-region solution (reported
     here, not asserted: user decision 2026-09-03). 3c, H1: the coupled plant on the
     PLANT's program (steady_state_on_program: the printed p_S(P) line, T_fw(P) the
     Stodola estimate [A], m_S solved) at 50 / 75 / 100 % with the frozen conductances
     and with the correlation branch at the fitted f; approach T_hot - T_So per row
     against the Fig. 5.4-16 DWO boundary. Finding: the frozen conductances leave the
     50 % row in Region 1 (approach 1.3 K vs 3.7), the correlation branch puts it in
     Region 2 (8.7 K).
     3d, H-R3: the Table 5.1-2 minimum / maximum design-flow rows at 100 % (R_p scaled,
     b and m0 kept) with T_avg held and with T_hot held, next to the printed rows
     (report only; RCS note F4: the US460 rows hold T_avg).
  4. Jacobian eigenvalues.  5. The +12 % steam-flow step, 300 s, uncontrolled: settled
     power rise and 90 % rise time (no overshoot exists).
  6. Static power coefficient d rho_fb / dP at fixed T_Ci, REPORTED against FSAR Rev. 2
     Fig. 4.3-17 (-25 .. -40 pcm/% at 100 %): with alpha_C on Fig. 4.3-15's MTC envelope
     midpoint (H2-alpha, 2026-09-02, D33) the model sits at the band's most-negative edge;
     the sensitivity pair ALPHA_C_US460_BAND and the Ch. 15 value ALPHA_C_US460_CH15 beside
     it (docs/notes/fsar_core/ Sec. 3.4 / 5.2 for the split the band hides).
  7. Loop-law cross-design check (W2, review R2): each preset's flow law (R_p, b, m0) at the
     other preset's point, the analog of the f_US460 / f_DCA ratio.
`main()` prints everything and writes validate_plant_us460.png.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.optimize import brentq

from smrsim import (
    CORE_DCA2020,
    CORE_US460,
    M_S_DCA2020,
    M_S_US460,
    PLANT_US460,
    SG_DCA2020_UNFITTED,
    SG_US460,
    SG_US460_FROZEN,
    SG_US460_UNFITTED,
    Plant,
    ReactorCore,
    SGDomainError,
    props,
)
from smrsim import units as U
from smrsim.calibrate import (
    SGOperatingPoint,
    fit_conductances,
    fit_flow_law_exponent,
    fit_loop_resistance,
)
from smrsim.core import ALPHA_C_US460_BAND, ALPHA_C_US460_CH15
from smrsim.design_points import DCA2020, US460

DP = US460  # the design-point record (audit C3): FSAR Rev. 2 Tables 5.1-1 / 5.1-2 / 10.1-2
P_P = DP.p_P
T_HOT, T_COLD, T_AVG = DP.T_hot, DP.T_cold, DP.T_avg
FSAR_POINT = {
    "T_hot [C]": T_HOT,
    "T_cold [C]": T_COLD,
    "T_avg [C]": T_AVG,
    "m_P [kg/s]": DP.m_P,
    "T_So [C]": DP.T_So,
    "superheat [K]": 44.8,
    "Q_SG [MW]": DP.P / 1e6,
    "p_S [MPa]": DP.p_S / 1e6,
    "P_gross [MWe]": DP.P_gross / 1e6,
}
LADDER = tuple((row.frac, row.m_P) for row in DP.ladder)


def _core_ladder(core: ReactorCore):
    rows = []
    for f, m_fsar in LADDER:
        P = f * 250e6

        def err(T_Ci, P=P):
            x, _ = core.steady_state(P=P, T_Ci=T_Ci, p_P=P_P)
            return 0.5 * (T_Ci + x[4]) - T_AVG

        T_Ci = brentq(err, 200.0, T_AVG - 0.05)
        x, _ = core.steady_state(P=P, T_Ci=T_Ci, p_P=P_P)
        m = core.flow(x[3], x[4], T_Ci, P_P)
        rows.append(dict(f=f, m_fsar=m_fsar, m=m, dev=m / m_fsar - 1.0, T_cold=T_Ci, T_hot=x[4]))
    return rows


def _coupled_ladder(plant: Plant):
    rows = []
    for f, m_fsar in LADDER:
        try:
            x0, u0, pl = plant.steady_state_at_tavg(f * 250e6, f * M_S_US460, T_AVG)
        except (RuntimeError, SGDomainError, ValueError) as e:
            rows.append(dict(f=f, m_fsar=m_fsar, error=str(e).splitlines()[0]))
            continue
        o = pl.outputs(x0, u0)
        rows.append(
            dict(
                f=f,
                m_fsar=m_fsar,
                m=o["m_C"],
                dev=o["m_C"] / m_fsar - 1.0,
                T_cold=x0[6],
                T_hot=x0[5],
                p_S=x0[9],
                T_So=o["T_So"],
                superheat=o["superheat"],
                L3=o["L3"],
            )
        )
    return rows


def _program_ladder(plant: Plant, dp, rows=(0.50, 0.75, 1.00)):
    """H1: rows on the PLANT's program (p_S(P), T_fw(P) given, m_S solved) with the approach
    T_hot - T_So against the US460 Fig. 5.4-16 boundary (nan for the DCA: no rule)."""
    out = []
    for f in rows:
        p_S, T_fw = dp.p_S_program(f), dp.T_fw_program(f)
        try:
            x0, u0, pl = plant.steady_state_on_program(f * dp.P, p_S, dp.T_avg, T_fw)
        except (RuntimeError, SGDomainError, ValueError) as e:
            out.append(dict(f=f, p_S=p_S, T_fw=T_fw, error=str(e).splitlines()[0]))
            continue
        o = pl.outputs(x0, u0)
        out.append(
            dict(
                f=f,
                p_S=p_S,
                T_fw=T_fw,
                T_sat=props.T_sat(p_S) - 273.15,
                m_S=o["m_So"],
                m=o["m_C"],
                m_fsar=dp.ladder_row(f).m_P,
                T_hot=x0[5],
                T_hot_fsar=dp.ladder_row(f).T_hot,
                T_So=o["T_So"],
                superheat=o["superheat"],
                approach=x0[5] - o["T_So"],
                approach_min=dp.envelope.min_approach(o["m_Si"], T_fw),
                L3=o["L3"],
            )
        )
    return out


def _print_program_rows(rows, label):
    print(f"   {label}")
    for row in rows:
        if "error" in row:
            print(f"   {row['f'] * 100:5.0f} %  no solution: {row['error'][:80]}")
            continue
        am = row["approach_min"]
        region = "" if np.isnan(am) else (" Region 2" if row["approach"] >= am else " REGION 1")
        print(
            f"   {row['f'] * 100:5.0f} %  p_S {row['p_S'] / 1e6:.3f} MPa "
            f"({row['p_S'] / U.PSI_TO_PA:.0f} "
            f"psia)  T_fw {row['T_fw']:.1f} C  m_S {row['m_S']:.2f} kg/s  m_C {row['m']:.1f} "
            f"(FSAR {row['m_fsar']:.1f})  T_hot {row['T_hot']:.2f} (FSAR {row['T_hot_fsar']:.2f})  "
            f"T_So {row['T_So']:.2f} C  superheat {row['superheat']:.1f} K  approach "
            f"{row['approach']:.2f} K (min {am:.2f}){region}  L3 {row['L3']:.2f} m"
        )


def _program_panel(ax, r, title):
    """SG part-load state: T_hot, T_sat(p_S) and T_So on the two programs and closures; the
    DWO boundary T_hot - dT_app,min where the design carries one."""
    ok = [row for row in r["ladder_coupled"] if "error" not in row]
    ax.plot([row["f"] * 100 for row in ok], [row["T_hot"] for row in ok], "k.-", label="T_hot")
    ax.plot(
        [row["f"] * 100 for row in ok],
        [row["T_So"] for row in ok],
        "bs--",
        mfc="none",
        label="T_So, 2016 program (m_S ~ P, p_S free)",
    )
    for key, style, lab in (
        ("program_const", "ro-", "T_So, plant program, frozen UA"),
        ("program_corr", "m^-", "T_So, plant program, correlation UA"),
    ):
        rows = [row for row in r[key] if "error" not in row]
        ax.plot([row["f"] * 100 for row in rows], [row["T_So"] for row in rows], style, label=lab)
    rows = [row for row in r["program_const"] if "error" not in row]
    ax.plot(
        [row["f"] * 100 for row in rows],
        [row["T_sat"] for row in rows],
        "g:",
        label="T_sat(p_S program) = 0 K superheat",
    )
    if not np.isnan(rows[0]["approach_min"]):
        ax.plot(
            [row["f"] * 100 for row in rows],
            [row["T_hot"] - row["approach_min"] for row in rows],
            "k--",
            lw=0.8,
            label="DWO boundary T_hot - dT_app,min (Fig. 5.4-16)",
        )
    ax.set_xlabel("reactor power [%]")
    ax.set_ylabel("temperature [C]")
    ax.set_title(title)
    ax.legend(fontsize=7)


def _design_flow_rows(pp, dp):
    """H-R3 (FSAR RCS note Sec. 2.2 / F4, report only): Table 5.1-2's minimum / maximum
    design-flow rows at rated power. R_p is scaled by k (R_p_b and R_p_m0 kept) until the
    100 % flow on the T_avg program equals the row's flow; the coupled steady state is then
    solved on the plant's program twice -- T_avg held at the best-estimate value (what the
    US460 rows show) and T_hot held at the best-estimate value (what the DCA rows show) --
    and both are printed next to the printed row. Frozen conductances; report only (the
    flow-law formulation settled at step 5e, D35 resolved)."""
    out = []
    P, p_S, T_fw = dp.P, dp.p_S_program(1.0), dp.T_fw_program(1.0)
    for name, row in (("min", dp.ladder_min), ("max", dp.ladder_max)):
        k = brentq(
            lambda k, m=row.m_P: (
                Plant(pp.with_(core=pp.core.with_(R_p=k * pp.core.R_p))).primary_at_tavg(
                    P, dp.T_avg
                )[3]
                - m
            ),
            0.3,
            3.0,
            xtol=1e-10,
        )
        pl = Plant(pp.with_(core=pp.core.with_(R_p=k * pp.core.R_p)))
        rec = dict(name=name, row=row, k=k)
        for rule in ("T_avg", "T_hot"):
            try:
                if rule == "T_avg":
                    T_avg = dp.T_avg
                else:  # the T_avg at which the primary's riser temperature is the BE T_hot
                    T_avg = brentq(
                        lambda T, pl=pl: pl.primary_at_tavg(P, T)[1] - dp.T_hot,
                        dp.T_avg - 20.0,
                        dp.T_avg + 20.0,
                        xtol=1e-9,
                    )
                x0, u0, ps = pl.steady_state_on_program(P, p_S, T_avg, T_fw)
            except (RuntimeError, SGDomainError, ValueError) as e:
                rec[rule] = dict(error=str(e).splitlines()[0])
                continue
            o = ps.outputs(x0, u0)
            rec[rule] = dict(
                T_avg=0.5 * (x0[5] + x0[6]),
                T_hot=x0[5],
                T_cold=x0[6],
                m=o["m_C"],
                T_So=o["T_So"],
                superheat=o["superheat"],
                approach=x0[5] - o["T_So"],
                L3=o["L3"],
            )
        out.append(rec)
    return out


def _print_design_flow_rows(rows, dp):
    F = U.C_to_F
    print(
        "   row   m kg/s (k on R_p) | rule       T_avg / T_hot / T_cold C (F)              "
        "T_So C  superheat K  approach K  L3 m | Table 5.1-2 T_avg / T_hot / T_cold F"
    )
    for r in rows:
        row = r["row"]
        tab = f"{F(0.5 * (row.T_hot + row.T_cold)):.1f} / {F(row.T_hot):.1f} / {F(row.T_cold):.1f}"
        for rule in ("T_avg", "T_hot"):
            s = r[rule]
            head = f"   {r['name']:>3}   {row.m_P:6.1f} ({r['k']:.4f})   | {rule + ' held':<10} "
            if "error" in s:
                print(head + f"no solution: {s['error'][:60]}")
                continue
            print(
                head + f"{s['T_avg']:6.2f} / {s['T_hot']:6.2f} / {s['T_cold']:6.2f} "
                f"({F(s['T_avg']):.1f} / {F(s['T_hot']):.1f} / {F(s['T_cold']):.1f})  "
                f"{s['T_So']:6.2f}  {s['superheat']:6.1f}  {s['approach']:6.2f}  {s['L3']:5.2f} "
                f"| {tab}"
            )


def sg_profile(plant=None, x0=None, u0=None):
    """The SG axial temperature profile at the 100 % point (z, T_p, T_m, T_s), plot-only
    terminal mode (paper-1 figure 4)."""
    if plant is None:
        x0, u0, plant = Plant(PLANT_US460).steady_state()
    return plant.sg.temperature_profile(
        x0[plant.I_SG], plant.evaluate(x0, u0).u_sg, mode="terminal"
    )


def compute():
    r = {}
    # 1. fits (US460) + the DCA f for the consistency ratio
    point = SGOperatingPoint(
        m_S=M_S_US460,
        T_Si=DP.T_fw,
        T_Pi=T_HOT,
        m_P=DP.m_P,
        p_S=DP.p_S,
        T_So=DP.T_So,
        T_Po=T_COLD,
    )
    cf = fit_conductances(SG_US460_UNFITTED, point)
    cf_dca = fit_conductances(
        SG_DCA2020_UNFITTED,
        SGOperatingPoint(
            m_S=M_S_DCA2020,
            T_Si=DCA2020.T_fw,
            T_Pi=DCA2020.T_hot,
            m_P=DCA2020.m_P,
            p_S=DCA2020.p_S,
            T_So=DCA2020.T_So,
        ),
    )
    lf = fit_loop_resistance(CORE_US460, DP.P, T_COLD, DP.m_P, P_P)
    ff = fit_flow_law_exponent(
        CORE_US460, DP.P, T_COLD, DP.m_P, 0.5 * DP.P, DP.ladder_row(0.5).m_P, T_AVG, P_P
    )
    r["fit"] = dict(
        f=cf.f,
        f_dca=cf_dca.f,
        f_ratio=cf.f / cf_dca.f,
        b=ff.b,
        b_preset=CORE_US460.R_p_b,
        UA_rel_dev=max(
            max(abs(a / b - 1) for a, b in zip(cf.UA_i, SG_US460_FROZEN.UA_i)),
            max(abs(a / b - 1) for a, b in zip(cf.UA_o, SG_US460_FROZEN.UA_o)),
        ),
        T_Po=cf.T_Po,
        T_Po_residual=cf.T_Po_residual,
        Q=cf.Q,
        L=(cf.x[0], cf.x[1], SG_US460.L - cf.x[0] - cf.x[1]),
        R_p=lf.R_p,
        R_p_preset=CORE_US460.R_p,
        m_S_250MW=M_S_US460,
        m_S_cited=102.568,  # 814,046 lb/h, Table 10.1-2
    )
    # 2. coupled steady state
    x0, u0, plant = Plant(PLANT_US460).steady_state()
    o = plant.outputs(x0, u0)
    r["point"] = dict(
        model={
            "T_hot [C]": x0[5],
            "T_cold [C]": x0[6],
            "T_avg [C]": 0.5 * (x0[5] + x0[6]),
            "m_P [kg/s]": o["m_C"],
            "T_So [C]": o["T_So"],
            "superheat [K]": o["superheat"],
            "Q_SG [MW]": o["Q_SG"] / 1e6,
            "p_S [MPa]": x0[9] / 1e6,
            "P_gross [MWe]": o["P_m"] / 1e6,
        },
        fsar=FSAR_POINT,
        x0=x0,
        u0=u0,
    )
    r["profile"] = sg_profile(plant, x0, u0)
    r["lags"] = (o["tau_HL"], o["tau_DR"])
    # H6: the EOC fouled variant of the same plant at rated power
    fouled = Plant(PLANT_US460.with_(sg=SG_US460.with_(fouling="eoc")))
    xe, ue, pe = fouled.steady_state()  # fixed steam conditions: the primary runs hotter
    oe = pe.outputs(xe, ue)
    args = (DP.P, DP.p_S, DP.T_avg, DP.T_fw)
    xp, up, pp_ = fouled.steady_state_on_program(*args)  # T_avg held: the steam side absorbs it
    xq, uq, pq = Plant(PLANT_US460).steady_state_on_program(*args)
    op, oq = pp_.outputs(xp, up), pq.outputs(xq, uq)
    r["eoc"] = dict(
        T_avg=oe["T_avg"],
        T_So=op["T_So"],
        dT_So=op["T_So"] - oq["T_So"],
        superheat=op["superheat"],
        dm=op["m_So"] / oq["m_So"] - 1.0,
        L3=op["L3"],
        L3_clean=oq["L3"],
    )
    r["max_dx"] = float(np.max(np.abs(plant.rhs(0.0, x0, u0)) / np.maximum(np.abs(x0), 1.0)))
    # 3. ladders
    r["ladder_core"] = _core_ladder(plant.core)
    r["ladder_coupled"] = _coupled_ladder(Plant(PLANT_US460))
    # 3c. H1: the plant's program, the frozen conductances (the legacy switch value,
    # SG_US460_FROZEN) and the correlation branch at the fitted f (the shipping preset
    # since the step-6 gate Q7, 2026-09-03)
    frozen = PLANT_US460.with_(sg=SG_US460_FROZEN)
    r["program_const"] = _program_ladder(Plant(frozen), DP)
    assert PLANT_US460.sg.htc == "correlation"
    # the fit re-done at run time against the stored literal, equal to 1e-12: another
    # platform's scipy differs in the last bit (review 2026-11-06 R3, hand-off H-1)
    assert all(abs(s - cf.f) <= 1e-12 * cf.f for s in PLANT_US460.sg.htc_scale)
    r["program_corr"] = _program_ladder(Plant(PLANT_US460), DP)
    # 3d. H-R3: Table 5.1-2 min / max design-flow rows, T_avg held vs T_hot held
    r["design_flow"] = _design_flow_rows(PLANT_US460, DP)
    # 4. eigenvalues
    r["eig"] = np.sort_complex(np.linalg.eigvals(plant.jacobian(x0, u0)))
    # 5. +12 % steam-flow step (App. D.4 15.1.3), uncontrolled, 300 s: a monotone rise to
    # a plateau, no overshoot to time (review 2026-09-02 R3 / W3) -> 90 % rise time
    u_step = np.array(u0, float)
    u_step[2] *= 1.12
    t, X = plant.simulate(x0, lambda t: u_step, t_end=300.0, dt_out=0.1)
    dP = X[:, 0] / X[0, 0] - 1.0
    i90 = int(np.argmax(dP >= 0.9 * dP[-1]))
    r["step"] = dict(
        t=t,
        P=X[:, 0],
        dP_end=float(dP[-1]),
        dP_max=float(dP.max()),
        dP_min=float(dP.min()),
        t_min=float(t[int(np.argmin(dP))]),
        t90=float(t[i90]),
    )

    # 6. static power coefficient at fixed T_Ci (core steady states 1 % apart), as the DCA
    # script's Sec. 5, against FSAR Rev. 2 Fig. 4.3-17 (W1, 2026-09-02)
    def power_coeff(cp):
        c = ReactorCore(cp)
        T_Ci, p = x0[6], x0[17]
        xa, _ = c.steady_state(P=250e6, T_Ci=T_Ci, p_P=p)
        xb, _ = c.steady_state(P=247.5e6, T_Ci=T_Ci, p_P=p)
        return (c.reactivity(xa, (0.0, T_Ci, p)) - c.reactivity(xb, (0.0, T_Ci, p))) * 1e5

    r["power_coeff"] = dict(
        preset=power_coeff(CORE_US460),
        fuel=power_coeff(CORE_US460.with_(alpha_C=0.0)),
        band=tuple(power_coeff(CORE_US460.with_(alpha_C=a)) for a in ALPHA_C_US460_BAND),
        ch15=power_coeff(CORE_US460.with_(alpha_C=ALPHA_C_US460_CH15)),
        w1=power_coeff(CORE_US460.with_(alpha_C=-5.94e-4)),
        legacy_5b=power_coeff(CORE_US460.with_(alpha_C=-1.152e-3)),
    )

    # 7. loop-law cross-design check (review 2026-09-02 R2, W2): each preset's flow law at
    # the other preset's point, the analog of the f_US460 / f_DCA ratio of Sec. 1
    def flow_with(cp_point, cp_law, P0):
        cp = cp_point.with_(R_p=cp_law.R_p, R_p_b=cp_law.R_p_b, R_p_m0=cp_law.R_p_m0)
        c = ReactorCore(cp)
        x, _ = c.steady_state(P=P0, T_Ci=cp.T_Ci0, p_P=cp.p_P0)
        return c.flow(x[3], x[4], cp.T_Ci0, cp.p_P0)

    r["loop_law_cross"] = dict(
        us460_point_dca_law=flow_with(CORE_US460, CORE_DCA2020, 250e6),  # vs 726.8
        dca_point_us460_law=flow_with(CORE_DCA2020, CORE_US460, 160e6),  # vs 587.0
        R_p_ratio=CORE_US460.R_p / CORE_DCA2020.R_p,
        b=(CORE_DCA2020.R_p_b, CORE_US460.R_p_b),
    )
    return r


def main():
    r = compute()
    f = r["fit"]
    print("1. Fits at the US460 design point (re-run) vs the preset literals")
    print(
        f"   f = {f['f']:.6f}; f_DCA = {f['f_dca']:.6f}; RATIO {f['f_ratio']:.4f} "
        "(the 5b consistency check, proposal Sec. 5.4: the shape carries within 1 %)"
    )
    print(
        f"   max UA rel. dev. from preset {f['UA_rel_dev']:.1e}; "
        f"T_Po {f['T_Po']:.3f} C (cited {T_COLD:.3f}, residual {f['T_Po_residual']:+.3f} K, "
        "reported not fitted -- the Rev. 2 pair carries 99.2 % of rated)"
    )
    print(
        f"   Q {f['Q'] / 1e6:.3f} MW; L1/L2/L3 = {f['L'][0]:.3f}/{f['L'][1]:.3f}/{f['L'][2]:.3f} m"
    )
    print(
        f"   R_p = {f['R_p']:.9e} (preset {f['R_p_preset']:.9e}); "
        f"b = {f['b']:.6f} (preset {f['b_preset']:.6f}); steam flow {f['m_S_250MW']:.3f} "
        f"kg/s (250 MW balance) vs cited {f['m_S_cited']} "
        f"({(f['m_S_250MW'] / f['m_S_cited'] - 1) * 100:+.2f} %)"
    )
    print("\n2. Coupled steady state at 250 MW vs FSAR Rev. 2")
    for k, v in r["point"]["model"].items():
        print(
            f"   {k:16s} model {v:10.3f}   FSAR {r['point']['fsar'][k]:10.3f}   "
            f"delta {v - r['point']['fsar'][k]:+8.3f}"
        )
    print(
        f"   tau_HL {r['lags'][0]:.2f} s, tau_DR {r['lags'][1]:.2f} s; "
        f"max |dx|/scale {r['max_dx']:.1e}"
    )
    e = r["eoc"]
    print(
        f"   H6 EOC fouling (Table 5.4-2, 1e-4 hr-ft2-F/BTU on the inner surface): at fixed "
        f"steam conditions T_avg {e['T_avg']:.2f} C "
        f"(clean {r['point']['model']['T_avg [C]']:.2f}); "
        f"on the plant's program at 100 % T_So {e['T_So']:.2f} C ({e['dT_So']:+.2f} K), superheat "
        f"{e['superheat']:.1f} K, feedwater {e['dm'] * 100:+.2f} %, L3 {e['L3']:.2f} m "
        f"(clean {e['L3_clean']:.2f})"
    )
    print("\n3a. Flow ladder, flow law alone at constant T_avg (Table 5.1-2)")
    for row in r["ladder_core"]:
        print(
            f"   {row['f'] * 100:5.0f} %  model {row['m']:7.1f}  FSAR {row['m_fsar']:7.1f}  "
            f"{row['dev'] * 100:+5.1f} %   T_cold/T_hot {row['T_cold']:.1f}/{row['T_hot']:.1f} C"
        )
    print("3b. Coupled plant on the constant-T_avg program, steam flow ~ power")
    for row in r["ladder_coupled"]:
        if "error" in row:
            print(f"   {row['f'] * 100:5.0f} %  no three-region solution: {row['error'][:70]}")
            continue
        print(
            f"   {row['f'] * 100:5.0f} %  model {row['m']:7.1f}  FSAR {row['m_fsar']:7.1f}  "
            f"{row['dev'] * 100:+5.1f} %   p_S {row['p_S'] / 1e6:.3f} MPa  "
            f"T_So {row['T_So']:.1f} C  superheat {row['superheat']:.1f} K  "
            f"T_hot - T_So {row['T_hot'] - row['T_So']:.2f} K  L3 {row['L3']:.2f} m"
        )
    print("   NOTE: p_S RISES at part load on this design (DCA: slides down, STATUS_LOG)")
    print(
        "3c. H1: coupled plant on the PLANT's program -- p_S(P) the printed Ch. 15 line "
        "(850 -> 475 psia), T_fw(P) [A: Stodola on the Ch. 10 extraction pressure], m_S solved"
    )
    _print_program_rows(
        r["program_const"], "frozen 100 % conductances (SG_US460_FROZEN, legacy value):"
    )
    _print_program_rows(
        r["program_corr"],
        "correlation branch at the fitted f (the shipping preset, step-6 gate Q7):",
    )
    print(
        "   approach minimum = Fig. 5.4-16 at the row's feedwater gpm/SG; Region 2 = no DWO "
        "accrual. FINDING: frozen conductances leave the 50 % row in Region 1, the correlation "
        "branch does not (STATUS_LOG 2026-09-03, H1)"
    )
    print(
        "3d. H-R3: Table 5.1-2 minimum / maximum design-flow rows at 100 % -- R_p scaled by k "
        "(b, m0 kept) to the row's flow, coupled steady state on the plant's program with "
        "T_avg held (the US460 rows' rule) and with T_hot held (the DCA rows' rule); frozen "
        "conductances, REPORT ONLY (RCS note F4; the loop law settled at step 5e, D35)"
    )
    _print_design_flow_rows(r["design_flow"], DP)
    print("   Table 5.1-2 prints the T_avg held, T_hot moves rows for this design")
    ev = r["eig"]
    print(
        "\n4. Eigenvalues: zeros",
        int(np.sum(np.abs(ev) < 1e-6)),
        f"; fastest {ev.real.min():.1f} 1/s; "
        f"slowest non-zero {max(ev.real[np.abs(ev) > 1e-6]):.4f} 1/s",
    )
    s = r["step"]
    print(
        f"\n5. +12 % steam-flow step (15.1.3), uncontrolled: monotone rise to "
        f"+{s['dP_end'] * 100:.2f} % power (max +{s['dP_max'] * 100:.2f} %: no overshoot), "
        f"90 % rise time {s['t90']:.1f} s; early dip {s['dP_min'] * 100:+.2f} % at "
        f"{s['t_min']:.1f} s (step 5d: the cascade's fast interface transient, D31).  "
        "QUALITATIVE comparison: FSAR Table 15.1-8 peak "
        "at 49 s (NRELAP5, conservative biases, from 95 % power; trip excluded) -- same "
        "tens-of-seconds class, no pass band; the FSAR number is a time-to-peak, the model "
        "has no peak (review 2026-09-02 R3 / W3)."
    )
    pc = r["power_coeff"]
    print(
        f"\n6. Static power coefficient (fixed T_Ci) {pc['preset']:.1f} pcm/% = fuel "
        f"{pc['fuel']:.1f} + coolant {pc['preset'] - pc['fuel']:.1f}, REPORTED against FSAR "
        "Rev. 2 Fig. 4.3-17 at 100 % (-25 .. -40; the FSAR-implied split is D -23.5 / w 0.14 "
        "K/% vs the model's -15.2 / 0.29: the band hides two cancelling errors, core note "
        f"Sec. 3.4). alpha_C = Fig. 4.3-15 envelope midpoint {CORE_US460.alpha_C:.3e} /K "
        f"(H2-alpha); MTC envelope edges {ALPHA_C_US460_BAND} -> {pc['band'][0]:.1f} / "
        f"{pc['band'][1]:.1f} pcm/%; Ch. 15 value {ALPHA_C_US460_CH15:.3e} -> {pc['ch15']:.1f}; "
        f"W1's -5.94e-4 gave {pc['w1']:.1f}, the 5b -1.152e-3 gave {pc['legacy_5b']:.1f} (D33)"
    )
    lc = r["loop_law_cross"]
    d_us = (lc["us460_point_dca_law"] / 726.8 - 1) * 100
    d_dca = (lc["dca_point_us460_law"] / 587.0 - 1) * 100
    print()
    print(
        f"7. Loop-law cross-design check (review R2, W2): DCA law at the US460 point "
        f"{lc['us460_point_dca_law']:.1f} vs 726.8 kg/s ({d_us:+.1f} %); US460 law at the "
        f"DCA point {lc['dca_point_us460_law']:.1f} vs 587.0 ({d_dca:+.1f} %); R_p ratio "
        f"US460/DCA {lc['R_p_ratio']:.3f}; b {lc['b'][0]:.4f} (DCA) / {lc['b'][1]:.4f} "
        "(US460) for the same carried riser geometry and dL. The SG correlation shape "
        "transfers within 1 % (Sec. 1), the loop law within 6 %: two fits, not one law "
        "with two operating points (paper 1 must say so)."
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
    z, T_p, T_m, T_s = r["profile"]
    ax[0].plot(z, T_p, "r.-", label="primary")
    ax[0].plot(z, T_m, "k.-", label="tube metal")
    ax[0].plot(z, T_s, "b.-", label="secondary")
    ax[0].axhline(FSAR_POINT["T_So [C]"], color="b", ls=":", lw=0.8, label="FSAR T_So")
    ax[0].set_xlabel("tube position [m]")
    ax[0].set_ylabel("temperature [C]")
    ax[0].set_title("PLANT_US460 SG profile at 250 MW (terminal mode)")
    ax[0].legend(fontsize=8)
    fr = [row["f"] * 100 for row in r["ladder_core"]]
    ax[1].plot(fr, [row["m_fsar"] for row in r["ladder_core"]], "ks", label="FSAR Table 5.1-2")
    ax[1].plot(fr, [row["m"] for row in r["ladder_core"]], "r.-", label="flow law, const. T_avg")
    ok = [row for row in r["ladder_coupled"] if "error" not in row]
    ax[1].plot(
        [row["f"] * 100 for row in ok],
        [row["m"] for row in ok],
        "bo",
        mfc="none",
        label="coupled plant, T_avg program",
    )
    ax[1].set_xlabel("reactor power [%]")
    ax[1].set_ylabel("primary flow [kg/s]")
    ax[1].set_title("Flow ladder (R_p fit at 100 %, b at 50 %)")
    ax[1].legend(fontsize=8)
    s = r["step"]
    ax[2].plot(s["t"], s["P"] / 1e6, "r-")
    ax[2].axvline(s["t90"], color="r", ls=":", lw=0.8, label=f"model 90 % rise {s['t90']:.0f} s")
    ax[2].axvline(49.0, color="k", ls="--", lw=0.8, label="FSAR peak 49 s (qualitative)")
    ax[2].set_xlabel("time [s]")
    ax[2].set_ylabel("reactor power [MW]")
    ax[2].set_title("+12 % steam-flow step, uncontrolled")
    ax[2].legend(fontsize=8)
    _program_panel(ax[3], r, "SG part load: 2016 program vs the plant's program (H1)")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_plant_us460.png")
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
