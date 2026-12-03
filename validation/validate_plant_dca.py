"""PLANT_DCA2020 (step 5a): re-run the two calibration fits, compare the coupled steady state
with the FSAR Rev. 5 design point, walk the Table 5.1-2 flow ladder on the constant-T_avg
program, and report the eigenstructure, the static power coefficient (FSAR Fig. 4.3-16) and
the turbine point. Sources: reference/nuscale_design_data/DESIGN_DATA_SURVEY_2026-08-27.md.

Sections of compute():
  1. Fits: smrsim.calibrate.fit_conductances from SG_DCA2020_UNFITTED and fit_loop_resistance
     from CORE_DCA2020 at the design point, against the literals frozen in the presets.
  2. Coupled steady state at 160 MW vs the FSAR (T_hot, T_cold, T_avg, m_P, T_So, superheat,
     Q_SG) and the SG axial temperature profile (Fig. 4.13 style), drawn in the plot-only
     terminal mode (W4, 2026-09-02; the lump-mode picture with the D31 artifact is
     validation/sg_profile_modes_dca.png).
  3. Flow ladder, Table 5.1-2 (15 / 50 / 75 / 100 % -> 280.2 / 443.7 / 521.6 / 587.0 kg/s):
     (a) the flow law alone at constant T_avg (core steady states), (b) the coupled plant on
     the constant-T_avg program with steam flow proportional to power (steady_state_at_tavg;
     rows are reported as out of domain if no three-region solution exists there -- the
     15 % absence is reported here, not asserted, user decision 2026-09-03), (c) H1: the
     coupled plant on the PLANT's program (steady_state_on_program: p_S(P) = the US460 line
     x 500/475 [A], T_fw(P) the Stodola form on Fig. 10.1-2's HP-heater extraction [F,
     H-P3], m_S solved) at 50 /
     75 / 100 % with the frozen 100 % conductances and with the flow-dependent correlation
     branch at the fitted f; approach T_hot - T_So per row (the DCA carries no DWO rule).
     Step 5a2: R_p fitted at 100 % and the Reynolds exponent b at 50 % (D30 resolved
     (switch)); the SG closure is driving_force="lmtd" (D32), so the part-load rows differ
     from the step-5a run (the SG pins T_So toward T_hot at low load instead of crossing it).
     (d) H-R3: Table 5.1-2's minimum / maximum design-flow rows at 100 % (R_p scaled, b
     and m0 kept) with T_avg held and with T_hot held, next to the printed rows (report
     only; RCS note F4: the DCA rows hold T_hot).
  4. Jacobian eigenvalues at the design point.
  5. Static power coefficient d rho_fb / dP at fixed T_Ci vs FSAR Fig. 4.3-16 (-15 .. -24
     pcm/% at 100 %); turbine gross power vs Table 10.1-1 (50.462 MWe) with eta_turb =
     0.7779 (H-P2: the single-expansion efficiency from the SG-outlet state that returns the
     printed gross output with the printed steam flow; the preset's +0.7 % is its 160 MW
     steam flow).
`main()` prints everything and writes validate_plant_dca.png.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.optimize import brentq

from smrsim import (
    CORE_DCA2020,
    M_S_DCA2020,
    PLANT_DCA2020,
    SG_DCA2020,
    SG_DCA2020_FROZEN,
    SG_DCA2020_UNFITTED,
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
from smrsim.design_points import DCA2020

DP = DCA2020  # the design-point record (audit C3): FSAR Rev. 5 Tables 5.1-1 / 5.1-2 / 10.1-1
FSAR_POINT = {
    "T_hot [C]": DP.T_hot,
    "T_cold [C]": DP.T_cold,
    "T_avg [C]": DP.T_avg,
    "m_P [kg/s]": DP.m_P,
    "T_So [C]": DP.T_So,
    "superheat [K]": 65.0,
    "Q_SG [MW]": DP.P / 1e6,
    "p_S [MPa]": DP.p_S / 1e6,
    "P_gross [MWe]": DP.P_gross / 1e6,
}
LADDER = tuple((row.frac, row.m_P) for row in DP.ladder)
P_P = DP.p_P


def _core_ladder(core: ReactorCore, T_avg: float):
    rows = []
    for f, m_fsar in LADDER:
        P = f * 160e6

        def err(T_Ci, P=P):
            x, _ = core.steady_state(P=P, T_Ci=T_Ci, p_P=P_P)
            return 0.5 * (T_Ci + x[4]) - T_avg

        T_Ci = brentq(err, 220.0, T_avg - 0.05)
        x, _ = core.steady_state(P=P, T_Ci=T_Ci, p_P=P_P)
        m = core.flow(x[3], x[4], T_Ci, P_P)
        rows.append(dict(f=f, m_fsar=m_fsar, m=m, dev=m / m_fsar - 1.0, T_cold=T_Ci, T_hot=x[4]))
    return rows


def _coupled_ladder(plant: Plant, T_avg: float):
    rows = []
    for f, m_fsar in LADDER:
        try:
            x0, u0, pl = plant.steady_state_at_tavg(f * 160e6, f * M_S_DCA2020, T_avg)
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
        x0, u0, plant = Plant(PLANT_DCA2020).steady_state()
    return plant.sg.temperature_profile(
        x0[plant.I_SG], plant.evaluate(x0, u0).u_sg, mode="terminal"
    )


def compute():
    r = {}
    # 1. fits
    point = SGOperatingPoint(
        m_S=M_S_DCA2020,
        T_Si=DP.T_fw,
        T_Pi=DP.T_hot,
        m_P=DP.m_P,
        p_S=DP.p_S,
        T_So=DP.T_So,
        T_Po=DP.T_cold,
    )
    cf = fit_conductances(SG_DCA2020_UNFITTED, point)
    lf = fit_loop_resistance(CORE_DCA2020, DP.P, DP.T_cold, DP.m_P, P_P)
    # step 5a2 (gate Q6, D30): Reynolds exponent b at the 50 % ladder point; 100 % invariant
    ff = fit_flow_law_exponent(
        CORE_DCA2020, DP.P, DP.T_cold, DP.m_P, 0.5 * DP.P, DP.ladder_row(0.5).m_P, DP.T_avg, P_P
    )
    r["fit"] = dict(
        f=cf.f,
        b=ff.b,
        b_preset=CORE_DCA2020.R_p_b,
        UA_i=cf.UA_i,
        UA_o=cf.UA_o,
        UA_i_preset=SG_DCA2020_FROZEN.UA_i,
        UA_o_preset=SG_DCA2020_FROZEN.UA_o,
        UA_rel_dev=max(
            max(abs(a / b - 1) for a, b in zip(cf.UA_i, SG_DCA2020_FROZEN.UA_i)),
            max(abs(a / b - 1) for a, b in zip(cf.UA_o, SG_DCA2020_FROZEN.UA_o)),
        ),
        T_Po=cf.T_Po,
        T_Po_residual=cf.T_Po_residual,
        Q=cf.Q,
        L=(cf.x[0], cf.x[1], SG_DCA2020.L - cf.x[0] - cf.x[1]),
        R_p=lf.R_p,
        R_p_preset=CORE_DCA2020.R_p,
        m_S_160MW=M_S_DCA2020,
        m_S_cited=67.07,
    )
    # 2. coupled steady state
    x0, u0, plant = Plant(PLANT_DCA2020).steady_state()
    o = plant.outputs(x0, u0)
    model = {
        "T_hot [C]": x0[5],
        "T_cold [C]": x0[6],
        "T_avg [C]": 0.5 * (x0[5] + x0[6]),
        "m_P [kg/s]": o["m_C"],
        "T_So [C]": o["T_So"],
        "superheat [K]": o["superheat"],
        "Q_SG [MW]": o["Q_SG"] / 1e6,
        "p_S [MPa]": x0[9] / 1e6,
        "P_gross [MWe]": o["P_m"] / 1e6,
    }
    r["point"] = dict(model=model, fsar=FSAR_POINT, x0=x0, u0=u0)
    r["profile"] = sg_profile(plant, x0, u0)
    r["lags"] = (o["tau_HL"], o["tau_DR"])
    # H6: the EOC fouled variant of the same plant at rated power
    fouled = Plant(PLANT_DCA2020.with_(sg=SG_DCA2020.with_(fouling="eoc")))
    xe, ue, pe = fouled.steady_state()  # fixed steam conditions: the primary runs hotter
    oe = pe.outputs(xe, ue)
    args = (DP.P, DP.p_S, DP.T_avg, DP.T_fw)
    xp, up, pp_ = fouled.steady_state_on_program(*args)  # T_avg held: the steam side absorbs it
    xq, uq, pq = Plant(PLANT_DCA2020).steady_state_on_program(*args)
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
    r["ladder_core"] = _core_ladder(plant.core, FSAR_POINT["T_avg [C]"])
    r["ladder_coupled"] = _coupled_ladder(Plant(PLANT_DCA2020), FSAR_POINT["T_avg [C]"])
    # 3c. H1: the plant's program, the frozen conductances (the legacy switch value,
    # SG_DCA2020_FROZEN) and the correlation branch at the fitted f (the shipping preset
    # since the step-6 gate Q7, 2026-09-03)
    frozen = PLANT_DCA2020.with_(sg=SG_DCA2020_FROZEN)
    r["program_const"] = _program_ladder(Plant(frozen), DP)
    assert PLANT_DCA2020.sg.htc == "correlation"
    # the fit re-done at run time against the stored literal, equal to 1e-12: another
    # platform's scipy differs in the last bit (review 2026-11-06 R3, hand-off H-1)
    assert all(abs(s - cf.f) <= 1e-12 * cf.f for s in PLANT_DCA2020.sg.htc_scale)
    r["program_corr"] = _program_ladder(Plant(PLANT_DCA2020), DP)
    # 3d. H-R3: Table 5.1-2 min / max design-flow rows, T_avg held vs T_hot held
    r["design_flow"] = _design_flow_rows(PLANT_DCA2020, DP)
    # 4. eigenvalues
    r["eig"] = np.sort_complex(np.linalg.eigvals(plant.jacobian(x0, u0)))
    # 5. static power coefficient at fixed T_Ci (core steady states 1 % apart)
    c = plant.core
    T_Ci, p = x0[6], x0[17]
    xa, _ = c.steady_state(P=160e6, T_Ci=T_Ci, p_P=p)
    xb, _ = c.steady_state(P=158.4e6, T_Ci=T_Ci, p_P=p)
    r["power_coeff_pcm_per_pct"] = (
        c.reactivity(xa, (0.0, T_Ci, p)) - c.reactivity(xb, (0.0, T_Ci, p))
    ) * 1e5
    return r


def main():
    r = compute()
    f = r["fit"]
    print("1. Fits at the DCA-2020 design point (re-run) vs the preset literals")
    print(
        f"   f = {f['f']:.6f}; UA_i = {tuple(round(v) for v in f['UA_i'])} W/m/K, "
        f"UA_o = {tuple(round(v) for v in f['UA_o'])}; "
        f"max rel. dev. from preset {f['UA_rel_dev']:.1e}"
    )
    print(
        f"   T_Po {f['T_Po']:.3f} C (cited 258.1, residual {f['T_Po_residual']:+.3f} K, "
        "reported not fitted); "
        f"Q {f['Q'] / 1e6:.3f} MW; L1/L2/L3 = {f['L'][0]:.3f}/{f['L'][1]:.3f}/{f['L'][2]:.3f} m"
    )
    print(
        f"   R_p = {f['R_p']:.9e} (preset {f['R_p_preset']:.9e}); "
        f"steam flow {f['m_S_160MW']:.3f} kg/s (160 MW balance) vs cited {f['m_S_cited']} "
        f"({(f['m_S_160MW'] / f['m_S_cited'] - 1) * 100:+.2f} %)"
    )
    print(
        f"   Reynolds exponent b = {f['b']:.6f} (preset {f['b_preset']:.6f}), fitted at the "
        "50 % ladder point (step 5a2 Q6; the 100 % point is invariant in b)"
    )
    print("\n2. Coupled steady state at 160 MW vs FSAR")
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
            f"T_So {row['T_So']:.1f} C  "
            f"superheat {row['superheat']:.1f} K  "
            f"T_hot - T_So {row['T_hot'] - row['T_So']:.2f} K  L3 {row['L3']:.2f} m"
        )
    print(
        "3c. H1: coupled plant on the PLANT's program -- p_S(P) [A: US460 line x 500/475, cap "
        "765 psia], T_fw(P) [F: Stodola on Fig. 10.1-2, 72.21 psia / TTD 5.0 F], m_S solved "
        "(steady_state_on_program)"
    )
    _print_program_rows(
        r["program_const"], "frozen 100 % conductances (SG_DCA2020_FROZEN, legacy value):"
    )
    _print_program_rows(
        r["program_corr"],
        "correlation branch at the fitted f (the shipping preset, step-6 gate Q7):",
    )
    print(
        "   the DCA carries no approach rule; its design point is 3.4 K from the pinch "
        "(note Sec. 5.1)"
    )
    print(
        "3d. H-R3: Table 5.1-2 minimum / maximum design-flow rows at 100 % -- R_p scaled by k "
        "(b, m0 kept) to the row's flow, coupled steady state on the plant's program with "
        "T_avg held (the US460 rows' rule) and with T_hot held (the DCA rows' rule); frozen "
        "conductances, REPORT ONLY (RCS note F4; the loop law settled at step 5e, D35)"
    )
    _print_design_flow_rows(r["design_flow"], DP)
    print("   Table 5.1-2 prints the T_hot held, T_avg moves rows for this design")
    ev = r["eig"]
    print(
        "\n4. Eigenvalues: zeros",
        int(np.sum(np.abs(ev) < 1e-6)),
        f"; fastest {ev.real.min():.1f} 1/s; "
        f"slowest non-zero {max(ev.real[np.abs(ev) > 1e-6]):.4f} 1/s",
    )
    print(
        f"\n5. Static power coefficient (fixed T_Ci) {r['power_coeff_pcm_per_pct']:.1f} pcm/% "
        "(FSAR Fig. 4.3-16 at 100 %: -15 .. -24); turbine gross "
        f"{r['point']['model']['P_gross [MWe]']:.3f} MW vs {FSAR_POINT['P_gross [MWe]']:.3f} "
        f"MWe (eta_turb {PLANT_DCA2020.eta_turb}, H-P2; "
        f"{r['point']['model']['P_gross [MWe]'] / FSAR_POINT['P_gross [MWe]'] - 1:+.2%}, of "
        f"which {f['m_S_160MW'] / f['m_S_cited'] - 1:+.2%} is the preset's steam flow)"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    z, T_p, T_m, T_s = r["profile"]
    ax[0].plot(z, T_p, "r.-", label="primary")
    ax[0].plot(z, T_m, "k.-", label="tube metal")
    ax[0].plot(z, T_s, "b.-", label="secondary")
    ax[0].axhline(FSAR_POINT["T_So [C]"], color="b", ls=":", lw=0.8, label="FSAR T_So")
    ax[0].set_xlabel("tube position [m]")
    ax[0].set_ylabel("temperature [C]")
    ax[0].set_title("PLANT_DCA2020 SG profile at 160 MW (terminal mode)")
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
    ax[1].set_title("Natural-circulation flow ladder (R_p fit at 100 %, b at 50 %)")
    ax[1].legend(fontsize=8)
    _program_panel(ax[2], r, "SG part load: 2016 program vs the plant's program (H1)")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_plant_dca.png")
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
