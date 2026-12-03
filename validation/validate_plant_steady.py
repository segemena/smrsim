"""Coupled-plant steady state (step 4b): Table 4.3 / 2016 state comparison, SG temperature
profile (Fig. 4.13), energy balance, lag and surge-law checks, turbine point, and the
part-load / over-demand envelope sweep.

Sections of compute():
  1. PLANT_DISSERTATION steady state at the nominal specification (P0 = 160 MW, p_S = 3.1 MPa,
     C_L = 2.2983 kg/s/bar, T_Si = 148.9 C) vs Table 4.3 and vs the 2016 initial state of
     Complete_Model_Code_3.m.  Reported, not asserted to 1e-4 (step4-plant.md 4.6).
  2. Energy balance P = Q_SG = m_So (h_o - h_i): with the enthalpy-consistent convective
     terms (core cp_C_mode="enthalpy_mean", SG cp_P_mode="enthalpy") the three agree to the
     root tolerance; the lump-cp forms are reported for comparison.
  3. The two 2016 lag offsets evaluated at the 2016 state: T_P1 - T_Po (code: 7.3946 F) and
     T_C2 - T_Pi (code: 0.8207 F); tau_HL, tau_DR = m/m_C at the coupled state.
  4. Surge law: the physical coefficients V_i |d rho/dT| at the coupled state vs the four
     2016 constants (3.795, 23.46, 22.02, 47.22 lb/s per F/s).
  5. Turbine at the Table C.1 point (3.1 MPa, 264 C -> 0.2 bar): h_c = 2226 kJ/kg, x = 0.78.
  6. Envelope sweep: coupled steady states for steam demand f = 0.3 .. 1.1 of nominal, with
     reactor power following demand up to 100 % and capped there, at constant steam
     pressure (throttled valve, C_L = f C_L0) and with the valve law (C_L fixed, p_S = f
     p_S0); the largest f with a three-region solution is the N-1 wall of step4-plant.md Q9.
`main()` prints everything and writes validate_plant_steady.png.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from smrsim import (
    PLANT_DISSERTATION,
    PLANT_DISSERTATION_LUMP_CP,
    PLANT_MATLAB_2016,
    Plant,
    SteamGenerator,
    props,
)
from smrsim import units as U
from smrsim.steam_generator import SGDomainError

TABLE_4_3 = {  # dissertation Table 4.3 (100 % power)
    "P [MW]": 160.1,
    "T_HL [C]": 291.0,
    "T_DR [C]": 246.0,
    "L1 [m]": 2.90,
    "L2 [m]": 17.60,
    "L3 [m]": 1.75,
    "p_S [MPa]": 3.1,
    "T_So [C]": 264.0,
    "m_So [kg/s]": 71.25,
    "p_P [MPa]": 12.41,
}
SURGE_2016_LB_F = (3.795, 23.46, 22.02, 47.22)  # lb/s per F/s on T_C1, T_HL, T_P1, T_DR
ENVELOPE_F = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.02, 1.05, 1.08, 1.1)


def _summary(plant, x, u):
    o = plant.outputs(x, u)
    return {
        "P [MW]": x[0] / 1e6,
        "T_HL [C]": x[5],
        "T_DR [C]": x[6],
        "L1 [m]": x[7],
        "L2 [m]": x[8],
        "L3 [m]": o["L3"],
        "p_S [MPa]": x[9] / 1e6,
        "T_So [C]": o["T_So"],
        "m_So [kg/s]": o["m_So"],
        "p_P [MPa]": x[17] / 1e6,
        "T_F [C]": x[2],
        "T_C1 [C]": x[3],
        "T_C2 [C]": x[4],
        "m_C [kg/s]": o["m_C"],
        "Q_SG [MW]": o["Q_SG"] / 1e6,
        "P_m [MW]": o["P_m"] / 1e6,
        "superheat [K]": o["superheat"],
    }


def envelope_point(plant, f, mode):
    """Coupled steady state at steam demand fraction f (reactor power min(f, 1))."""
    P0 = PLANT_DISSERTATION.core.P0
    P = min(f, 1.0) * P0
    if mode == "constant_p":
        x, u, pl = plant.steady_state(P=P, p_S=plant.p.p_S0, C_L=f * plant.p.C_L0)
    else:  # valve law with C_L fixed: m_So = f m_So0 means p_S = f p_S0
        x, u, pl = plant.steady_state(P=P, p_S=f * plant.p.p_S0, C_L=plant.p.C_L0)
    return _summary(pl, x, u)


def sg_profile(plant=None, x0=None, u0=None, mode="lump"):
    """The SG axial temperature profile at the 100 % point (z, T_p, T_m, T_s); "lump" is
    the Fig. 4.13 drawing, "terminal" the plot-only reconstruction (paper-1 figure 4)."""
    if plant is None:
        x0, u0, plant = Plant(PLANT_DISSERTATION).steady_state()
    return plant.sg.temperature_profile(x0[7:17], plant.evaluate(x0, u0).u_sg, mode=mode)


def compute(envelope=True):
    out = {}
    x0, u0, plant = Plant(PLANT_DISSERTATION).steady_state()
    out["x0"], out["u0"], out["plant"] = x0, u0, plant
    out["nominal"] = _summary(plant, x0, u0)
    out["table_4_3"] = TABLE_4_3
    # 2016 initial state of Complete_Model_Code_3.m through the same summary (no turbine)
    pm = Plant(PLANT_MATLAB_2016)
    xm, um, _ = pm.steady_state()
    out["state_2016"] = _summary(pm, xm, um)
    x_l, u_l, pl_lump = Plant(PLANT_DISSERTATION_LUMP_CP).steady_state()
    out["lump_cp"] = _summary(pl_lump, x_l, u_l)
    # the isolated SG at Table 4.3 inputs under both cp forms (what the cp form alone does)
    iso = {}
    for mode in ("lump", "enthalpy"):
        sg = SteamGenerator(PLANT_DISSERTATION.sg.with_(cp_P_mode=mode))
        xs, us = sg.steady_state()
        o = sg.outputs(xs, us)
        iso[mode] = {"L1": xs[0], "L2": xs[1], "L3": o["L3"], "T_So": o["T_So"], "T_Po": o["T_Po"]}
    out["isolated_sg"] = iso
    # energy balance
    e = plant.evaluate(x0, u0)
    q = e.q_sg
    h_i = props.h_pT(x0[9], u0[3])
    Q_sec = e.m_So * (x0[10] - h_i)
    p_P = x0[17]
    dh_primary = e.m_C * (props.h_pT(p_P, x0[5]) - props.h_pT(p_P, x0[6]))
    cp_lump_sum = e.m_C * sum(
        q.cp_P_lump[k] * dT
        for k, dT in enumerate((q.T_P12 - q.T_Po, q.T_P23 - q.T_P12, x0[5] - q.T_P23))
    )
    out["energy"] = {
        "P [MW]": x0[0] / 1e6,
        "Q_SG (primary rows) [MW]": out["nominal"]["Q_SG [MW]"],
        "m_So (h_o - h_i) [MW]": Q_sec / 1e6,
        "m_C (h(T_HL) - h(T_DR)) [MW]": dh_primary / 1e6,
        "SG lump-cp sum m_C cp_k dT_k [MW]": cp_lump_sum / 1e6,
        "core cp_C (T_C2 - T_Ci) [MW]": e.m_C * 4960.0 * (x0[4] - x0[6]) / 1e6,
    }
    # offsets at the 2016 state, lags at the coupled state
    sg16 = SteamGenerator(PLANT_MATLAB_2016.sg.with_(D_mode="live"))
    q16 = sg16.evaluate(xm[7:17], np.array([um[4], um[4], um[3], xm[5], e.m_C]))
    out["offsets"] = {
        "T_P1 - T_Po at the 2016 SG state [F]": (xm[14] - q16.T_Po) * 1.8,
        "code downcomer offset [F]": 7.3946,
        "T_C2 - T_Pi at the 2016 state [F]": (xm[4] - xm[5]) * 1.8,
        "code riser offset [F]": 0.8207,
        "tau_HL = m_HL/m_C [s]": e.tau_HL,
        "tau_DR = m_DR/m_C [s]": e.tau_DR,
        "code tau_HL, tau_DR [s]": (10.13, 30.8),
    }
    # surge coefficients
    c = plant.surge_coefficients(x0)
    k2016 = np.array(SURGE_2016_LB_F) * U.LB_TO_KG * 1.8
    out["surge"] = {
        "physical c_i [kg/K] (C1, C2, HL, P1, P2, P3, DR)": c[[3, 4, 5, 14, 15, 16, 6]],
        "2016 constants [kg/K] (C1, HL, P1, DR)": k2016,
        # the code uses one temperature per region: V_C theta(T_C1) = 2 c_C1 here
        "ratio core V_C theta(T_C1) / 2016": 2 * c[3] / k2016[0],
        "ratio riser": c[5] / k2016[1],
        "ratio SG (P1+P2+P3)/2016": (c[14] + c[15] + c[16]) / k2016[2],
        "ratio downcomer": c[6] / k2016[3],
    }
    # turbine at the Table C.1 point
    h_o = props.h_pT(3.1e6, 264.0)
    P_m, h_c, x_c, x_cs = plant.turbine_power(3.1e6, h_o, 71.25)
    out["turbine_c1"] = {
        "h_o(3.1 MPa, 264 C) [kJ/kg]": h_o / 1e3,
        "h_c [kJ/kg]": h_c / 1e3,
        "x": x_cs,  # Table C.1's x is the isentropic state's quality
        "x_c (exit state, D46)": x_c,
        "P_m at 71.25 kg/s [MW]": P_m / 1e6,
        "Table C.1": "h_o 2893, h_c 2226, x 0.78; Table 4.3 P_m 45.3 MW",
    }
    # SG temperature profile (Fig. 4.13)
    out["profile"] = sg_profile(plant, x0, u0)
    # envelope
    if envelope:
        env = {}
        # one receiver for the whole sweep: steady_state no longer mutates it (C1), so the
        # fresh-Plant-per-point workaround of 4b is gone
        pl = Plant(PLANT_DISSERTATION)
        for mode in ("constant_p", "valve_law"):
            rows = {}
            for f in ENVELOPE_F:
                try:
                    rows[f] = envelope_point(pl, f, mode)
                except (SGDomainError, ValueError, RuntimeError) as err:
                    rows[f] = {"error": f"{type(err).__name__}: {str(err)[:80]}"}
            env[mode] = rows
        out["envelope"] = env
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = compute()
    print("1. Coupled steady state vs Table 4.3 and the 2016 initial state")
    print(
        f"  {'quantity':16s} {'PLANT_DISSERTATION':>20s} {'lump-cp variant':>16s} "
        f"{'Table 4.3':>12s} {'2016 state':>12s}"
    )
    for k, v in res["nominal"].items():
        t = res["table_4_3"].get(k, float("nan"))
        s16 = res["state_2016"].get(k, float("nan"))
        print(f"  {k:16s} {v:20.4f} {res['lump_cp'][k]:16.4f} {t:12.4f} {s16:12.4f}")
    print("  isolated SG at Table 4.3 inputs, cp_P_mode lump vs enthalpy:")
    for mode, d in res["isolated_sg"].items():
        print(f"    {mode:9s} " + "  ".join(f"{k} {v:.3f}" for k, v in d.items()))
    print("\n2. Energy balance [MW]")
    for k, v in res["energy"].items():
        print(f"  {k:36s} {v:12.5f}")
    print("\n3. Lag offsets and time constants")
    for k, v in res["offsets"].items():
        print(f"  {k:40s} {v}")
    print("\n4. Surge law (Eq. 3.56)")
    for k, v in res["surge"].items():
        print(f"  {k:50s} {np.round(v, 3) if not np.isscalar(v) else round(float(v), 4)}")
    print("\n5. Turbine at the Table C.1 point")
    for k, v in res["turbine_c1"].items():
        print(f"  {k:30s} {v}")
    print("\n6. Envelope (f = steam demand / nominal; reactor power min(f, 1))")
    for mode, rows in res["envelope"].items():
        print(f"  {mode}:")
        print(
            f"    {'f':>5s} {'L1':>7s} {'L2':>7s} {'L3':>7s} {'sup.K':>7s} {'T_HL':>7s} "
            f"{'T_DR':>7s} {'m_C':>7s} {'Q_SG/P':>7s}"
        )
        for f, r in rows.items():
            if "error" in r:
                print(f"    {f:5.2f}  {r['error']}")
            else:
                print(
                    f"    {f:5.2f} {r['L1 [m]']:7.3f} {r['L2 [m]']:7.3f} {r['L3 [m]']:7.3f} "
                    f"{r['superheat [K]']:7.1f} {r['T_HL [C]']:7.2f} {r['T_DR [C]']:7.2f} "
                    f"{r['m_C [kg/s]']:7.1f} {r['Q_SG [MW]'] / r['P [MW]']:7.4f}"
                )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    z, T_p, T_m, T_s = res["profile"]
    ax = axes[0]
    ax.plot(z, T_p, "r.-", label="primary")
    ax.plot(z, T_m, "k.-", label="tube metal")
    ax.plot(z, T_s, "b.-", label="secondary")
    ax.set_xlabel("tube position z [m] (feedwater inlet -> steam outlet)")
    ax.set_ylabel("T [degC]")
    ax.set_title("SG profile at the coupled steady state (cf. Fig. 4.13)")
    ax.grid(True)
    ax.legend()
    for ax, mode in zip(axes[1:], ("constant_p", "valve_law")):
        rows = res["envelope"][mode]
        fs = [f for f, r in rows.items() if "error" not in r]
        for key, st in (("L1 [m]", "b.-"), ("L2 [m]", "g.-"), ("L3 [m]", "r.-")):
            ax.plot(fs, [rows[f][key] for f in fs], st, label=key)
        ax2 = ax.twinx()
        sup = [rows[f]["superheat [K]"] for f in fs]
        ax2.plot(fs, sup, "k--", label="superheat [K]")
        ax2.set_ylabel("superheat [K]")
        ax2.set_ylim(0.0, 1.25 * max(sup))  # a constant superheat otherwise gets a 1e-10 axis
        bad = [f for f, r in rows.items() if "error" in r]
        for f in bad:
            ax.axvline(f, color="0.8", lw=4, zorder=0)
        ax.set_xlabel("steam demand / nominal")
        ax.set_ylabel("region length [m]")
        ax.set_title(f"envelope, {mode} (grey: no 3-region solution)")
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_plant_steady.png")
    fig.savefig(out, dpi=120)
    print("\nplot:", out)


if __name__ == "__main__":
    main()
