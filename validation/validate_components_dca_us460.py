"""Paper-1 Part 2 (PLAN writing plan 2026-09-04 (2)): the isolated-component disturbance cases
of steps 1-3 re-run on the DCA-2020 and US460 component presets (the components of
PLANT_DCA2020 / PLANT_US460, each isolated with its boundary inputs held at the design
point). Paper-1 envelope only: +-10 %-class disturbances from the 100 % point; no trips, no
faults, no 50 % cases.

Core (step 1, Reactor_Core_code_3.m; isolated, T_Ci and p_P fixed): rod steps +1 cent at 10 s
  (130 s, the 2016 case), +5 / -5 cents at 20 s (300 s, the Sec. 4.4.2 magnitude). Reported:
  the prompt jump, the peak and end power, the fuel / outlet temperature and flow changes,
  the feedback that cancels the step. The +-5-cent cases also at the MTC envelope EDGES
  (ALPHA_C_DCA2020_BAND, ALPHA_C_US460_BAND; review 2026-09-10 R4 / W3): both presets carry
  the MIDPOINT of a printed envelope (a 6x / 14x band), so the end power is shown as a band
  and the "US460 moves 2.3x less per cent" reading of two midpoints is not a result.
Pressurizer (step 2, Sec. 4.3 / Fig. 4.12; isolated, nonequilibrium vapour, Q8): heater
  +100 kW, insurge +2 kg/s, outsurge -2 kg/s, spray +2 kg/s, each 20-120 s (200 s). Reported:
  the pressure excursion at 120 s and at 200 s, the liquid / vapour mass changes, the
  vapour superheat (T_v - T_sat) the nonequilibrium model carries. The same cases over the
  interface time constant (equilibrium, tau_c 10 / 30 (shipped) / 100 s; tau_c is [A],
  gate Q8; review R4 / W3): the SETTLED (200-s) excursion is tau_c-independent (every
  member within 0.003 MPa of the shipped one; tests/test_components_dca_us460.py, a change
  detector), the 120-s peak IS the assumed tau_c -- the component's response is the
  settled column, the peaks a band.
Steam generator (step 3, Sec. 4.2; isolated, valve closed in m_So = C_L p_S): PART 2 (the
  component's response) under FOLLOW (m_Si = m_So, the Ch. 3.3.1 assumption): the four
  Sec. 4.2 steps -- T_Pi +3 K, m_P +1 %, T_Si +1.5 K, C_L +1 % -- at 20 s (300 s) and the
  paper-1 class, C_L +10 / -10 %. The temperature steps are ABSOLUTE, the same on both
  variants (DECISIONS 2026-09-20, later, item 4: temperatures in kelvin, flows and valve
  openings in percent; until 2026-10-03 they were the 2016 "+1 %" of the Celsius value,
  T_Pi +3.10 / +3.15 K and T_Si +1.49 / +1.21 K). The same four steps under FIXED feedwater
  are the 2016 figures' boundary condition (validate_sg_full.py, D20) -- the fixed valve and
  fixed feedwater force m_So back to m_Si and the extra duty into superheat while the
  inventory drains -- kept as a separate table for Part 3's 2016 comparison (review R4 /
  W3). Reported: the region-length changes, the pressure extremum and end, T_Po / T_So
  changes, the superheat minimum, the inventory drift.

Every case starts from the component's own steady state at the design point; responses are
x - x0. `compute()` returns everything; `main()` prints the tables and writes
validate_components_dca_us460.png.

Run:  python validation/validate_components_dca_us460.py   (~1.5 min)
"""

from __future__ import annotations

import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from smrsim import PLANT_DCA2020, PLANT_US460, Pressurizer, ReactorCore, SteamGenerator, props
from smrsim.core import ALPHA_C_DCA2020_BAND, ALPHA_C_US460_BAND
from smrsim.design_points import DCA2020, US460
from smrsim.steam_generator import SGDomainError, valve_feedback

DESIGNS = {"DCA2020": (PLANT_DCA2020, DCA2020), "US460": (PLANT_US460, US460)}

CORE_CASES = {  # name: (step [cents], t_on [s], t_end [s])
    "+1 cent (2016 case)": (1.0, 10.0, 130.0),
    "+5 cents": (5.0, 20.0, 300.0),
    "-5 cents": (-5.0, 20.0, 300.0),
}
# the MTC envelope edges (least, most negative) [1/K] around the presets' midpoints
MTC_BAND = {"DCA2020": ALPHA_C_DCA2020_BAND, "US460": ALPHA_C_US460_BAND}
MTC_CASES = ("+5 cents", "-5 cents")
PZR_CASES = {  # name: (Q [W], m_su [kg/s], m_sp [kg/s]); 20-120 s of a 200-s run
    "heater +100 kW": (100e3, 0.0, 0.0),
    "insurge +2 kg/s": (0.0, 2.0, 0.0),
    "outsurge -2 kg/s": (0.0, -2.0, 0.0),
    "spray +2 kg/s": (0.0, 0.0, 2.0),
}
T_ON, T_OFF, T_PZR = 20.0, 120.0, 200.0
TAU_C_FAMILY = {  # label: PressurizerParams overrides (tau_c [A], gate Q8)
    "equilibrium": {"vapor": "equilibrium"},
    "tau_c 10 s": {"tau_c": 10.0},
    "tau_c 30 s (shipped)": {},
    "tau_c 100 s": {"tau_c": 100.0},
}
SHIPPED = "tau_c 30 s (shipped)"
SETTLED_TOL = 0.003  # [MPa] every member's 200-s excursion within this of the shipped one
DT_PI, DT_SI = 3.0, 1.5  # [K] the SG temperature steps, absolute, both variants
SG_ABSOLUTE = ("dT_Pi", "dT_Si")  # kinds whose size is in kelvin; the others are fractions
SG_CASES = {  # name: (kind, size [K] or fraction, feedwater); step at 20 s, 300 s
    "T_Pi +3 K, fixed fw": ("dT_Pi", DT_PI, "fixed"),
    "m_P +1 %, fixed fw": ("dm_P", 0.01, "fixed"),
    "T_Si +1.5 K, fixed fw": ("dT_Si", DT_SI, "fixed"),
    "C_L +1 %, fixed fw": ("dC_L", 0.01, "fixed"),
    "T_Pi +3 K, follow": ("dT_Pi", DT_PI, "follow"),
    "m_P +1 %, follow": ("dm_P", 0.01, "follow"),
    "T_Si +1.5 K, follow": ("dT_Si", DT_SI, "follow"),
    "C_L +1 %, follow": ("dC_L", 0.01, "follow"),
    "C_L +10 %, follow": ("dC_L", 0.10, "follow"),
    "C_L -10 %, follow": ("dC_L", -0.10, "follow"),
}
T_SG_STEP, T_SG = 20.0, 300.0
SG_PART2 = tuple(k for k, c in SG_CASES.items() if c[2] == "follow")  # the component
SG_PART3 = tuple(k for k, c in SG_CASES.items() if c[2] == "fixed")  # the 2016 condition, D20


def _ext(d):
    """The signed extremum of a deviation trace."""
    return float(d[np.argmax(np.abs(d))])


# ------------------------------------------------------------------------- core
def run_core(name, alpha_C=None, cases=None):
    """The rod steps on the isolated core; `alpha_C` [1/K] overrides the preset's MTC (the
    rest state does not depend on it: the feedback is referenced to the design point)."""
    params, dp = DESIGNS[name]
    cp = params.core if alpha_C is None else params.core.with_(alpha_C=alpha_C)
    core = ReactorCore(cp)
    x0, u0 = core.steady_state(P=dp.P, T_Ci=dp.T_cold, p_P=dp.p_P)
    beta = core.p.beta
    out = {"x0": x0, "u0": u0, "cases": {}}
    for label, (cents, t_on, t_end) in (CORE_CASES if cases is None else cases).items():

        def u(t, cents=cents, t_on=t_on):
            return (u0[0] + 0.01 * cents * beta * (t >= t_on), u0[1], u0[2])

        t, X = core.simulate(x0, u, t_end, dt_out=0.05, rtol=1e-8, atol=1e-8)
        P = X[:, 0] / dp.P * 100
        m_C = np.array([core.flow(X[i, 3], X[i, 4], u0[1], u0[2]) for i in range(0, len(t), 20)])
        m_C0 = core.flow(x0[3], x0[4], u0[1], u0[2])
        rho_end = core.reactivity(X[-1], u(t[-1]))
        i_on = int(np.searchsorted(t, t_on))
        prompt = P[i_on : i_on + int(2.0 / 0.05)]  # the first 2 s after the step
        out["cases"][label] = {
            "t": t,
            "P [%]": P,
            "X": X,  # the state trajectory (paper-1 figure 6 reads T_F, T_C2 from it)
            "t_m": t[::20],
            "m_C [kg/s]": m_C,
            "m_C0 [kg/s]": float(m_C0),
            "alpha_C [pcm/K]": cp.alpha_C * 1e5,
            "P_prompt [%]": float(prompt.max() if cents > 0 else prompt.min()),
            "P_peak [%]": float(P.max() if cents > 0 else P.min()),
            "P_end [%]": float(P[-1]),
            "dT_F_end [K]": float(X[-1, 2] - x0[2]),
            "dT_C2_end [K]": float(X[-1, 4] - x0[4]),
            "dm_C_end [kg/s]": float(m_C[-1] - m_C0),
            "rho_net_end [pcm]": float(rho_end * 1e5),  # the feedback cancels the step
            "rho_step [pcm]": float(0.01 * cents * beta * 1e5),
        }
    return out


def run_core_mtc(name):
    """The +-5-cent cases at the two MTC envelope edges (review 2026-09-10 R4 / W3)."""
    cases = {k: CORE_CASES[k] for k in MTC_CASES}
    least, most = MTC_BAND[name]
    return {
        "least negative": run_core(name, least, cases),
        "most negative": run_core(name, most, cases),
    }


# ------------------------------------------------------------------------- pressurizer
def run_pzr(name, **override):
    """The PZR_CASES on the design's pressurizer; `override` = PressurizerParams fields."""
    params, dp = DESIGNS[name]
    pz = Pressurizer(params.pressurizer.with_(**override))
    x0, u0 = pz.steady_state()
    out = {"x0": x0, "u0": u0, "nonequilibrium": pz.nonequilibrium, "cases": {}}
    for label, (Q, m_su, m_sp) in PZR_CASES.items():

        def u(t, Q=Q, m_su=m_su, m_sp=m_sp):
            on = T_ON - 1e-3 < t < T_OFF - 1e-3
            return (Q * on, m_su * on, m_sp * on, u0[3], u0[4])

        t, X = pz.simulate(x0, u, T_PZR, dt_out=0.1)
        dp_ = (X[:, 0] - x0[0]) / 1e6
        i_off = int(np.searchsorted(t, T_OFF))
        r = {
            "t": t,
            "dp_P [MPa]": dp_,
            "dp_at_120s [MPa]": float(dp_[i_off - 1]),
            "dp_ext [MPa]": _ext(dp_),
            "dp_end [MPa]": float(dp_[-1]),
            "dm_l_end [kg]": float(X[-1, 1] - x0[1]),
            "dm_v_end [kg]": float(X[-1, 2] - x0[2]),
        }
        if pz.nonequilibrium:
            Tsat = np.array([props.T_sat(p) - 273.15 for p in X[::10, 0]])
            r["T_v - T_sat max [K]"] = _ext(X[::10, 3] - Tsat)
        out["cases"][label] = r
    return out


def run_pzr_tau(name, shipped=None):
    """The PZR_CASES over TAU_C_FAMILY (review 2026-09-10 R4 / W3). `shipped` = run_pzr(name)
    if already computed. Returns the family and, per case, the largest |200-s excursion -
    the shipped one| over the family [MPa] (the settled column's tau_c dependence)."""
    fam = {
        lab: shipped if (not kw and shipped is not None) else run_pzr(name, **kw)
        for lab, kw in TAU_C_FAMILY.items()
    }
    ref = fam[SHIPPED]["cases"]
    dev = {
        case: max(
            abs(f["cases"][case]["dp_end [MPa]"] - ref[case]["dp_end [MPa]"]) for f in fam.values()
        )
        for case in PZR_CASES
    }
    return {"family": fam, "settled_dev_max [MPa]": dev}


# ------------------------------------------------------------------------- steam generator
def run_sg(name):
    params, dp = DESIGNS[name]
    sg = SteamGenerator(params.sg)
    x0, u0 = sg.steady_state()
    o0 = sg.outputs(x0, u0)
    C_L = u0[1] / x0[2]
    out = {"x0": x0, "u0": u0, "o0": o0, "cases": {}}
    for label, (kind, size, fw) in SG_CASES.items():
        base = {"dm_P": u0[4], "dC_L": C_L}
        kw = {kind: size if kind in SG_ABSOLUTE else size * base[kind]}
        fb = valve_feedback(
            C_L, u0[2], u0[3], u0[4], step_at=T_SG_STEP, feedwater=fw, m_Si0=u0[0], **kw
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                t, X = sg.simulate(x0, t_end=T_SG, dt_out=0.25, feedback=fb, rtol=1e-8)
        except (SGDomainError, RuntimeError) as e:
            out["cases"][label] = {"error": str(e).splitlines()[0][:100]}
            continue
        U = np.array([fb(ti, xi) for ti, xi in zip(t, X)])
        L3 = sg.p.L - X[:, 0] - X[:, 1]
        idx = range(0, len(t), 8)
        outs = [sg.outputs(X[i], U[i]) for i in idx]
        oe = sg.outputs(X[-1], U[-1])
        inv = np.array([o["m_S_inventory"] for o in outs])
        sh = np.array([o["T_So"] - o["Tsat"] for o in outs])
        out["cases"][label] = {
            "t": t,
            "X": X,  # the state trajectory (paper-1 figures 8-9 read L1, L2 from it)
            "t_o": t[::8],  # the grid of the algebraic outputs
            "T_So [C]": np.array([o["T_So"] for o in outs]),
            "T_Po [C]": np.array([o["T_Po"] for o in outs]),
            "superheat [K]": sh,
            "dp_S [MPa]": (X[:, 2] - x0[2]) / 1e6,
            "dL3 [m]": L3 - L3[0],
            "dL1_end [m]": float(X[-1, 0] - x0[0]),
            "dL2_end [m]": float(X[-1, 1] - x0[1]),
            "dL3_end [m]": float(L3[-1] - L3[0]),
            "dp_S_ext [MPa]": _ext((X[:, 2] - x0[2]) / 1e6),
            "dp_S_end [MPa]": float((X[-1, 2] - x0[2]) / 1e6),
            "dT_Po_end [K]": float(oe["T_Po"] - o0["T_Po"]),
            "dT_So_end [K]": float(oe["T_So"] - o0["T_So"]),
            "superheat_min [K]": float(sh.min()),
            "dm_So_end [kg/s]": float(U[-1, 1] - u0[1]),
            "inventory_drift [kg]": float(inv[-1] - inv[0]),
        }
    return out


# ------------------------------------------------------------------------- driver
def compute(designs=tuple(DESIGNS)):
    t0 = time.time()
    res = {}
    for n in designs:
        pzr = run_pzr(n)
        res[n] = {
            "core": run_core(n),
            "core_mtc": run_core_mtc(n),
            "pzr": pzr,
            "pzr_tau": run_pzr_tau(n, pzr),
            "sg": run_sg(n),
        }
    res["elapsed"] = time.time() - t0
    return res


CORE_KEYS = (
    "alpha_C [pcm/K]",
    "rho_step [pcm]",
    "P_prompt [%]",
    "P_peak [%]",
    "P_end [%]",
    "dT_F_end [K]",
    "dT_C2_end [K]",
    "dm_C_end [kg/s]",
    "rho_net_end [pcm]",
)
MTC_KEYS = (
    "alpha_C [pcm/K]",
    "P_prompt [%]",
    "P_end [%]",
    "dT_F_end [K]",
    "dT_C2_end [K]",
    "dm_C_end [kg/s]",
)
PZR_KEYS = (
    "dp_at_120s [MPa]",
    "dp_ext [MPa]",
    "dp_end [MPa]",
    "dm_l_end [kg]",
    "dm_v_end [kg]",
    "T_v - T_sat max [K]",
)
SG_KEYS = (
    "dL1_end [m]",
    "dL2_end [m]",
    "dL3_end [m]",
    "dp_S_ext [MPa]",
    "dp_S_end [MPa]",
    "dT_Po_end [K]",
    "dT_So_end [K]",
    "superheat_min [K]",
    "dm_So_end [kg/s]",
    "inventory_drift [kg]",
)


def _table(cases, keys, width=22):
    names = list(cases)
    print(f"  {'metric':22s}" + "".join(f"{n:>{width}s}" for n in names))
    for k in keys:
        row = ""
        for n in names:
            c = cases[n]
            row += f"{'--':>{width}s}" if "error" in c or k not in c else f"{c[k]:{width}.4f}"
        print(f"  {k:22s}" + row)
    for n in names:
        if "error" in cases[n]:
            print(f"  {n}: {cases[n]['error']}")


def main():
    res = compute()
    for name in DESIGNS:
        _, dp = DESIGNS[name]
        r = res[name]
        print(
            f"\n[{name}] isolated CORE at {dp.P / 1e6:.0f} MW, T_Ci {dp.T_cold:.2f} C, "
            f"p_P {dp.p_P / 1e6:.3f} MPa"
        )
        _table(r["core"]["cases"], CORE_KEYS)
        least, most = MTC_BAND[name]
        print(
            f"\n[{name}] the +-5-cent cases at the MTC envelope edges (least / most negative "
            f"{least * 1e5:.2f} / {most * 1e5:.2f} pcm/K; the preset carries the midpoint)"
        )
        mtc = {}
        for case in MTC_CASES:
            mtc[f"{case}, least"] = r["core_mtc"]["least negative"]["cases"][case]
            mtc[f"{case}, mid"] = r["core"]["cases"][case]
            mtc[f"{case}, most"] = r["core_mtc"]["most negative"]["cases"][case]
        _table(mtc, MTC_KEYS, width=18)
        x0 = r["pzr"]["x0"]
        vap = "nonequilibrium" if r["pzr"]["nonequilibrium"] else "equilibrium"
        print(
            f"\n[{name}] isolated PRESSURIZER at {x0[0] / 1e6:.3f} MPa, m_l0 {x0[1]:.0f} kg, "
            f"m_v0 {x0[2]:.1f} kg ({vap} vapour, tau_c 30 s [A]); 20-120 s of 200 s"
        )
        _table(r["pzr"]["cases"], PZR_KEYS)
        print("  over the interface model: dp_P at 120 s / at 200 s [MPa]")
        print(f"  {'':22s}" + "".join(f"{c:>22s}" for c in PZR_CASES))
        for lab, f in r["pzr_tau"]["family"].items():
            cells = (
                f"{f['cases'][c]['dp_at_120s [MPa]']:+.4f} / {f['cases'][c]['dp_end [MPa]']:+.4f}"
                for c in PZR_CASES
            )
            print(f"  {lab:22s}" + "".join(f"{s:>22s}" for s in cells))
        dev = r["pzr_tau"]["settled_dev_max [MPa]"]
        print(
            f"  {'200 s: max |member - shipped|':22s}"
            + "".join(f"{dev[c]:>22.4f}" for c in PZR_CASES)
            + f"   (tolerance {SETTLED_TOL} MPa: "
            + ("inside)" if max(dev.values()) <= SETTLED_TOL else "EXCEEDED)")
        )
        o0, x0 = r["sg"]["o0"], r["sg"]["x0"]
        print(
            f"\n[{name}] isolated SG at p_S {x0[2] / 1e6:.3f} MPa: L1/L2/L3 "
            f"{x0[0]:.2f}/{x0[1]:.2f}/{o0['L3']:.2f} m, T_So {o0['T_So']:.2f} C, "
            f"superheat {o0['T_So'] - o0['Tsat']:.1f} K; steps at 20 s, 300 s"
        )
        print("  PART 2 -- the component: the feedwater follows the steam (m_Si = m_So, Ch. 3.3.1)")
        _table({k: r["sg"]["cases"][k] for k in SG_PART2}, SG_KEYS, width=22)
        print("  PART 3 -- FIXED feedwater, the 2016 figures' boundary condition (D20)")
        _table({k: r["sg"]["cases"][k] for k in SG_PART3}, SG_KEYS, width=22)
    print(f"\nelapsed {res['elapsed']:.0f} s")
    # figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 2, figsize=(15, 19))
    for j, name in enumerate(DESIGNS):
        r = res[name]
        ax = axes[0, j]
        for label, c in r["core"]["cases"].items():
            (line,) = ax.plot(c["t"], c["P [%]"], label=label)
            if label in MTC_CASES:  # the band between the MTC envelope edges
                edges = [
                    r["core_mtc"][e]["cases"][label] for e in ("least negative", "most negative")
                ]
                lo, hi = (np.interp(c["t"], e["t"], e["P [%]"]) for e in edges)
                ax.fill_between(c["t"], lo, hi, color=line.get_color(), alpha=0.2, lw=0)
        ax.set_title(f"{name}: isolated core, rod steps (band: the MTC envelope edges)")
        ax.set_ylabel("P [% rated]")
        ax.legend()
        ax = axes[1, j]
        fam = r["pzr_tau"]["family"].values()
        for label, c in r["pzr"]["cases"].items():
            (line,) = ax.plot(c["t"], c["dp_P [MPa]"], label=label)
            tr = np.array(
                [
                    np.interp(c["t"], f["cases"][label]["t"], f["cases"][label]["dp_P [MPa]"])
                    for f in fam
                ]
            )
            ax.fill_between(c["t"], tr.min(0), tr.max(0), color=line.get_color(), alpha=0.2, lw=0)
        ax.set_title(f"{name}: isolated pressurizer (line tau_c 30 s [A], band 0-100 s)")
        ax.set_ylabel("p_P - p_P0 [MPa]")
        ax.legend()
        for i, (key, ylab) in enumerate(
            (("dp_S [MPa]", "p_S - p_S0 [MPa]"), ("dL3 [m]", "L3 - L3,0 [m]"))
        ):
            ax = axes[2 + i, j]
            for label in SG_PART2:
                c = r["sg"]["cases"][label]
                if "error" not in c:
                    ax.plot(c["t"], c[key], label=label)
            ax.set_ylabel(ylab)
            ax.legend(fontsize=7, ncol=2)
        axes[2, j].set_title(f"{name}: isolated SG, feedwater follows (Part 2)")
        ax = axes[4, j]
        for label in SG_PART3:
            c = r["sg"]["cases"][label]
            if "error" not in c:
                ax.plot(c["t"], c["dL3 [m]"], "--", label=label)
        ax.set_title(f"{name}: SG, FIXED feedwater = the 2016 condition (D20; Part 3)")
        ax.set_ylabel("L3 - L3,0 [m]")
        ax.set_xlabel("t [s]")
        ax.legend(fontsize=7, ncol=2)
        for a in axes[:, j]:
            a.grid(alpha=0.3)
    fig.suptitle("Isolated components at the DCA-2020 / US460 design points (paper-1 Part 2)")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    png = os.path.join(os.path.dirname(__file__), "validate_components_dca_us460.png")
    fig.savefig(png, dpi=110)
    print("wrote", png)


if __name__ == "__main__":
    main()
