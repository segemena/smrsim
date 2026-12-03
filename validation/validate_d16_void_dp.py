"""Hand-off H-A1 (2016 model study note, docs/notes/arda2016_model/ F-1; STATUS_LOG 2026-09-09):
the d gamma/dp term of the SG mass matrix (D16) side by side on the four driven cases of
dissertation Sec. 4.4.2 / PNE 2016 Sec. 8.2 -- REPORT ONLY, no model change.

Three models, the same four inputs (steps at t = 20 s, 300 s, BDF; validate_plant_full.py's
`run_case`):
  A  PLANT_DISSERTATION, void_dp_term=True   -- the shipping default (D16 resolved: the
     term keeps the secondary mass bookkeeping closed)
  B  PLANT_DISSERTATION, void_dp_term=False  -- the Table 3.2 / PNE Table 3 form (no
     d gamma/dp in rows 2 and 4 of D)
  C  PLANT_MATLAB_2016 bridge (valve law + follow feedwater + live turbine, as
     validate_plant_full.py's "bridge"): the 2016 code's frozen inv(D) (D14) -- which has no
     d gamma/dp either -- with frozen h_o (D15) and the code's linear property fits
Cases: rho_ext +5 cents, T_Si +15 deg F (8.33 K), Q_h +100 kW (20-120 s), C_L +5 %.

Compared: the end states / end deltas of every channel against PNE 2016 Table 5 (the rho
and T_Si columns, exact) and the p_S / L1 / L2 / L3 traces, which are the channels of the
paper's Figs. 12-15 (region lengths, steam pressure) -- the note's F-1: the term changes the
L2 and h_o rows of inv(D) by 1.3-2.3x and flips the sign of d4,3 at the 100 % point, so its
effect on THESE transients is the question. The 2016 legacy presets only (paper 1 leads with
DCA-2020 / US460); the result is filed under D16 (status line) and D29 (candidate list).

STORAGE BLOCK (review 2026-11-20 F09; DECISIONS 2026-11-20, W25 (a)): the element d4,3 of D
itself, the change of the secondary inventory with the steam pressure at fixed region lengths
and fixed outlet enthalpy, at the full-power point of the three variants of paper 1 -- with
the d gamma/dp term, without it, and as a central difference of the inventory output in p_S,
a route that does not read D. It is the generated source of the six numbers of Sec. 2.4.8
(State-space form) of paper 1.

Run:  python validation/validate_d16_void_dp.py   (~6 min; writes validate_d16_void_dp.png)
      python validation/validate_d16_void_dp.py --storage   (the storage block only, seconds)
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from validate_plant_full import TABLE_5, run_case

from smrsim import PLANT_DCA2020, PLANT_DISSERTATION, PLANT_MATLAB_2016, PLANT_US460, Plant
from smrsim.steam_generator import SteamGenerator

CASES = ("rho5c", "tsi", "qh", "cl5")
CASE_LABEL = {
    "rho5c": "rho_ext +5 cents",
    "tsi": "T_Si +15 deg F",
    "qh": "Q_h +100 kW (20-120 s)",
    "cl5": "C_L +5 %",
}
MODELS = {
    "A dissertation, void_dp_term=True (default)": PLANT_DISSERTATION,
    "B dissertation, void_dp_term=False (Table 3.2)": PLANT_DISSERTATION.with_(
        sg=PLANT_DISSERTATION.sg.with_(void_dp_term=False)
    ),
    "C MATLAB_2016 bridge (frozen inv(D), no d gamma/dp)": PLANT_MATLAB_2016.with_(
        steam_sink="valve_law", feedwater="follow", turbine="isentropic_live"
    ),
}
DELTA_KEYS = ("P [MW]", "P_m [MW]", "L1 [m]", "L2 [m]", "L3 [m]", "p_S [MPa]", "p_P [MPa]")
STORAGE_VARIANTS = {"2016": PLANT_DISSERTATION, "DCA-2020": PLANT_DCA2020, "US460": PLANT_US460}


def compute_storage(variants=None, dp=1.0e3):
    """d4,3 of the SG matrix D at the full-power point of each variant [kg/MPa]: `with_term`
    (the shipping form), `without_term` (void_dp_term=False, the Table 3.2 form) and
    `inventory_fd`, the central difference (step `dp` [Pa]) of the secondary inventory output
    in p_S with the region lengths, the outlet enthalpy and every other state held."""
    variants = STORAGE_VARIANTS if variants is None else {k: STORAGE_VARIANTS[k] for k in variants}
    out = {}
    for name, preset in variants.items():
        x, u, plant = Plant(preset).steady_state()
        xs, u_sg, p_P = x[plant.I_SG], plant.evaluate(x, u).u_sg, x[17]
        sg = plant.sg
        sg_no = SteamGenerator(plant.p.sg.with_(void_dp_term=False))

        def inventory(p, sg=sg, xs=xs, u_sg=u_sg, p_P=p_P):
            y = xs.copy()
            y[2] = p
            return sg.outputs(y, u_sg, p_P=p_P)["m_S_inventory"]

        out[name] = {
            "p_S [MPa]": xs[2] / 1e6,
            "inventory [kg]": inventory(xs[2]),
            "with_term": sg.mass_matrix(xs, u_sg, sg.evaluate(xs, u_sg, p_P=p_P))[3, 2] * 1e6,
            "without_term": sg_no.mass_matrix(xs, u_sg, sg_no.evaluate(xs, u_sg, p_P=p_P))[3, 2]
            * 1e6,
            "inventory_fd": (inventory(xs[2] + dp) - inventory(xs[2] - dp)) / (2 * dp) * 1e6,
        }
    return out


def report_storage(res):
    print(
        "STORAGE BLOCK: d4,3 of D, the secondary inventory against the steam pressure at fixed "
        "region lengths [kg/MPa], full-power points"
    )
    print(
        f"  {'variant':9s}{'p_S [MPa]':>11s}{'inventory [kg]':>16s}{'with d gamma/dp':>17s}"
        f"{'without':>10s}{'dM/dp_S (difference)':>22s}"
    )
    for name, r in res.items():
        print(
            f"  {name:9s}{r['p_S [MPa]']:11.4f}{r['inventory [kg]']:16.2f}{r['with_term']:17.4f}"
            f"{r['without_term']:10.4f}{r['inventory_fd']:22.4f}"
        )
    falls = [n for n, r in res.items() if r["without_term"] < 0]
    print(
        "  without the term the inventory FALLS when the pressure rises in: "
        + (", ".join(falls) if falls else "none")
        + "; with it the inventory rises in every variant: "
        + str(all(r["with_term"] > 0 for r in res.values()))
    )


def compute(cases=CASES, models=None):
    models = MODELS if models is None else {k: MODELS[k] for k in models}
    out = {"models": {}, "elapsed": 0.0}
    t0 = time.time()
    for name, params in models.items():
        pl = Plant(params)
        x0, u0, pl = pl.steady_state()
        o0 = pl.outputs(x0, u0)
        res = {"x0": x0, "u0": u0, "L3_0": o0["L3"], "cases": {}}
        for c in cases:
            r = run_case(pl, x0, u0, c)
            t, X = r["t"], r["X"]
            L3 = pl.p.sg.L - X[:, 7] - X[:, 8]
            r["trace"] = dict(
                t=t,
                p_S=X[:, 9],
                L1=X[:, 7],
                L2=X[:, 8],
                L3=L3,
                P=X[:, 0],
            )
            r["excursion"] = {  # the largest transient departure of each figure channel
                "L1 [m]": _excursion(X[:, 7] - x0[7]),
                "L2 [m]": _excursion(X[:, 8] - x0[8]),
                "L3 [m]": _excursion(L3 - L3[0]),
                "p_S [MPa]": _excursion((X[:, 9] - x0[9]) / 1e6),
            }
            res["cases"][c] = r
        out["models"][name] = res
    out["elapsed"] = time.time() - t0
    return out


def _excursion(d):
    return float(d[np.argmax(np.abs(d))])


def table5_rows(res, case):
    """(key, paper delta, model delta) for the Table 5 channels of a case."""
    rows = []
    for k in TABLE_5[case]:
        if k in res["cases"][case]["delta"]:
            rows.append(
                (k, TABLE_5[case][k] - TABLE_5["initial"][k], res["cases"][case]["delta"][k])
            )
    return rows


def main():
    report_storage(compute_storage())
    if "--storage" in sys.argv[1:]:
        return
    print()
    res = compute()
    names = list(res["models"])
    short = ("A void True", "B void False", "C 2016 bridge")
    print("D16 side by side: end deltas per case (300 s; steps at 20 s)")
    for c in CASES:
        print(f"\ncase {c} -- {CASE_LABEL[c]}")
        print(f"  {'channel':12s}" + "".join(f"{s:>16s}" for s in short) + f"{'B - A':>12s}")
        for k in DELTA_KEYS:
            vals = [res["models"][n]["cases"][c]["delta"][k] for n in names]
            print(f"  {k:12s}" + "".join(f"{v:16.4f}" for v in vals) + f"{vals[1] - vals[0]:12.4f}")
        print("  largest transient excursion of the figure channels (Figs. 12-15):")
        for k in ("L1 [m]", "L2 [m]", "L3 [m]", "p_S [MPa]"):
            vals = [res["models"][n]["cases"][c]["excursion"][k] for n in names]
            print(f"  {k:12s}" + "".join(f"{v:16.4f}" for v in vals))
        if c in TABLE_5:
            print("  vs PNE 2016 Table 5 (deltas): paper | A | B | C")
            for k, paper, _ in table5_rows(res["models"][names[0]], c):
                vals = [res["models"][n]["cases"][c]["delta"].get(k, float("nan")) for n in names]
                print(
                    f"  {k:12s} paper {paper:+8.3f}"
                    + "".join(f"  {v:+8.3f}" for v in vals)
                    + f"   |B-paper|/|A-paper| = "
                    f"{abs(vals[1] - paper) / max(abs(vals[0] - paper), 1e-9):.2f}"
                )
    print(
        "\nsteady states: L3_0 "
        + ", ".join(f"{s} {res['models'][n]['L3_0']:.3f} m" for s, n in zip(short, names))
    )
    print(f"\nelapsed {res['elapsed']:.0f} s")
    # figure: p_S, L1, L2, L3 per case, the three models
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 4, figsize=(17, 13), sharex=True)
    chans = (
        ("p_S", 1e-6, "p_S [MPa]"),
        ("L1", 1.0, "L1 [m]"),
        ("L2", 1.0, "L2 [m]"),
        ("L3", 1.0, "L3 [m]"),
    )
    styles = ("-", "--", ":")
    for i, c in enumerate(CASES):
        for j, (ch, sc, lab) in enumerate(chans):
            ax = axes[i, j]
            for n, s, ls in zip(names, short, styles):
                tr = res["models"][n]["cases"][c]["trace"]
                ax.plot(tr["t"], (tr[ch] - tr[ch][0]) * sc, ls, label=s)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(lab + " - initial")
            if j == 0:
                ax.set_ylabel(CASE_LABEL[c])
            if i == 3:
                ax.set_xlabel("t [s]")
    axes[0, 0].legend()
    fig.suptitle(
        "D16: d gamma/dp in D(x,u) -- the four Sec. 4.4.2 / PNE Sec. 8.2 cases "
        "(deviations from each model's own steady state)"
    )
    fig.tight_layout()
    png = os.path.join(os.path.dirname(__file__), "validate_d16_void_dp.png")
    fig.savefig(png, dpi=110)
    print("wrote", png)


if __name__ == "__main__":
    main()
