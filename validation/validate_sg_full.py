"""Step 3c: the full steam-generator model vs the 2016 code path, isolated SG, valve closed in.

The four 1 % step cases of Sec. 4.2 (steps at t = 20 s) with the steam valve closed in
(m_So = C_L p_S, Eq. 3.44):
  case 1  T_Pi + 2.9 degC      case 2  m_P + 7 kg/s
  case 3  T_Si + 1.5 degC      case 4  C_L + 1 %
Two feedwater boundary conditions: "follow" = perfect feedwater control m_Si = m_So (the
Ch. 3.3.1 assumption; conserves the secondary inventory) and "fixed" = m_Si constant.
Model variants (each starts from its own steady state; responses are x - x0):
  A  2016 code path, h_o frozen, follow    SG_MATLAB_2016 (D_mode="matlab_ind", freeze_ho)
  B  2016 code path, h_o integrated, follow
  C  D frozen at x0, IAPWS, follow         D_mode="frozen", Table 3.2 form (no dgamma/dp)
  D  D live, Table 3.2 form, follow        void_dp_term=False
  E  D live + dgamma/dp, follow            SG_DISSERTATION_B1 default
  F  D live, weighted interface temperatures in the Leibniz terms, follow
  G  2016 code path, h_o frozen, FIXED feedwater
  H  D live + dgamma/dp (default), FIXED feedwater
Findings (2026-08-25): the Sec. 4.2 statements (Figs. 4.7-4.11, incl. p_S -> 3.19 MPa and
T_Po +2.5 K in case 1) are ALL reproduced by G, and cases 2-4 are NOT reproduced by A: the
dissertation's isolated-SG runs used the valve law with fixed feedwater, not m_Si = m_So.
H reproduces every length and T_Po sign statement and the case-4 pressure drop; being
mass-conserving its pressure returns to p_S0 in cases 1-3 (fixed valve + fixed feedwater
force m_So = m_Si0 at any steady state), so the pressure statements of those cases, and the
3.19 MPa, only hold for the non-conservative 2016 model. With h_o integrated the isolated SG has one
zero eigenvalue (conserved inventory under "follow"), all others negative -- the 2016 code
froze h_o to remove that neutral mode, not an instability. Neglecting dgamma/dp (Table 3.2)
drifts 3 kg of inventory in case 1 and moves the final state by ~0.07 m of L2/L3 along the
neutral manifold; hence void_dp_term=True is the default. `compute()` is used by the tests.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from smrsim import SG_DISSERTATION_B1, SG_MATLAB_2016, SteamGenerator
from smrsim.steam_generator import valve_feedback

T_END, T_STEP = 300.0, 20.0
_B1 = SG_DISSERTATION_B1.with_(void_dp_term=False)  # Table 3.2 form, for the comparison
VARIANTS = {  # name: (params, feedwater mode)
    "A 2016 path, ho frozen": (SG_MATLAB_2016, "follow"),
    "B 2016 path, ho integrated": (SG_MATLAB_2016.with_(freeze_ho=False), "follow"),
    "C frozen D, IAPWS": (_B1.with_(D_mode="frozen"), "follow"),
    "D live D (Table 3.2)": (_B1, "follow"),
    "E live D + dgamma/dp (default)": (_B1.with_(void_dp_term=True), "follow"),
    "F live D, weighted interfaces": (_B1.with_(interface_T="weighted"), "follow"),
    "G 2016 path, fixed feedwater": (SG_MATLAB_2016, "fixed"),
    "H live D + dgamma/dp, fixed feedwater": (_B1.with_(void_dp_term=True), "fixed"),
}
CASES = {  # name: dict of step sizes for valve_feedback
    "T_Pi +2.9C": dict(dT_Pi=2.9),
    "m_P +7 kg/s": dict(dm_P=7.0),
    "T_Si +1.5C": dict(dT_Si=1.5),
    "valve +1%": dict(dC_L="1%"),
}
# Sec. 4.2.1-4.2.4 statements (signs of the final changes) and the two quoted numbers
EXPECT = {
    "T_Pi +2.9C": dict(L3=+1, L2=-1, p_S=+1, T_Po=+1, p_S_end_MPa=3.19, dT_Po=2.5),
    "m_P +7 kg/s": dict(L3=+1, L2=-1, p_S=+1),
    "T_Si +1.5C": dict(L1=-1, L2=+1, p_S=-1, T_Po=+1),
    "valve +1%": dict(L1=-1, L2=-1, L3=+1, p_S=-1, T_Po=-1),
}


def run_case(sg, x0, u0, case, feedwater="follow", t_end=T_END, dt_out=0.25):
    C_L = u0[1] / x0[2]
    kw = dict(CASES[case])
    if kw.get("dC_L") == "1%":
        kw["dC_L"] = 0.01 * C_L
    fb = valve_feedback(
        C_L, u0[2], u0[3], u0[4], step_at=T_STEP, feedwater=feedwater, m_Si0=u0[0], **kw
    )
    t, X = sg.simulate(x0, t_end=t_end, dt_out=dt_out, feedback=fb, rtol=1e-8)
    U = np.array([fb(ti, xi) for ti, xi in zip(t, X)])
    return t, X, U


def summarize(sg, t, X, U, x0):
    o0 = sg.outputs(x0, U[0])
    oe = sg.outputs(X[-1], U[-1])
    L3 = sg.p.L - X[:, 0] - X[:, 1]
    inv = np.array([sg.outputs(X[i], U[i])["m_S_inventory"] for i in range(0, len(t), 8)])
    return dict(
        dL1=X[-1, 0] - x0[0],
        dL2=X[-1, 1] - x0[1],
        dL3=L3[-1] - L3[0],
        p_S_end=X[-1, 2],
        dp_S=X[-1, 2] - x0[2],
        dp_S_extremum=(X[:, 2] - x0[2])[np.argmax(np.abs(X[:, 2] - x0[2]))],
        dh_o=X[-1, 3] - x0[3],
        dT_Po=oe["T_Po"] - o0["T_Po"],
        dT_So=oe["T_So"] - o0["T_So"],
        L1_extremum=X[:, 0].max() - x0[0]
        if X[:, 0].max() - x0[0] > x0[0] - X[:, 0].min()
        else X[:, 0].min() - x0[0],
        inventory_drift=inv.max() - inv.min(),
        inventory0=inv[0],
        Q_end=oe["Q_total"],
    )


def eigenvalues(sg, x0, u0):
    J = sg.jacobian(x0, u0)
    if sg.p.freeze_ho:
        keep = [k for k in range(10) if k != 3]
        J = J[np.ix_(keep, keep)]
    ev = np.linalg.eigvals(J)
    return ev[np.argsort(-ev.real)]


def compute(variants=None, cases=None):
    variants = VARIANTS if variants is None else {k: VARIANTS[k] for k in variants}
    cases = list(CASES) if cases is None else cases
    out = {"variants": {}, "eig": {}}
    for vname, (params, feedwater) in variants.items():
        sg = SteamGenerator(params)
        x0, u0 = sg.steady_state()
        if params.D_mode == "frozen":
            sg.freeze_D(x0, u0)
        res = {"x0": x0, "u0": u0, "cases": {}}
        for case in cases:
            t, X, U = run_case(sg, x0, u0, case, feedwater)
            r = summarize(sg, t, X, U, x0)
            r["traj"] = (t, X)
            res["cases"][case] = r
        out["variants"][vname] = res
        out["eig"][vname] = eigenvalues(sg, x0, u0)
    return out


def check_expectations(r, case, p_S_from="end"):
    """Return dict statement -> bool for the Sec. 4.2 statements applicable to `case`.

    p_S_from="extremum" judges the pressure statement on the largest transient excursion
    instead of the end value (for the mass-conserving model with fixed feedwater, whose
    end pressure returns to p_S0 and whose end residual is numerical noise)."""
    e = EXPECT[case]
    ok = {}
    for key, sign in e.items():
        if key in ("p_S_end_MPa", "dT_Po"):
            continue
        if key == "p_S":
            val = r["dp_S"] if p_S_from == "end" else r["dp_S_extremum"]
        else:
            val = r["d" + key]
        ok[f"{key} {'up' if sign > 0 else 'down'}"] = np.sign(val) == sign
    if "p_S_end_MPa" in e:
        ok[f"p_S -> {e['p_S_end_MPa']} MPa (+-0.03)"] = (
            abs(r["p_S_end"] / 1e6 - e["p_S_end_MPa"]) < 0.03
        )
    if "dT_Po" in e:
        ok[f"T_Po +{e['dT_Po']} K (+-1)"] = abs(r["dT_Po"] - e["dT_Po"]) < 1.0
    return ok


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = compute()
    cols = ("dL1", "dL2", "dL3", "dp_S", "dh_o", "dT_Po", "dT_So", "L1_extremum", "inventory_drift")
    for vname, v in res["variants"].items():
        x0 = v["x0"]
        print(
            f"\n{vname}: x0 L = {x0[0]:.3f} {x0[1]:.3f} {22.25 - x0[0] - x0[1]:.3f} m, "
            f"p_S {x0[2] / 1e6:.4f} MPa, h_o {x0[3] / 1e3:.1f} kJ/kg"
        )
        print("  " + f"{'case':12s}" + "".join(f"{c:>13s}" for c in cols))
        for case, r in v["cases"].items():
            vals = [
                r["dL1"],
                r["dL2"],
                r["dL3"],
                r["dp_S"] / 1e6,
                r["dh_o"] / 1e3,
                r["dT_Po"],
                r["dT_So"],
                r["L1_extremum"],
                r["inventory_drift"],
            ]
            print("  " + f"{case:12s}" + "".join(f"{x:13.4f}" for x in vals))
        print("  units: m, m, m, MPa, kJ/kg, K, K, m, kg  (end values at 300 s, steps at 20 s)")
    for vname in VARIANTS:
        print(f"\nSec. 4.2 statements, {vname}:")
        for case, r in res["variants"][vname]["cases"].items():
            ok = check_expectations(r, case)
            print(
                f"  {case:12s} " + ", ".join(f"{k}: {'OK' if v else 'NO'}" for k, v in ok.items())
            )
    print("\nEigenvalues of d(rhs)/dx at 100 % (1/s), sorted by real part:")
    for vname in (
        "A 2016 path, ho frozen",
        "B 2016 path, ho integrated",
        "D live D (Table 3.2)",
        "E live D + dgamma/dp (default)",
    ):
        ev = res["eig"][vname]
        s = ", ".join(
            f"{e.real:.3g}" + (f"{e.imag:+.2g}j" if abs(e.imag) > 1e-9 else "") for e in ev
        )
        print(f"  {vname:30s} {s}")

    fig, axes = plt.subplots(4, 4, figsize=(16, 12), sharex=True)
    show = [
        "A 2016 path, ho frozen",
        "E live D + dgamma/dp (default)",
        "G 2016 path, fixed feedwater",
        "H live D + dgamma/dp, fixed feedwater",
    ]
    styles = {show[0]: "k--", show[1]: "r--", show[2]: "k", show[3]: "r"}
    for i, case in enumerate(CASES):
        for vname in show:
            v = res["variants"][vname]
            t, X = v["cases"][case]["traj"]
            x0 = v["x0"]
            L3 = 22.25 - X[:, 0] - X[:, 1]
            ys = (
                X[:, 0] - x0[0],
                X[:, 1] - x0[1],
                L3 - (22.25 - x0[0] - x0[1]),
                (X[:, 2] - x0[2]) / 1e6,
            )
            for j, y in enumerate(ys):
                axes[i, j].plot(t, y, styles[vname], lw=1.8, label=vname)
        for j, lab in enumerate(
            ("L1 - L1_0 [m]", "L2 - L2_0 [m]", "L3 - L3_0 [m]", "p_S - p_S0 [MPa]")
        ):
            axes[i, j].grid(True)
            axes[i, j].set_ylabel(lab)
        axes[i, 0].set_title(case, loc="left")
    for j in range(4):
        axes[3, j].set_xlabel("time [s]")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Isolated SG, valve closed in (m_So = C_L p_S): 2016 path (black) vs full model "
        "(red); dashed = m_Si follows m_So, solid = fixed feedwater"
    )
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "validate_sg_full.png")
    fig.savefig(out, dpi=110)
    print("\nplot:", out)


if __name__ == "__main__":
    main()
