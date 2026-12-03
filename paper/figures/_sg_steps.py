"""Shared by make_sg_primary_steps.py / make_sg_secondary_steps.py (figures 8, 9): the
isolated SG under feedwater following, one column per case, one row per channel.

Source: validation/validate_components_dca_us460.py `run_sg` (the SG_PART2 cases). In the
length row the line style is the REGION (solid L1, dashed L2, dotted L3), not a model option.
"""

import style as st
import validate_components_dca_us460 as v
from matplotlib.lines import Line2D

I_L1, I_L2 = 0, 1
YLABEL = {
    "L": r"$\Delta L_k$ [m]",
    "p_S": r"$\Delta p_S$ [kPa]",
    "T_So": r"$\Delta T_{So}$ [K]",
    "T_Po": r"$\Delta T_{Po}$ [K]",
    "sh": "superheat [K]",
}


SYMBOL = {"T_Pi": r"$T_{Pi}$", "m_P": r"$\dot{m}_P$", "T_Si": r"$T_{Si}$", "C_L": r"$C_L$"}


def _title(case):
    """'T_Pi +3 K, follow' -> '$T_{Pi}$ +3 K'."""
    sym, size = case.split(",")[0].split(" ", 1)
    return f"{SYMBOL[sym]} {size}"


def draw(cases, name_out, superheat=False):
    rows = ["L", "p_S", "T_So", "T_Po"] + (["sh"] if superheat else [])
    width = st.W2 if len(cases) > 2 else st.W15
    fig, ax = st.figure(
        len(rows), len(cases), width=width, height=len(rows) * 38 * st.MM, sharex=True
    )
    for name in v.DESIGNS:
        res, c = v.run_sg(name), st.COLOR[name]
        for j, case in enumerate(cases):
            r = res["cases"][case]
            X, t, to = r["X"], r["t"], r["t_o"]
            ax[0, j].plot(t, X[:, I_L1] - X[0, I_L1], "-", color=c)
            ax[0, j].plot(t, X[:, I_L2] - X[0, I_L2], "--", color=c)
            ax[0, j].plot(t, r["dL3 [m]"], ":", color=c)
            ax[1, j].plot(t, 1e3 * r["dp_S [MPa]"], color=c, label=st.LABEL[name])
            ax[2, j].plot(to, r["T_So [C]"] - r["T_So [C]"][0], color=c)
            ax[3, j].plot(to, r["T_Po [C]"] - r["T_Po [C]"][0], color=c)
            if superheat:
                ax[4, j].plot(to, r["superheat [K]"], color=c)
    tags = iter("abcdefghijklmnopqrst")
    for i, k in enumerate(rows):
        for j, case in enumerate(cases):
            title = " " + _title(case) if i == 0 else ""
            st.panel(ax[i, j], f"({next(tags)}){title}", ylabel=YLABEL[k] if j == 0 else None)
    for a in ax[-1]:
        a.set_xlabel("time [s]")
    regions = [Line2D([], [], color="k", ls=ls, lw=1.0) for ls in ("-", "--", ":")]
    ax[0, 0].legend(
        regions,
        [r"$L_1$", r"$L_2$", r"$L_3$"],
        loc="center right",
        bbox_to_anchor=(0.99, 0.66),
        ncol=3,
        columnspacing=0.8,
    )
    ax[1, 0].legend(loc="best")
    st.save(fig, name_out)
