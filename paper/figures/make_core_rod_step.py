"""Figure 6, `core_rod_step`: the isolated core, rod steps of +5 / -5 cents at 20 s.

Source: validation/validate_components_dca_us460.py `run_core` (the shipped midpoint
moderator coefficient, solid) and `run_core_mtc` (the two envelope edges of each report,
the shaded band). DCA-2020 and US460 (figure plan Q1: no 2016 line).
"""

import numpy as np
import style as st
import validate_components_dca_us460 as v

CASES = ("+5 cents", "-5 cents")
KEYS = ("P", "T_F", "T_C2", "m_C")
YLABEL = (
    r"$\Delta P$ [%]",
    r"$\Delta T_F$ [K]",
    r"$\Delta T_{C2}$ [K]",
    r"$\Delta \dot{m}_C$ [%]",
)


def traces(r):
    X = r["X"]
    return {
        "P": (r["t"], r["P [%]"] - r["P [%]"][0]),
        "T_F": (r["t"], X[:, 2] - X[0, 2]),
        "T_C2": (r["t"], X[:, 4] - X[0, 4]),
        "m_C": (r["t_m"], 100.0 * (r["m_C [kg/s]"] / r["m_C0 [kg/s]"] - 1.0)),
    }


def main():
    fig, ax = st.figure(2, 2, width=st.W15)
    for name in v.DESIGNS:
        c = st.COLOR[name]
        mid, edges = v.run_core(name), v.run_core_mtc(name)
        for case in CASES:
            m = traces(mid["cases"][case])
            e = [traces(edges[k]["cases"][case]) for k in ("least negative", "most negative")]
            for a, k in zip(ax.flat, KEYS):
                lo, hi = np.minimum(e[0][k][1], e[1][k][1]), np.maximum(e[0][k][1], e[1][k][1])
                n = 5 if len(lo) > 2000 else 1  # thin the band (file size), not the line
                a.fill_between(m[k][0][::n], lo[::n], hi[::n], color=c, alpha=0.22, lw=0)
                a.plot(*m[k], color=c, label=st.LABEL[name] if case == CASES[0] else None)
    for a, tag, yl in zip(ax.flat, "abcd", YLABEL):
        st.panel(a, f"({tag})", ylabel=yl)
    for a in ax[-1]:
        a.set_xlabel("time [s]")
    ax[0, 0].legend(loc="best")
    st.save(fig, "core_rod_step")


if __name__ == "__main__":
    main()
