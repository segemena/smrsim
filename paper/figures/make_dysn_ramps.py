"""Figure 13, `dysn_ramps`: DCA-2020 on the three 2500-s ramps of Fakhraei et al. (2024).

Source: validation/validate_plant_dca_dysn.py `run` (their assignment: feedwater as an
input). Solid = the shipped coefficient set, dashed = their BOC set (the alternative).
Markers [F] (open: read off their Figs. 11 / 13 / 15 at 500 / 1500 / 2500 s, deviations from
each code's own initial value): circles RELAP5, squares DYSN. The flow row is where the
fixed-height hypothesis is tested: with matched coefficients, the reactivity-ramp flow
falls too far and the feedwater-ramp flows fall where the comparator codes rise.
"""

import style as st
import validate_plant_dca_dysn as v

ROWS = (  # trace key, time key, y label, {marker key: read time [s]}
    ("dP", "t", r"$\Delta P$ [MW]", {"dP_500": 500.0, "dP_1500": 1500.0, "dP_2500": 2500.0}),
    ("dT_HL", "t", r"$\Delta T_{HL}$ [K]", {"dTout": 1500.0}),
    ("dm_C", "ts", r"$\Delta \dot{m}_C$ [kg/s]", {"dmC_500": 500.0, "dmC_1500": 1500.0}),
)
CODE_MARKER = {"RELAP5": "o", "DYSN": "s"}
LINE = {"shipped": st.SHIPPED, "DYSN BOC set": st.ALTERNATIVE}


def main():
    fig, ax = st.figure(3, 3, width=st.W2, sharex=True)
    c = st.COLOR["DCA2020"]
    for j, case in enumerate(v.CASES):
        res = {s: v.run(s, case) for s in v.SETS}
        for i, (key, tkey, _, marks) in enumerate(ROWS):
            for s, r in res.items():
                ax[i, j].plot(r[tkey], r[key], LINE[s], color=c, label=s if s != "shipped" else
                              "shipped set")  # fmt: skip
            for code, mk in CODE_MARKER.items():
                pts = [
                    (t, v.FIG[case][code][k]) for k, t in marks.items() if k in v.FIG[case][code]
                ]
                if pts:
                    ax[i, j].plot(*zip(*pts), **{**st.REF_F, "marker": mk}, label=code)
    tags = iter("abcdefghi")
    for i, row in enumerate(ROWS):
        for j, case in enumerate(v.CASES):
            st.panel(ax[i, j], f"({next(tags)})" + (f" {case}" if i == 0 else ""),
                     ylabel=row[2] if j == 0 else None)  # fmt: skip
    for a in ax[-1]:
        a.set_xlabel("time [s]")
    ax[0, 1].legend(loc="lower center")
    st.save(fig, "dysn_ramps")


if __name__ == "__main__":
    main()
