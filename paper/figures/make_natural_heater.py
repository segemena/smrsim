"""Figure S2, `natural_heater`: the uncontrolled plant, the heater pulse Q_h +100 kW, 20-120 s
(the held pressure). The black line in panels (a) and (c) = the stored run of the 2016 study
(reference/arda2016_simulink_runs.csv); the stored file has no surge flow rate, so panel (b)
has the three variants alone. Until 2026-11-28 the right column of `natural_tfw_heater` (the
user's Q35 (a), DECISIONS 2026-11-28, later (5)): the same three channels, in one row. The
feedwater-temperature step of that figure is `natural_tfw` now, with the six panels of the
other two steps.

Source: validation/validate_plant_natural.py `run_case("qh")` (_natural.py).
"""

import _natural as n
import style as st


def main():
    qh = n.run("qh")
    s = n.stored("qh")
    fig, grid = st.figure(1, 3, width=st.W2)
    ax = grid[0]
    n.plot(ax[0], qh, "p_P", label=True, s=s)
    n.plot(ax[1], qh, "m_su")
    n.plot(ax[2], qh, "P", s=s)
    for a, tag, key in zip(ax, "abc", ("p_P", "m_su", "P")):
        st.panel(a, f"({tag})", ylabel=n.YLABEL[key], xlabel="time [s]")
    # the open band between the held pressures of the 2016 variant and of the two later ones
    ax[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.62))
    st.save(fig, "natural_heater")


if __name__ == "__main__":
    main()
