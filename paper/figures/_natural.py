"""Shared by make_natural_rho.py / make_natural_valve.py / make_natural_tfw.py /
make_natural_heater.py: the natural response of the coupled plant, three variants overlaid as
deviations from the initial steady state (figure plan Q2: power and flow in % of the
initial value, temperatures in K, pressures in kPa, lengths in m).

Source: validation/validate_plant_natural.py `run_case`. The BLACK line in a panel is the
stored run of the original Simulink model of the 2016 study, the same quantity as a deviation
from its own initial state (reference/arda2016_simulink_runs.csv through
validate_plant_stored_runs.load; the user's Q36 (c), DECISIONS 2026-11-28, later (12)). It
takes the place of the markers that the figures had until 2026-11-28 (filled: the end states of
PNE 2016 Table 5; open: changes read off the 2016 figures), which are gone: the stored run is
what the table and the figures of 2016 were made from. The 2016 variant of this paper lets the
feedwater follow the steam flow; the stored run has the feedwater flow rate held.

Where a panel carries two channels the line style is the CHANNEL (stated in the panel's
legend), not a model option. Panel (b) draws the core outlet temperature and the primary
temperature at the steam generator outlet, the two that the stored runs hold in every case
(until 2026-11-28 it drew the riser and the downcomer temperature, which follow them through
the two transport lags).
"""

import style as st
import validate_plant_natural as v
import validate_plant_stored_runs as vsr
from matplotlib.lines import Line2D

from smrsim import Plant

STORED = dict(color="k", lw=0.8, zorder=4)  # the stored run of the 2016 study
# W70 (a), DECISIONS 2026-11-29, later (the Claude app): was "2016 study", too near "2016"
STORED_LABEL = "Simulink (2016)"  # its stored run; the caption says so


def run(case):
    return {
        name: v.run_case(name, case, Plant(v.DESIGNS[name]).steady_state()) for name in v.DESIGNS
    }


def stored(case):
    """(t, channels) of one stored run of the 2016 study."""
    runs = vsr.load()
    return runs["t"], runs[case]


def channel(r, key):
    """(t, deviation) of one channel of a run_case result."""
    x, x0, ch, o0 = r["x"], r["x0"], r["ch"], r["o0"]
    if key == "P":
        return r["t"], 100.0 * (x["P"] / x0["P"] - 1.0)
    if key == "m_C":
        return ch["t"], 100.0 * (ch["m_C"] / o0["m_C"] - 1.0)
    if key in ("p_S", "p_P"):
        return r["t"], (x[key] - x0[key]) / 1e3
    if key in ("L3", "m_su", "P_m"):
        return ch["t"], (ch[key] - o0[key]) / (1e6 if key == "P_m" else 1.0)
    return r["t"], x[key] - x0[key]  # T_C2, T_P1, T_F, L1, L2


def stored_channel(s, key):
    """(t, deviation) of one channel of a stored run, in the units of `channel`."""
    t, y = s[0], s[1][key]
    if key in ("P", "m_C"):
        return t, 100.0 * (y / y[0] - 1.0)
    if key in ("p_S", "p_P"):
        return t, (y - y[0]) / 1e3
    return t, y - y[0]  # T_C2, T_P1, L2, L3


YLABEL = {
    "P": r"$\Delta P$ [%]",
    "m_C": r"$\Delta \dot{m}_C$ [%]",
    "p_S": r"$\Delta p_S$ [kPa]",
    "p_P": r"$\Delta p_P$ [kPa]",
    "T": r"$\Delta T$ [K]",
    "L": r"$\Delta L_k$ [m]",
    "m_su": r"$\dot{m}_{su}$ [kg/s]",
}


def plot(ax, res, key, ls="-", label=False, s=None):
    """One channel of the three variants and, with `s`, of the stored run of 2016."""
    for name, r in res.items():
        ax.plot(*channel(r, key), ls, color=st.COLOR[name], label=st.LABEL[name] if label else None)
    if s is not None:
        ax.plot(*stored_channel(s, key), ls, label=STORED_LABEL if label else None, **STORED)


def pair_legend(ax, labels, loc="best", **kw):
    h = [Line2D([], [], color="k", ls=ls, lw=1.0) for ls in ("-", "--")]
    ax.legend(h, labels, loc=loc, **kw)


def six_panels(case, name_out, legend_panel=0, legend=None, pair_b=None, pair_f=None):
    """The 2 x 3 layout of the reactivity, valve and feedwater-temperature steps. The legend of
    the lines stands in panel (a) unless `legend_panel` names another (0 to 5, row by row);
    `legend`, `pair_b` and `pair_f` are the legend arguments (place, columns) of that legend
    and of the two channel legends of panels (b) and (f), each chosen clear of the lines."""
    res = run(case)
    s = stored(case)
    fig, ax = st.figure(2, 3, width=st.W2)
    a = ax.flat
    plot(a[0], res, "P", label=True, s=s)
    plot(a[1], res, "T_C2", s=s)
    plot(a[1], res, "T_P1", "--", s=s)
    plot(a[2], res, "m_C", s=s)
    plot(a[3], res, "p_S", s=s)
    plot(a[4], res, "p_P", s=s)
    plot(a[5], res, "L2", s=s)
    plot(a[5], res, "L3", "--", s=s)
    for p, tag, k in zip(a, "abcdef", ("P", "T", "m_C", "p_S", "p_P", "L")):
        st.panel(p, f"({tag})", ylabel=YLABEL[k])
    for p in ax[-1]:
        p.set_xlabel("time [s]")
    a[legend_panel].legend(*a[0].get_legend_handles_labels(), **(legend or {}))
    pair_legend(a[1], [r"$T_{C2}$", r"$T_{P1}$"], **(pair_b or {}))
    pair_legend(a[5], [r"$L_2$", r"$L_3$"], **(pair_f or {}))
    st.save(fig, name_out)
    return res
