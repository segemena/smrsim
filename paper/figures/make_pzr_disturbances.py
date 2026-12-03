"""Figure 7, `pzr_disturbances`: the isolated pressurizer, four 100-s pulses (20-120 s).

Source: validation/validate_components_dca_us460.py `run_pzr_tau` (the family over the
interface model). Solid = the shipped non-equilibrium vapour space (tau_c = 30 s [A]);
band = tau_c 10 .. 100 s; dashed = the equilibrium model (the alternative).
"""

import numpy as np
import style as st
import validate_components_dca_us460 as v


def main():
    fig, ax = st.figure(2, 2, width=st.W15)
    for name in v.DESIGNS:
        c = st.COLOR[name]
        fam = v.run_pzr_tau(name)["family"]
        for a, case in zip(ax.flat, v.PZR_CASES):
            t = fam[v.SHIPPED]["cases"][case]["t"]
            y = {k: 1e3 * f["cases"][case]["dp_P [MPa]"] for k, f in fam.items()}
            lo = np.minimum(y["tau_c 10 s"], y["tau_c 100 s"])
            hi = np.maximum(y["tau_c 10 s"], y["tau_c 100 s"])
            a.fill_between(t, lo, hi, color=c, alpha=0.22, lw=0)
            a.plot(t, y["equilibrium"], st.ALTERNATIVE, color=c)
            a.plot(t, y[v.SHIPPED], st.SHIPPED, color=c, label=st.LABEL[name])
    for a, tag, case in zip(ax.flat, "abcd", v.PZR_CASES):
        st.panel(a, f"({tag}) {case}", ylabel=r"$\Delta p_P$ [kPa]")
    for a in ax[-1]:
        a.set_xlabel("time [s]")
    ax[0, 0].legend(loc="best")
    st.save(fig, "pzr_disturbances")


if __name__ == "__main__":
    main()
