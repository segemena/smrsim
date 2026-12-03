"""Figure 5, `flow_ladder`: primary flow against power on the constant-T_avg program.

Source: validation/validate_plant_dca.py / validate_plant_us460.py Sec. 3
(`_coupled_ladder`: the coupled plant at the FSAR Table 5.1-2 rows, no other operating
point). Solid = the shipped Reynolds-dependent loop resistance; dashed = the same plant with
a constant R_p (R_p_b = 0, R_p as fitted at 100 %) at the same rows -- the column of Table
3c (paper1/tables/make_steady_state.py); until 2026-10-03 the dashed line was the
P^(1/3) law through the model's 100 % point, which the live-density head follows only
approximately (exponent 0.34 on these rows). Markers [P] = Table 5.1-2 (the 50 % row is the
fit of the exponent, the others are checks).
"""

import numpy as np
import style as st
import validate_plant_dca as v_dca
import validate_plant_us460 as v_us

from smrsim import PLANT_DCA2020, PLANT_US460, Plant


def _constant_rp(preset):
    return Plant(preset.with_(core=preset.core.with_(R_p_b=0.0)))


def main():
    T_avg = v_dca.FSAR_POINT["T_avg [C]"]
    rows = {
        "DCA2020": v_dca._coupled_ladder(Plant(PLANT_DCA2020), T_avg),
        "US460": v_us._coupled_ladder(Plant(PLANT_US460)),
    }
    const = {
        "DCA2020": v_dca._coupled_ladder(_constant_rp(PLANT_DCA2020), T_avg),
        "US460": v_us._coupled_ladder(_constant_rp(PLANT_US460)),
    }
    fig, ax = st.figure(1, 2, width=st.W15, height=58 * st.MM)
    for a, tag, (name, rr) in zip(ax[0], "ab", rows.items()):
        c = st.COLOR[name]
        rc = [q for r, q in zip(rr, const[name]) if "error" not in r and "error" not in q]
        rr = [r for r in rr if "error" not in r]
        f = np.array([r["f"] for r in rr]) * 100
        m = np.array([r["m"] for r in rr])
        a.plot(
            [q["f"] * 100 for q in rc],
            [q["m"] for q in rc],
            st.ALTERNATIVE,
            color=c,
            label=r"constant $R_p$",
        )
        a.plot(f, m, st.SHIPPED, color=c, label=r"$R_p(\dot m_C)$")
        a.plot(f, [r["m_fsar"] for r in rr], **st.REF_P, label="design data")
        st.panel(a, f"({tag}) {st.LABEL[name]}", xlabel="power [%]")
        a.legend(loc="best")
        for r in rr:
            print(name, f"{r['f'] * 100:5.0f} %  model {r['m']:7.2f}  printed {r['m_fsar']:7.2f}")
    ax[0, 0].set_ylabel("primary flow [kg/s]")
    st.save(fig, "flow_ladder")


if __name__ == "__main__":
    main()
