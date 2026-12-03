"""Figure 4, `sg_profile`: the SG axial temperature profile at 100 %, one panel per variant.

Source: validation/validate_plant_steady.py (2016), validate_plant_dca.py Sec. 2,
validate_plant_us460.py Sec. 2 -- `sg_profile()`, the plot-only terminal mode on all three.
Markers [P]: T_hot / T_cold / T_So (and T_fw) as printed (dissertation Table 4.3; the FSAR
design points via smrsim.design_points). Line style here is the STREAM (solid primary,
dotted tube metal, dashed secondary), not a model option.
"""

import style as st
import validate_plant_dca as v_dca
import validate_plant_steady as v_2016
import validate_plant_us460 as v_us

T43 = v_2016.TABLE_4_3
PRINTED = {  # at z = 0 (T_cold, T_fw) and at z = L (T_hot, T_So)
    "2016": ((T43["T_DR [C]"],), (T43["T_HL [C]"], T43["T_So [C]"])),
    "DCA2020": ((v_dca.DP.T_cold, v_dca.DP.T_fw), (v_dca.DP.T_hot, v_dca.DP.T_So)),
    "US460": ((v_us.DP.T_cold, v_us.DP.T_fw), (v_us.DP.T_hot, v_us.DP.T_So)),
}


def main():
    prof = {
        "2016": v_2016.sg_profile(mode="terminal"),
        "DCA2020": v_dca.sg_profile(),
        "US460": v_us.sg_profile(),
    }
    fig, ax = st.figure(1, 3, width=st.W2, height=62 * st.MM, sharey=True)
    for a, tag, (name, (z, T_p, T_m, T_s)) in zip(ax[0], "abc", prof.items()):
        c = st.COLOR[name]
        a.plot(z, T_p, "-", color=c, label="primary")
        a.plot(z, T_m, ":", color=c, label="tube metal")
        a.plot(z, T_s, "--", color=c, label="secondary")
        for zz in z[[2, 3]]:  # the two region boundaries
            a.axvline(zz, color=st.GREY, lw=0.4)
        lo, hi = PRINTED[name]
        a.plot([0.0] * len(lo), lo, **st.REF_P)
        a.plot([z[-1]] * len(hi), hi, **st.REF_P)
        st.panel(a, f"({tag}) {st.LABEL[name]}", xlabel="tube length [m]")
        a.legend(loc="best")
    ax[0, 0].set_ylabel(r"temperature [$^\circ$C]")
    st.save(fig, "sg_profile")


if __name__ == "__main__":
    main()
