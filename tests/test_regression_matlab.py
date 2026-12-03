"""Regression: re-run the MATLAB-vs-port comparisons and assert max rel. deviation < 1e-4.

These import validation/validate_*.py (kept as the human-readable report generators) and
run only the parts needed for the assertion (no BDF runs, no plots). Run time ~30 s.
"""

import numpy as np
import pytest

# audit C4 (2026-09-03): two of the transcriptions below (validate_plant_matlab,
# validate_pressurizer) use pyXSteam as the independent IF97 source, a dev extra; without it
# this module must skip at collection instead of erroring the whole suite. The
# transcriptions stay in validation/ on purpose: a validation reference never imports from
# the module under test (review R5) and lives beside the report it generates.
pytest.importorskip("pyXSteam", reason="pyXSteam (dev extra) is the 2016 code's steam table")

from validation import (
    validate_core,
    validate_plant_matlab,
    validate_plant_steady,
    validate_pressurizer,
    validate_sg_full,
    validate_sg_matlab,
    validate_sg_steady,
)

TOL = 1e-4


def test_sg_2016_constants_transcribed_twice_agree():
    """The literal `ind` matrix and initial state of the 2016 code are typed once in
    smrsim.steam_generator (used by D_mode='matlab_ind') and once, independently, in
    validation/validate_sg_matlab.py (the reference). A typo in either shows up here entry
    by entry, instead of being cancelled by comparing the code against a copy of itself
    (review 2026-08-25, R5)."""
    from smrsim.steam_generator import _IND_2016, _L_2016, _X0_2016_US

    assert np.array_equal(validate_sg_matlab.IND_2016, _IND_2016)
    assert validate_sg_matlab.X0_2016_US == _X0_2016_US
    assert validate_sg_matlab.L_FT == _L_2016


@pytest.mark.regression
def test_core_matches_reactor_core_code_3():
    r = validate_core.compute(with_bdf=False)
    worst = max(r["rel"].values())
    assert worst < TOL, r["rel"]
    # since step 4 the MATLAB preset carries the code's own g and MW->Btu/s roundings, and
    # the match is at rounding level (was 4e-5, the size of the 3412000/3600 factor)
    assert worst < 1e-10, r["rel"]
    # final values reported in docs/STATUS_LOG.md (t = 130 s, +1 cent at 10 s)
    assert r["final_ref"]["P"] == pytest.approx(161.18, abs=0.01)
    assert r["final_B"]["P"] == pytest.approx(161.18, abs=0.01)


# PLANT_DISSERTATION coupled steady state as produced 2026-08-25 (commit of step 4b):
# self-generated CHANGE DETECTORS, not validation data. Table 4.3 agreement is the separate
# loose check in tests/test_plant.py.
PLANT_NOMINAL = dict(
    T_HL=290.2908,
    T_DR=244.8709,
    L1=2.9802,
    L2=18.0385,
    L3=1.2313,
    T_So=257.6381,
    m_C=707.7703,
    P_m=47.1830e6,
    superheat=21.9543,
)


def test_plant_steady_state_change_detector():
    """Coupled steady state, energy balance (P = Q_SG = m_So dh = m_C dh_primary), the lump-cp
    variant's 2 % imbalance, the 2016 offsets recovered, surge and turbine numbers."""
    res = validate_plant_steady.compute(envelope=False)
    n = res["nominal"]
    assert n["T_HL [C]"] == pytest.approx(PLANT_NOMINAL["T_HL"], abs=0.01)
    assert n["T_DR [C]"] == pytest.approx(PLANT_NOMINAL["T_DR"], abs=0.01)
    assert n["L1 [m]"] == pytest.approx(PLANT_NOMINAL["L1"], abs=2e-3)
    assert n["L2 [m]"] == pytest.approx(PLANT_NOMINAL["L2"], abs=5e-3)
    assert n["L3 [m]"] == pytest.approx(PLANT_NOMINAL["L3"], abs=5e-3)
    assert n["T_So [C]"] == pytest.approx(PLANT_NOMINAL["T_So"], abs=0.05)
    assert n["m_C [kg/s]"] == pytest.approx(PLANT_NOMINAL["m_C"], abs=0.1)
    assert n["P_m [MW]"] * 1e6 == pytest.approx(PLANT_NOMINAL["P_m"], rel=1e-3)
    assert n["superheat [K]"] == pytest.approx(PLANT_NOMINAL["superheat"], abs=0.05)
    en = res["energy"]
    for key in (
        "Q_SG (primary rows) [MW]",
        "m_So (h_o - h_i) [MW]",
        "m_C (h(T_HL) - h(T_DR)) [MW]",
    ):
        assert en[key] == pytest.approx(en["P [MW]"], rel=1e-6), key
    assert res["lump_cp"]["Q_SG [MW]"] / res["lump_cp"]["P [MW]"] == pytest.approx(1.0196, abs=2e-3)
    off = res["offsets"]
    assert off["T_P1 - T_Po at the 2016 SG state [F]"] == pytest.approx(7.3946, abs=0.02)
    assert off["tau_HL = m_HL/m_C [s]"] == pytest.approx(10.136, abs=0.01)
    assert off["tau_DR = m_DR/m_C [s]"] == pytest.approx(30.822, abs=0.02)
    sg = res["surge"]
    assert sg["ratio core V_C theta(T_C1) / 2016"] == pytest.approx(1.0, abs=0.015)
    assert sg["ratio riser"] == pytest.approx(1.0, abs=0.015)
    assert sg["ratio downcomer"] == pytest.approx(1.0, abs=0.015)
    assert sg["ratio SG (P1+P2+P3)/2016"] == pytest.approx(1.067, abs=0.02)
    tc = res["turbine_c1"]
    assert tc["h_c [kJ/kg]"] == pytest.approx(2225.5, abs=0.5)
    assert tc["x"] == pytest.approx(0.7793, abs=1e-3)
    assert tc["P_m at 71.25 kg/s [MW]"] == pytest.approx(47.60, abs=0.02)


@pytest.mark.regression
def test_plant_envelope_wall():
    """Constant steam pressure: coupled three-region steady states exist at 50 % and 90 %
    steam demand and not at 105 % with reactor power capped at 100 % (step4-plant.md Q9, 4b)."""
    for f in (0.5, 0.9):
        r = validate_plant_steady.envelope_point(
            validate_plant_steady.Plant(validate_plant_steady.PLANT_DISSERTATION), f, "constant_p"
        )
        assert r["L3 [m]"] > 0.5 and r["Q_SG [MW]"] == pytest.approx(f * 160.0, rel=1e-6)
    with pytest.raises(RuntimeError):
        validate_plant_steady.envelope_point(
            validate_plant_steady.Plant(validate_plant_steady.PLANT_DISSERTATION),
            1.05,
            "constant_p",
        )


@pytest.mark.regression
def test_plant_matches_complete_model_code_3():
    """PLANT_MATLAB_2016 (Euler 5 ms, lagged surge) vs the verbatim Complete_Model_Code_3.m
    loop on pyXSteam, 300 s, four cases: every state to < 1e-4 absolute-relative and the
    response to the disturbance (deviation from each code's own undisturbed run) to < 1e-4
    of its amplitude. Achieved 2026-08-25: 4e-7 and <= 2e-5 (the residual is the 4e-7
    cp difference between the two IF97 implementations). ~2.5 min."""
    res = validate_plant_matlab.compute(with_bdf=False)
    for name, r in res["cases"].items():
        assert np.max(r["rel_abs"]) < 1e-6, (name, r["rel_abs"])
        assert np.max(r["rel_resp"]) < TOL, (name, r["rel_resp"])
    # response amplitudes of the reference (US units of the code), guard against silent changes
    a = res["cases"]["rho_ext +5 cents"]["resp_amplitude"]
    assert a[0] == pytest.approx(13.99, abs=0.05)  # P [MW]: prompt jump + feedback, 5 cents
    assert a[7] == pytest.approx(16.49, abs=0.05)  # p_S [psia]
    assert a[16] == pytest.approx(15.64, abs=0.05)  # p_P [psia] (falls: subcooled insurge)


# PRESSURIZER_DISSERTATION_C1 (the default: masses integrated, live properties), BDF, end of
# the Fig. 4.12 runs: (dp_end [MPa], dm_l [kg]). Generated 2026-08-25 (commit after review
# item C5) -- self-generated CHANGE DETECTORS, not validation data: no reference exists for
# the full model (review R7c). The 2016-form reference values are asserted separately.
FULL_MODEL_ENDS = {
    "heater": (0.117998, -1.247),
    "insurge": (-0.147594, 226.689),
    "outsurge": (-0.355833, -220.679),
    "spray": (-0.632483, 230.766),
}


@pytest.mark.regression
def test_pressurizer_matches_pressurizer2_m():
    res = validate_pressurizer.compute(with_bdf=False, with_full=True)
    for name, r in res["scenarios"].items():
        assert r["rel_abs"] < TOL, (name, r["rel_abs"])
        assert r["rel_resp"] < TOL, (name, r["rel_resp"])
    # end-of-run pressure changes (MPa) as recorded in docs/STATUS_LOG.md 2026-08-24
    ends = {k: v["dp_end_ref_MPa"] for k, v in res["scenarios"].items()}
    assert ends["heater"] == pytest.approx(0.1177, abs=1e-3)
    assert ends["insurge"] == pytest.approx(-0.1647, abs=1e-3)
    assert ends["outsurge"] == pytest.approx(-0.3383, abs=1e-3)
    assert ends["spray"] == pytest.approx(-0.6714, abs=1e-3)
    for name, (dp_end, dm_l) in FULL_MODEL_ENDS.items():
        r = res["scenarios"][name]
        assert r["dp_end_full_MPa"] == pytest.approx(dp_end, abs=2e-4), name
        assert r["dm_l_full_kg"] == pytest.approx(dm_l, abs=0.05), name
        assert r["dm_v_full_kg"] == pytest.approx(-dm_l, abs=0.05) or name != "heater"


@pytest.mark.regression
def test_steam_generator_matches_steam_generator_4_m():
    """2016 code path (D_mode='matlab_ind') vs the verbatim Steam_Generator_4.m Euler loop for
    the four Sec. 4.2 step cases: every state, absolute and relative to the response."""
    res = validate_sg_matlab.compute(with_bdf=False)
    for name, r in res["cases"].items():
        assert np.max(r["rel_abs"]) < TOL, (name, r["rel_abs"])
        assert np.max(r["rel_resp"]) < TOL, (name, r["rel_resp"])
    # response amplitudes of the reference (US units of the code), guard against silent changes
    a = res["cases"]["T_Pi +2.9C"]["resp_amplitude"]
    assert a[2] == pytest.approx(29.99, abs=0.05)  # pS +30 psia -> 3.31 MPa (diss. 4.2.1: 3.19)
    assert a[0] == pytest.approx(0.264, abs=0.005)


def test_steam_generator_steady_matches_new_m():
    """Heat-transfer helpers, profile arrays and primary energy rows vs New.m (App. B.2.1)."""
    r = validate_sg_steady.compute()
    assert r["rel_H_o"] < 1e-10 and r["rel_H_s"] < 1e-10
    assert r["rel_Tm"] < 1e-6
    assert r["rel_profile"] < 1e-10
    assert np.max(r["resid_primary"]) < TOL
    # the documented discrepancy: New.m's correlation-based secondary temperatures vs T(p,h)
    assert np.max(r["resid_metal"]) < 0.1
    assert np.max(r["resid_secondary"]) < 0.1


@pytest.mark.regression
def test_steam_generator_reproduces_dissertation_sec_4_2():
    """Sec. 4.2.1-4.2.4 statements (Figs. 4.7-4.11) with the valve closed in and FIXED
    feedwater: the 2016 code path reproduces all of them including the quoted numbers; the
    mass-conserving full model reproduces every sign statement and returns to p_S0."""
    G_name, H_name = "G 2016 path, fixed feedwater", "H live D + dgamma/dp, fixed feedwater"
    res = validate_sg_full.compute(variants=[G_name, H_name])
    for case, r in res["variants"][G_name]["cases"].items():
        assert all(validate_sg_full.check_expectations(r, case).values()), (case, r)
    p_S0 = res["variants"][H_name]["x0"][2]
    for case, r in res["variants"][H_name]["cases"].items():
        ok = validate_sg_full.check_expectations(r, case)
        ok.pop("p_S -> 3.19 MPa (+-0.03)", None)  # artifact of the non-conservative 2016 model
        if case != "valve +1%":
            # a fixed valve and fixed feedwater force m_So = m_Si0, i.e. p_S back to p_S0:
            # the pressure sign statements only apply to the non-conservative 2016 model
            ok = {k: v for k, v in ok.items() if not k.startswith("p_S")}
            assert abs(r["p_S_end"] - p_S0) < 2e3, (case, r["p_S_end"] - p_S0)
        assert all(ok.values()), (case, ok)
    # h_o integrated: one zero eigenvalue (neutral inventory mode), all others stable
    ev = res["eig"][H_name]
    assert abs(ev[0]) < 1e-6 and np.all(ev[1:].real < -0.05)
