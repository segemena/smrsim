"""The stored runs of the original Simulink model of the 2016 study, and the 2016 code against
them (reference/arda2016_simulink_runs.csv; validation/validate_plant_stored_runs.py; paper 1,
the Limitations and Supplementary S4; DECISIONS 2026-11-28, later (13) and later (14)).

- The data file (fast, no run): its columns and its grid; the four runs start from one state
  and rest before the step.
- Falsifiable (fast): the file is the source of Table 5 of the 2016 paper. The changes of the
  stored reactivity and feedwater-temperature runs at 300 s are the changes that the table
  prints (its new-model column less its initial column), all 18 within two units of the last
  printed digit. A wrong run, a wrong unit or a wrong channel in the file would break it. And
  the 70.8 kg/s that the 2016 text prints as the feedwater flow rate is the stored STEAM flow.
- Falsifiable (fast): the saturation temperature of the pressurizer of the original model, a
  linear fit, is 54 deg F below the steam-table value at 1800 psia.
- Falsifiable (regression, five 300-s BDF runs): the 2016 code with the valve law and the
  feedwater flow held returns the stored runs over the whole 300 s, each of the 36 channels
  outside the four named ones within 4 % of the largest stored excursion and at least 30 of
  them within 2 % (32 on 2026-11-28). With the step that the 2016 paper prints, 7.425 K, the
  feedwater case is 10 to 13 % short in every channel (the bounds of the test: 8 and 15 %):
  the stored run had the step of 15 deg F.
- Falsifiable (regression, no further run): the two things that the code does not return.
  The pressure equation of the original model, driven by the temperatures of the code, gives
  the stored pressurizer pressure within 2 % in all four cases, and with either of its two
  differences from the script removed it does not in the cases that the difference carries.
  The stored primary temperature at the steam generator outlet of the heater pulse is 2.9 to
  3.0 times the code's at every time.
- The turbine of the original model (paper 1, Eq. (S3); the user's Q41 (a), DECISIONS
  2026-11-30, later (3)). Falsifiable from the data file alone (fast): the stored steam
  enthalpy and the stored mechanical power of the feedwater run are the fits of the model on
  every sample. Falsifiable against the steam tables, without smrsim (fast): the turbine
  equation of paper 1 on the same stored inlet falls by 0.41 MW where the stored power rises
  by 0.10 MW, and the coefficient of the enthalpy in the entropy fit is 9.6 times 1/T, with
  which the same fits fall by 0.40 MW. Regression (one more 300-s run): the fits on the run
  of the 2016 code with the feedwater held return the stored mechanical power, and on the run
  of the 2016 variant of paper 1 they give a rise where its turbine equation gives a fall.
  The numbers that paper 1 prints are held to their printed digits here; those tests are
  change detectors of the print.

A check of the code against the stored runs of the model that made the printed results of
2016, not a validation.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
import validate_plant_stored_runs as v  # noqa: E402
from validate_plant_full import TABLE_5  # noqa: E402

# the channels of a run in the file, and those that the feedwater run has besides
RUN = {"P", "T_F", "T_C1", "T_C2", "m_C", "rho", "L1", "L2", "p_S", "T_P1", "p_P", "P_m", "L3"}
TSI_ONLY = {"m_So", "T_HL", "T_DR", "h_o", "T_M2"}
# Table 5 key -> (channel of the file, factor to the unit of the table, last printed digit)
TABLE_ROWS = {
    "P [MW]": ("P", 1e-6, 0.01),
    "T_F [C]": ("T_F", 1.0, 0.1),
    "T_C2 [C]": ("T_C2", 1.0, 0.01),
    "m_C [kg/s]": ("m_C", 1.0, 0.1),
    "L1 [m]": ("L1", 1.0, 0.001),
    "L2 [m]": ("L2", 1.0, 0.01),
    "L3 [m]": ("L3", 1.0, 0.001),
    "p_S [MPa]": ("p_S", 1e-6, 0.001),
    "T_P1 [C]": ("T_P1", 1.0, 0.01),
}


@pytest.fixture(scope="module")
def stored():
    return v.load()


# ------------------------------------------------------------------ the data file (fast)
def test_file_has_the_four_runs_on_one_grid(stored):
    t = stored["t"]
    assert t[0] == 0.0 and t[-1] == 300.0 and len(t) == 1081
    steps = np.round(np.diff(t), 6)
    assert set(steps[t[1:] <= 60.0]) == {0.1} and set(steps[t[1:] > 60.0]) == {0.5}
    for case in v.CASES:
        assert set(stored[case]) == RUN | (TSI_ONLY if case == "tsi" else set()), case
        for channel, series in stored[case].items():
            assert len(series) == len(t) and np.all(np.isfinite(series)), (case, channel)


def test_runs_start_from_one_state_and_rest_before_the_step(stored):
    before = stored["t"] < v.T_STEP - 1e-9
    first = stored["rho5c"]
    for case in v.CASES:
        for channel in RUN:
            series = stored[case][channel]
            assert series[0] == first[channel][0], (case, channel)
            scale = max(abs(series[0]), 1e-3)
            assert np.abs(series[before] - series[0]).max() < 1e-6 * scale, (case, channel)
    assert first["P"][0] == pytest.approx(160.07e6, rel=1e-4)  # the initial power of Table 5
    assert first["L1"][0] + first["L2"][0] + first["L3"][0] == pytest.approx(v.L_SG)


@pytest.mark.parametrize("case", ["rho5c", "tsi"])
def test_stored_runs_are_the_source_of_table_5(stored, case):
    """The changes at 300 s against the printed changes of the new-model column."""
    for key, (channel, factor, digit) in TABLE_ROWS.items():
        printed = TABLE_5[case][key] - TABLE_5["initial"][key]
        series = stored[case][channel]
        assert (series[-1] - series[0]) * factor == pytest.approx(printed, abs=2 * digit), key


def test_the_printed_feedwater_flow_rate_is_the_stored_steam_flow_rate(stored):
    """PNE 2016 Sec. 8.2.2 prints 70.8 kg/s as the new equilibrium of the FEEDWATER flow rate.
    The feedwater flow rate of the original model is a held input; its stored steam flow rate
    goes from 71.28 to 70.79 kg/s."""
    steam = stored["tsi"]["m_So"]
    assert steam[0] == pytest.approx(71.28, abs=0.005)
    assert round(steam[-1], 1) == 70.8
    assert (stored["tsi"]["P_m"][-1] - stored["tsi"]["P_m"][0]) / 1e6 == pytest.approx(
        0.096, abs=1e-3
    )


def test_saturation_temperature_of_the_original_pressurizer_is_a_low_fit():
    """Falsifiable against the steam tables: IAPWS-IF97 at 1800 psia."""
    from iapws import IAPWS97

    true = (IAPWS97(P=1800.0 * v.PSI / 1e6, x=0.0).T - 273.15) * 1.8 + 32.0
    assert true == pytest.approx(v.T_SAT_TRUE, abs=0.01)
    assert v._fits(1800.0)[0] == pytest.approx(true - 54.1, abs=0.1)
    # the three other fits are the steam-table values within 0.1 %
    f = IAPWS97(P=1800.0 * v.PSI / 1e6, x=0.0)
    g = IAPWS97(P=1800.0 * v.PSI / 1e6, x=1.0)
    _, hf, hg, vf = v._fits(1800.0)
    assert hf == pytest.approx(f.h / 2.326, rel=1e-3)
    assert hg == pytest.approx(g.h / 2.326, rel=1e-3)
    assert vf == pytest.approx(f.v / 0.0624279606, rel=1e-3)


# ------------------------------------------------- the turbine of the original model (fast)
def _expansion(p, h, m, eta=0.83, p_c=0.020):
    """Eq. (53) of paper 1 from IAPWS-IF97 directly, not through smrsim [MW]: the isentropic
    expansion from (p [Pa], h [J/kg]) to the condenser pressure [MPa] with the efficiency."""
    from iapws import IAPWS97

    inlet = IAPWS97(P=p / 1e6, h=h / 1e3)
    exhaust = IAPWS97(P=p_c, s=inlet.s)
    return eta * m * (inlet.h - exhaust.h) / 1e3


def test_fits_of_the_model_return_the_stored_enthalpy_and_mechanical_power(stored):
    """From the data file alone, on all 1081 samples and to the nine digits of the file: the
    stored steam enthalpy is 1236 Btu/lb less 0.13 per psi plus 0.6879 per deg F of the wall
    temperature of the boiling region, and the stored mechanical power is the turbine of
    paper 1, Eq. (S3), on the stored pressure, enthalpy and steam flow rate. With another
    coefficient of the enthalpy in the entropy fit the power is not returned."""
    run = stored["tsi"]
    h = run["h_o"] / v.BTU_LB
    assert h[0] == pytest.approx(v.TB_H0, abs=1e-6) and h[0] - h[-1] > 0.6
    assert np.abs(v.model_steam_enthalpy(run["p_S"], run["T_M2"]) - h).max() < 1e-5
    power, _ = v.model_turbine(run["p_S"], h, run["m_So"])
    assert np.abs(power - run["P_m"]).max() < 10.0  # [W] of 45 MW
    assert round(power[0] / 1e6, 3) == 45.384 and round(power[-1] / 1e6, 3) == 45.479
    other, _ = v.model_turbine(run["p_S"], h, run["m_So"], ds_dh=0.5 * v.TB_DS_DH)
    assert np.abs(other - run["P_m"]).max() > 1e5


def test_turbine_equation_of_the_paper_falls_on_the_stored_inlet(stored):
    """The stored mechanical power rises by 0.10 MW. Eq. (53) with the values of the 2016
    variant (0.83, 20 kPa) on the same stored inlet pressure, enthalpy and steam flow rate
    gives 47.210 and 46.799 MW, a fall of 0.41 MW (the printed digits of paper 1, S4.2)."""
    run = stored["tsi"]
    start, end = (_expansion(run["p_S"][i], run["h_o"][i], run["m_So"][i]) for i in (0, -1))
    assert round(start, 3) == 47.210 and round(end, 3) == 46.799
    assert round(end - start, 2) == -0.41
    assert round((run["P_m"][-1] - run["P_m"][0]) / 1e6, 2) == 0.10
    tb = v.turbine_stored(run)  # the same through smrsim
    assert tb["Eq. (53) P_m [MW]"] == pytest.approx((start, end), abs=1e-3)
    assert tb["specific work, fits [%]"] > 0.8 and tb["specific work, Eq. (53) [%]"] < -0.1


def test_entropy_fit_of_the_model_has_ten_times_the_enthalpy_coefficient(stored):
    """Falsifiable against the steam tables. At fixed pressure the entropy changes with the
    enthalpy by 1/T: 0.00105 Btu/lb/R per Btu/lb at the stored inlet state (955.5 R). The fit
    of the model has 0.01, 9.6 times that, so that its isentropic exhaust enthalpy changes
    six times as much as the steam enthalpy. Its pressure coefficient and its condenser
    constants are the steam-table values of 20 kPa within 8 and 2 %. With 1/T in the place
    of 0.01 the same fits give a fall of 0.40 MW."""
    from iapws import IAPWS97

    run = stored["tsi"]
    p, h = run["p_S"][0] / 1e6, run["h_o"][0] / 1e3  # [MPa], [kJ/kg]
    T_R = IAPWS97(P=p, h=h).T * 1.8
    assert T_R == pytest.approx(955.5, abs=0.1)
    slope = (IAPWS97(P=p, h=h + 1.0).s - IAPWS97(P=p, h=h - 1.0).s) / 2.0 / 1.8  # [1/R]
    assert slope == pytest.approx(1.0 / T_R, rel=1e-3)
    assert round(slope, 5) == 0.00105 and round(v.TB_DS_DH / slope, 1) == 9.6
    assert round(v.TB_HFG * v.TB_DS_DH / v.TB_SFG, 2) == 6.03
    with_p = (IAPWS97(P=p + 0.01, h=h).s - IAPWS97(P=p - 0.01, h=h).s) / 0.02  # per MPa
    assert v.TB_DS_DP == pytest.approx(with_p / 4.1868 * v.PSI / 1e6, rel=0.08)
    f, g = IAPWS97(P=0.020, x=0.0), IAPWS97(P=0.020, x=1.0)
    assert v.TB_HF == pytest.approx(f.h / 2.326, rel=0.02)
    assert v.TB_HFG == pytest.approx((g.h - f.h) / 2.326, rel=1e-3)
    assert v.TB_SF == pytest.approx(f.s / 4.1868, rel=0.02)
    assert v.TB_SFG == pytest.approx((g.s - f.s) / 4.1868, rel=0.01)
    start, end = v.turbine_stored(run)["fits with 1/T, P_m [MW]"]
    assert round(end - start, 2) == -0.40


# ------------------------------------------------- the code against the runs (regression)
@pytest.fixture(scope="module")
def res():
    return v.compute()


@pytest.mark.regression
def test_2016_code_with_held_feedwater_returns_the_stored_runs(res):
    distances = {
        (case, ch): d
        for case in v.CASES
        for ch, (d, *_) in res["runs"][case].items()
        if (case, ch) not in v.EXCEPTIONS
    }
    assert len(distances) == 36
    assert max(distances.values()) < 4.0, max(distances, key=distances.get)
    assert sum(d < 2.0 for d in distances.values()) >= 30
    for case, ch in v.EXCEPTIONS:  # and the four named ones are not returned
        assert res["runs"][case][ch][0] > 10.0, (case, ch)


@pytest.mark.regression
def test_stored_feedwater_run_has_the_step_of_15_deg_f(res):
    """With the printed 7.425 K every channel but the pressurizer pressure ends at 0.85 to 0.91
    of the stored change; with 15 deg F at 0.96 to 1.02. The two steps differ by 1.122."""
    for ch in v.CHANNELS:
        if ch == "p_P":
            continue
        d15, a15, b15, _ = res["runs"]["tsi"][ch]
        dpr, apr, bpr, _ = res["step"][ch]
        assert 0.96 < a15 / b15 < 1.02, ch
        assert 0.85 < apr / bpr < 0.91, ch
        assert 8.0 < dpr < 15.0 and d15 < 4.0, ch


@pytest.mark.regression
def test_pressure_equation_of_the_original_model_returns_the_stored_pressure(res):
    """The cause of the distance in the pressurizer pressure: with the two features of the
    original pressurizer the stored pressure is returned within 2 %; the surge term of the
    script carries the valve and feedwater cases, its saturation temperature the reactivity
    case; with both replaced the equation gives the pressure of the code."""
    for case in v.CASES:
        forms, stored_end = res["pressure"][case]
        assert forms["the equation of the model"][0] < 2.0, case
        assert forms["the equation of the model"][1] == pytest.approx(stored_end, rel=0.02), case
        assert forms["  with both"][1] == pytest.approx(forms["the code itself"][1], abs=1.0), case
    assert res["pressure"]["cl5"][0]["  with the surge term of the script"][0] > 15.0
    assert res["pressure"]["tsi"][0]["  with the surge term of the script"][0] > 50.0
    assert res["pressure"]["rho5c"][0]["  with the saturation temperature of the script"][0] > 10.0


@pytest.mark.regression
def test_stored_outlet_temperature_of_the_heater_pulse_is_three_times_the_codes(res):
    lo, hi = res["qh_T_P1_ratio"]
    assert 2.9 < lo <= hi < 3.0
    others = [d for ch, (d, *_) in res["runs"]["qh"].items() if ch != "T_P1"]
    assert max(others) < 3.0


# ------------------------------------- the turbine of the original model on the runs of the code
@pytest.mark.regression
def test_2016_code_returns_the_stored_mechanical_power_through_the_fits(res):
    """The mechanical power is a channel that the 2016 code returns once the turbine of the
    model is applied: with the feedwater held, its own steam pressure, wall temperature and
    steam flow rate put through the fits give the stored rise within 2 % of its largest
    excursion over the 300 s (0.9 % on 2026-11-30), where the turbine equation of the same
    run falls. Change detector of the print (paper 1, S4.2): 0.9 %, +0.094 against +0.096."""
    code = res["turbine"]["code"]
    assert code["distance [%]"] < 2.0
    assert code["Eq. (53) dP_m [MW]"] < -0.3 < 0.0 < code["fits dP_m [MW]"]
    assert round(code["distance [%]"], 1) == 0.9
    assert round(code["fits dP_m [MW]"], 3) == 0.094
    assert round(code["stored dP_m [MW]"], 3) == 0.096


@pytest.mark.regression
def test_fits_of_the_model_give_a_rise_on_the_run_of_the_paper_too(res):
    """The 2016 variant of paper 1 with the feedwater following: its turbine equation falls,
    and the fits of the model on the same run rise. On the stored run it is the same: the
    fits rise and the turbine equation falls. So between the two plant responses the turbine
    calculation changes the sign and the plant response the size. Change detector of the
    print (paper 1, Sec. 5.1 and S4.2): a rise of 0.84 MW and a fall of 0.14 MW."""
    tb = res["turbine"]
    variant = tb["variant"]
    assert variant["Eq. (53) dP_m [MW]"] < 0.0 < variant["fits dP_m [MW]"]
    stored = tb["stored P_m [MW]"][1] - tb["stored P_m [MW]"][0]
    on_stored_inlet = tb["Eq. (53) P_m [MW]"][1] - tb["Eq. (53) P_m [MW]"][0]
    assert on_stored_inlet < 0.0 < stored
    assert round(variant["fits dP_m [MW]"], 2) == 0.84
    assert round(variant["Eq. (53) dP_m [MW]"], 2) == -0.14
    # the run of the paper differs from the stored one: the steam flow rate rises with the
    # feedwater following, and its outlet enthalpy, a state, falls ten times as far as the
    # algebraic enthalpy of the model would on the same run
    assert variant["steam flow [%]"] > 0.3 and tb["steam flow [%]"] < -0.5
    assert variant["dh_o, state [kJ/kg]"] < 5.0 * variant["dh_o, fit [kJ/kg]"] < 0.0
