"""The 2016 variant without control under three secondary boundary conditions, against the
two columns of PNE 2016 Table 5 (validation/validate_plant_secondary.py; paper 1, the
Limitations and Supplementary S4, DECISIONS 2026-11-16 W2 (a); D29).

- Transcription of the old-model column of Table 5 (fast, no run), against two features that
  are independent of the nine printed numbers of each column: the table bolds exactly the
  three rows on which the two models move in opposite directions, and the text of NED 2015
  prints the 2015 model's end states (160.5 MWth, 156 MW, "almost -6 kg/s").
- Falsifiable (regression, nine 300-s BDF runs): the statement that paper 1 makes -- with the
  steam flow imposed (B) the model is nearer to the old-model column than it is to the
  new-model column under the paper-1 assignment (A), and B lies on the old model's side of A;
  the mass balance of each assignment at rest; the end states are equilibria.
- CHANGE DETECTORS (labelled): the B and C end states. No reference prints these; they are
  the model's own response, pinned so that drift is caught. The A rows are
  validate_plant_natural's 2016 rows (tests/test_plant_natural.py, test_plant_transients.py).
- Falsifiable (regression, six more runs): the 2016 code path (PLANT_MATLAB_2016 with the
  valve law) with the feedwater flow held gives the new-model column of Table 5 -- the
  CHANGES from the initial state, not the levels: the reactivity step within two units of the
  last printed digit in all nine rows, the feedwater-temperature step in sign and within
  5 % (with the step of 15 deg F of the stored run; within 20 % with the printed 7.425 K, the
  step of these tests until 2026-11-28), the printed statements of the valve step -- and both
  the held feedwater and the 2016 code are needed for it. This block compares with the
  PRINTED changes; the stored runs of the Simulink model, found on 2026-11-28, are compared
  over the whole 300 s in tests/test_plant_stored_runs.py.
- Falsifiable (regression, nine more runs): which departure of the 2016 code carries the
  rest. The held outlet enthalpy (D15), not the held inverse (D14), lets the 2016 steam
  generator rest at a steam flow that differs from its feedwater flow; no intermediate model
  with a mass-conserving rest state gives the printed steam pressure; for the
  feedwater-temperature step the difference in power lies mostly outside the steam generator.
  The intermediate powers are LABELLED change detectors.
- Falsifiable (regression, no further run; 2026-11-28): the valve step of the 2016 code path
  with the feedwater held against the changes READ OFF the figures of the 2016 study
  (validate_plant_full.FIG), nine channels within 6 %; the pressurizer pressure has the sign
  of the figure and is not within that bound, which the test states.
- Falsifiable (regression, no further run; 2026-11-28): the mechanical power of the
  feedwater-temperature step on two bases. On the 2016 variant it falls on the heat balance
  of the 2016 paper and on the expansion of paper 1. This checks those two calculations,
  not the turbine fits of the Simulink model (D52; they are in
  tests/test_plant_stored_runs.py); on the 2016 code path the heat
  balance gives the rise of the 2016 text and the expansion a fall. The eight values are
  LABELLED change detectors.
- The setpoint ramp of dissertation Sec. 4.5.2 under the 2016 controllers, tested here until
  2026-11-20, left with the control section of paper 1 (tests/test_control_ramp.py, not
  part of the benchmark release of the model paper).

This is an external numerical-model comparison, not a validation against a plant.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
import validate_plant_secondary as v  # noqa: E402
from validate_plant_full import FIG, TABLE_5  # noqa: E402

from smrsim import PLANT_DISSERTATION  # noqa: E402

TABLE5_CASES = ("rho5c", "tsi")
# PNE 2016 Table 5 [P]: the bolded entries. The text: "the subcooled region length for the
# reactivity perturbation, and the superheated region length and steam pressure for the
# feedwater temperature perturbation show different trends".
BOLDED = {"rho5c": {"L1 [m]"}, "tsi": {"L3 [m]", "p_S [MPa]"}}


@pytest.fixture(scope="module")
def res():
    return v.compute()


# ------------------------------------------------------------------ transcription (fast)
def test_table5_columns_have_the_nine_printed_rows():
    rows = set(TABLE_5["initial"])
    assert len(rows) == 9
    for col in ("rho5c", "tsi", "rho5c_old", "tsi_old"):
        assert set(TABLE_5[col]) == rows, col


@pytest.mark.parametrize("case", TABLE5_CASES)
def test_old_and_new_model_differ_in_sign_on_exactly_the_bolded_rows(case):
    old, new = v.table5_deltas(case, "old"), v.table5_deltas(case, "new")
    opposite = {k for k in old if old[k] * new[k] < 0.0}
    assert opposite == BOLDED[case]


def test_old_model_column_agrees_with_the_text_of_ned_2015():
    """NED 2015 Secs. 7.2.1-7.2.2 [P]: "the new stable power level of 160.5 MWth"; "the
    reactor thermal power has declined to 156 MW ... the coolant flow rate ... decreases by
    almost -6 kg/s"."""
    assert round(TABLE_5["rho5c_old"]["P [MW]"], 1) == 160.5
    assert round(TABLE_5["tsi_old"]["P [MW]"]) == 156
    assert v.table5_deltas("tsi", "old")["m_C [kg/s]"] == pytest.approx(-6.0, abs=0.15)


def test_assignment_a_is_the_preset_and_c_closes_the_flows():
    """A is PLANT_DISSERTATION itself, so its rows are the natural report's 2016 rows. C
    carries m_Si0 = C_L0 p_S0, the feedwater flow that the valve law gives at rest."""
    assert v.plant_params("A") == PLANT_DISSERTATION
    c = v.plant_params("C")
    assert c.m_Si0 == c.C_L0 * c.p_S0
    assert c.m_Si0 == pytest.approx(PLANT_DISSERTATION.m_Si0, rel=1e-4)


# ------------------------------------------------------------------ falsifiable (runs)
@pytest.mark.regression
@pytest.mark.parametrize("case", TABLE5_CASES)
def test_imposed_flow_is_nearer_the_old_model_than_paper1_is_to_the_new(res, case):
    """The statement of paper 1 (DECISIONS 2026-11-16 W2 (a)): |dP_B - dP_old| <
    |dP_A - dP_new|. And B is on the old model's side of A: the secondary boundary condition
    moves the model in the direction in which the two columns of Table 5 differ."""
    old = v.table5_deltas(case, "old")["P [MW]"]
    new = v.table5_deltas(case, "new")["P [MW]"]
    a = res["A"][case]["delta"]["P [MW]"]
    b = res["B"][case]["delta"]["P [MW]"]
    assert abs(b - old) < abs(a - new)
    assert (b - a) * (old - new) > 0.0


@pytest.mark.regression
def test_secondary_mass_balance_at_rest(res):
    """B: the steam flow is the imposed C_L p_S0 (unchanged; +5 % in the cl5 case). C: the
    valve law against a held feedwater flow returns the steam pressure to p_S0 (D20), and to
    p_S0 / 1.05 after the valve step."""
    p0 = PLANT_DISSERTATION.p_S0
    for case in v.CASES:
        b, c = res["B"][case], res["C"][case]
        factor = 1.05 if case == "cl5" else 1.0
        assert b["m_S_end [kg/s]"] == pytest.approx(factor * b["m_S0 [kg/s]"], rel=1e-9), case
        assert c["m_S_end [kg/s]"] == pytest.approx(c["m_S0 [kg/s]"], rel=1e-5), case
        assert c["delta"]["p_S [MPa]"] == pytest.approx(p0 * (1 / factor - 1) / 1e6, abs=1e-4), case


@pytest.mark.regression
def test_end_states_are_at_rest(res):
    """At 300 s the largest relative state derivative is below 1e-6 1/s, and holding the
    stepped input for 100 s more (to 400 s) moves the power by less than 5 kW."""
    for key in res:
        for case in v.CASES:
            r = res[key][case]
            assert r["rest [1/s]"] < 1e-6, (key, case)
            assert abs(r["settle [MW]"]) < 5e-3, (key, case)


# CHANGE DETECTOR: the model's own end-state deviations at 300 s (BDF rtol 1e-7), pinned
# 2026-11-16 at tree 76a59ca. Power [MW], steam pressure [MPa]. The two tsi entries re-pinned
# 2026-11-28 for the step of 15 deg F (the user's Q37 (b)); their values at +7.425 K were
# -3.3577 / 0.0311 (B, kept as the case "tsi_printed") and -2.8842 / 0.0 (C).
PINNED = {
    "B": {
        "rho5c": (0.6833, 0.0776),
        "tsi": (-3.7826, 0.0352),
        "tsi_printed": (-3.3577, 0.0311),
        "cl5": (6.6054, -0.1985),
    },
    "C": {"rho5c": (1.7086, 0.0), "tsi": (-3.2414, 0.0), "cl5": (1.9976, -0.1476)},
}


@pytest.mark.regression
@pytest.mark.parametrize("key", list(PINNED))
def test_change_detector_end_states(res, key):
    for case, (dP, dp_S) in PINNED[key].items():
        d = res[key][case]["delta"]
        assert d["P [MW]"] == pytest.approx(dP, abs=5e-3), (key, case)
        assert d["p_S [MPa]"] == pytest.approx(dp_S, abs=5e-4), (key, case)


# ------------------------------------------------- the 2016 code path (regression, six runs)
@pytest.fixture(scope="module")
def code():
    return v.compute_code_path()


# PNE 2016 Table 5 prints P, T_C2 and T_P1 to 0.01, T_F and m_C to 0.1, the lengths to 0.001
# (L2 to 0.01) and p_S to 0.001: the last printed digit of each row
LAST_DIGIT = {
    "P [MW]": 0.01,
    "T_F [C]": 0.1,
    "T_C2 [C]": 0.01,
    "m_C [kg/s]": 0.1,
    "L1 [m]": 0.001,
    "L2 [m]": 0.01,
    "L3 [m]": 0.001,
    "p_S [MPa]": 0.001,
    "T_P1 [C]": 0.01,
}


@pytest.mark.regression
def test_2016_initial_state_is_at_rest_under_the_valve_law(code):
    """The literal 2016 initial state is at rest on the 2016 code path once the valve law is
    on, with the feedwater flow held or following (C_L0 p_S0 is its m_Si0): the largest
    relative derivative is 1e-6 1/s and a run without a step moves the power by less than
    1 kW in 300 s. The deviations from the initial state are therefore the responses."""
    for key in code:
        assert code[key]["rho5c"]["rest0 [1/s]"] < 1e-5, key
        assert abs(code[key]["rho5c"]["null_dP [MW]"]) < 1e-3, key


@pytest.mark.regression
def test_2016_code_path_with_held_feedwater_gives_the_reactivity_column(code):
    """+5 cents: each of the nine deviations of the new-model column of Table 5 within two
    units of its last printed digit (a deviation is a difference of two rounded entries)."""
    new = v.table5_deltas("rho5c", "new")
    d = code["C"]["rho5c"]["delta"]
    for k, tab in new.items():
        assert d[k] == pytest.approx(tab, abs=2 * LAST_DIGIT[k]), k


@pytest.mark.regression
def test_2016_code_path_with_held_feedwater_follows_the_feedwater_column(code):
    """T_Si +15 deg F: every one of the nine deviations has the sign of the new-model column
    (the two bolded rows among them) and lies within 5 % of it; the run gives 0.97 to 1.03
    of each (0.87 to 0.92 with the printed step of 7.425 K, until 2026-11-28).

    The flow lines are a comparison ACROSS channels and not a reproduction of the printed one
    (review 2026-11-20 F07): PNE 2016 Sec. 8.2.2 prints 70.8 kg/s as the new equilibrium
    FEEDWATER flow rate, and this run has that value in its STEAM flow while its feedwater
    flow stays at the initial value. With the feedwater following, the same code ends with
    both flows at 70.87 kg/s, 0.07 from the printed value, so the number alone does not
    settle which assignment the run of 2016 had. The stored run does: its feedwater flow rate
    is held and its steam flow rate ends at 70.79 kg/s (tests/test_plant_stored_runs.py)."""
    new = v.table5_deltas("tsi", "new")
    r = code["C"]["tsi"]
    for k, tab in new.items():
        assert r["delta"][k] * tab > 0.0, k
        assert r["delta"][k] == pytest.approx(tab, rel=0.05), k
    printed_feedwater = v.PNE_2016_TEXT["tsi"]["m_feedwater_printed [kg/s]"]
    assert r["m_S_end [kg/s]"] == pytest.approx(printed_feedwater, abs=0.06)  # steam, held run
    assert r["m_Si_end [kg/s]"] == pytest.approx(r["m_S0 [kg/s]"], rel=1e-12)
    assert abs(r["m_Si_end [kg/s]"] - printed_feedwater) > 0.4  # not the printed channel
    a = code["A"]["tsi"]  # the feedwater following: one flow, near the printed value too
    assert a["m_Si_end [kg/s]"] == pytest.approx(a["m_S_end [kg/s]"], rel=1e-12)
    assert a["m_Si_end [kg/s]"] == pytest.approx(70.87, abs=0.01)  # change detector


@pytest.mark.regression
def test_2016_code_path_with_held_feedwater_gives_the_valve_step(code):
    """C_L +5 %, PNE 2016 Sec. 8.2.4 [P]: a final power "around 161.4 MW" (+1.33 MW from the
    initial column of Table 5), shorter subcooled and two-phase regions and a longer
    superheated region."""
    d = code["C"]["cl5"]["delta"]
    dP = v.PNE_2016_TEXT["cl5"]["P_end [MW]"] - TABLE_5["initial"]["P [MW]"]
    assert d["P [MW]"] == pytest.approx(dP, abs=0.1)
    assert d["L1 [m]"] < 0.0 and d["L2 [m]"] < 0.0 and d["L3 [m]"] > 0.0


@pytest.mark.regression
def test_2016_code_path_with_held_feedwater_gives_the_figures_of_the_valve_step(code):
    """C_L +5 %, the changes at 300 s read off the figures of the 2016 study [F]
    (validate_plant_full.FIG; Table 5 does not have this case): nine channels within 6 % of
    the read (the largest distance is that of the core outlet temperature, 4 %). The tenth,
    the first coolant lump, is not a channel of the run's report. The pressurizer pressure has
    the sign of the figure and 0.74 of its size: it is the one channel of the figures that the
    2016 code does not return (also -0.092 against -0.083 MPa for the reactivity step and
    -0.027 against -0.012 MPa for the feedwater-temperature step; the cause is the pressurizer
    of the original model, tests/test_plant_stored_runs.py). With the feedwater
    following, the same code has the lengths of the two-phase and superheated regions moving
    the other way, which is the direction of the 2016 variant of paper 1."""
    read = FIG["cl5"]
    d = code["C"]["cl5"]["delta"]
    for k in read:
        if k in ("T_C1 [C]", "p_P [MPa]"):
            continue
        assert d[k] == pytest.approx(read[k], rel=0.06), k
    assert d["p_P [MPa]"] * read["p_P [MPa]"] > 0.0
    assert d["p_P [MPa]"] == pytest.approx(0.74 * read["p_P [MPa]"], rel=0.05)  # change detector
    for case in ("rho5c", "tsi"):
        assert code["C"][case]["delta"]["p_P [MPa]"] * FIG[case]["p_P [MPa]"] > 0.0, case
    a = code["A"]["cl5"]["delta"]  # the feedwater following: the other direction
    assert a["L2 [m]"] > 0.0 > a["L3 [m]"] and read["L2 [m]"] < 0.0 < read["L3 [m]"]


@pytest.mark.regression
@pytest.mark.parametrize("case", TABLE5_CASES)
def test_held_feedwater_and_the_2016_code_are_both_needed(res, code, case):
    """The new-model power change is nearer with the feedwater held than with it following on
    the 2016 code path, and nearer on the 2016 code path than on the 2016 variant under the
    same held feedwater. The two presets differ by every departure of the 2016 code, not by
    the steam generator alone (the isolation tests below)."""
    new = v.table5_deltas(case, "new")["P [MW]"]
    held = abs(code["C"][case]["delta"]["P [MW]"] - new)
    assert held < abs(code["A"][case]["delta"]["P [MW]"] - new)
    assert held < abs(res["C"][case]["delta"]["P [MW]"] - new)


# -------------------------------- which departure carries the rest (regression, nine runs)
@pytest.fixture(scope="module")
def iso():
    return v.compute_isolation()


@pytest.mark.regression
@pytest.mark.parametrize("case", TABLE5_CASES)
def test_held_outlet_enthalpy_lets_the_2016_generator_rest_with_unequal_flows(code, iso, case):
    """With its outlet enthalpy held (D15) the 2016 code path rests at a steam flow that
    differs from the held feedwater flow, and the steam pressure stays away from p_S0. With
    the outlet enthalpy integrated and the frozen inverse kept (H), the flows are equal at
    rest and the steam pressure returns to p_S0. The held inverse (D14) is therefore not
    what breaks the mass balance at rest."""
    c, h = code["C"][case], iso["H"][case]
    assert abs(c["m_S_end [kg/s]"] - c["m_Si_end [kg/s]"]) > 0.3
    assert abs(c["delta"]["p_S [MPa]"]) > 0.015
    assert h["m_S_end [kg/s]"] == pytest.approx(h["m_Si_end [kg/s]"], abs=1e-3)
    assert abs(h["delta"]["p_S [MPa]"]) < 1e-4
    assert h["rest [1/s]"] < 1e-6


@pytest.mark.regression
@pytest.mark.parametrize("case", TABLE5_CASES)
def test_no_mass_conserving_rest_state_gives_the_printed_steam_pressure(res, iso, case):
    """Valve law and held feedwater give p_S = p_S0 at any rest state that conserves the
    secondary mass. Table 5 prints +0.048 and -0.022 MPa."""
    assert abs(v.table5_deltas(case, "new")["p_S [MPa]"]) > 0.02
    for name, r in (("C", res["C"][case]), *((k, iso[k][case]) for k in v.ISOLATION)):
        assert abs(r["delta"]["p_S [MPa]"]) < 1e-4, name


@pytest.mark.regression
def test_feedwater_step_power_difference_lies_mostly_outside_the_generator(res, iso):
    """T_Si +15 deg F, feedwater held: the 2016 plant with the mass-conserving steam generator
    (S) is 0.11 MW from the printed power change, where the 2016 variant (C) is 1.7 MW from it
    (0.08 and 1.3 MW with the printed step of 7.425 K, until 2026-11-28). The steam
    generator's mass balance is not what separates the two."""
    new = v.table5_deltas("tsi", "new")["P [MW]"]
    assert abs(iso["S"]["tsi"]["delta"]["P [MW]"] - new) < 0.15
    assert abs(res["C"]["tsi"]["delta"]["P [MW]"] - new) > 1.0


# CHANGE DETECTOR: the intermediate models' own power changes at 300 s [MW], pinned
# 2026-11-16 (tree bb1df32 plus the third block). No reference prints these. The three tsi
# entries re-pinned 2026-11-28 for the step of 15 deg F (until then -1.6638, -1.4909 and
# -2.3741 at +7.425 K).
PINNED_ISOLATION = {
    "H": {"rho5c": 1.8992, "tsi": -1.8718, "cl5": 1.9621},
    "S": {"rho5c": 1.4999, "tsi": -1.6780, "cl5": 2.4234},
    "L": {"rho5c": 1.3406, "tsi": -2.6684, "cl5": 1.8214},
}


@pytest.mark.regression
@pytest.mark.parametrize("key", list(PINNED_ISOLATION))
def test_change_detector_isolation_powers(iso, key):
    for case, dP in PINNED_ISOLATION[key].items():
        assert iso[key][case]["delta"]["P [MW]"] == pytest.approx(dP, abs=5e-3), (key, case)


# ------------------- the mechanical power of the feedwater-temperature step on two bases
@pytest.fixture(scope="module")
def mech(res, code):
    return v.compute_mechanical_power(res, code)


def test_heat_balance_of_the_2016_paper_is_transcribed():
    """PNE 2016 Sec. 8.2.2 [P]: with its own four numbers (28.3 %, -1.6 MW, 32.6 kJ/kg,
    70.8 kg/s) Eqs. (47) and (48) give the 0.2 MW that its text prints."""
    hb = v.PNE_2016_HEAT_BALANCE
    dP_mech = hb["eta_th"] * (hb["dQ_RX [MW]"] + hb["m_Si [kg/s]"] * hb["dh [kJ/kg]"] / 1e3)
    assert round(dP_mech, 1) == hb["dP_mech text [MW]"]
    assert hb["dP_mech figure [MW]"] < hb["dP_mech text [MW]"]  # the figure reads half of it


@pytest.mark.regression
def test_the_2016_variant_has_a_fall_of_the_mechanical_power_on_both_bases(mech):
    """Falsifiable. On the 2016 variant of paper 1 (the feedwater following) the mechanical
    power of the feedwater-temperature step falls on the heat balance of the 2016 paper AND
    on the expansion of paper 1: the reactor power falls by more than the warmer feedwater
    brings (3.13 against 2.57 MW), where the 2016 paper has a fall of 1.6 MW against 2.3 MW
    brought. This establishes the sign on these two bases, not the cause of the difference
    from the stored Simulink turbine, whose fitted entropy also changes that sign (D52).
    The 2.3 MW of the 2016 text is its 32.6 kJ/kg, the enthalpy rise of the printed step;
    the step of 15 deg F of the run brings 35.9 kJ/kg, 1.10 times that."""
    hb = v.PNE_2016_HEAT_BALANCE
    a = mech["smrsim A"]
    assert a["heat balance [MW]"] < 0.0 and a["expansion [MW]"] < 0.0
    brought = a["dQ_boiler [MW]"] - a["dP [MW]"]
    assert a["dh [kJ/kg]"] == pytest.approx(1.102 * hb["dh [kJ/kg]"], rel=0.005)
    assert brought == pytest.approx(a["m_Si [kg/s]"] * a["dh [kJ/kg]"] / 1e3, rel=1e-9)
    assert -a["dP [MW]"] > brought > -hb["dQ_RX [MW]"]


@pytest.mark.regression
def test_the_2016_code_has_the_rise_of_the_2016_text_on_its_heat_balance_only(mech):
    """Falsifiable. On the 2016 code path the heat balance gives a rise, within 0.1 MW of the
    0.2 MW of the 2016 text with the feedwater held, and the expansion of its steam a fall,
    with the feedwater held or following: that steam generator holds its outlet enthalpy
    (D15), and with the feedwater held it rests with less steam than feedwater, so the
    expansion of its steam does not carry its heat balance."""
    hb = v.PNE_2016_HEAT_BALANCE
    c, a = mech["code C"], mech["code A"]
    assert c["heat balance [MW]"] == pytest.approx(hb["dP_mech text [MW]"], abs=0.1)
    assert c["expansion [MW]"] < 0.0 < c["heat balance [MW]"]
    assert c["m_So [kg/s]"] < c["m_Si [kg/s]"] - 0.3
    assert a["expansion [MW]"] < 0.0 < a["heat balance [MW]"]


# CHANGE DETECTOR: the changes of the mechanical power at 300 s on the two bases [MW] (heat
# balance, expansion), pinned 2026-11-28 at tree d8b055d plus the fourth block. No reference
# prints these. Re-pinned the same day for the step of 15 deg F (at +7.425 K: -0.1389 /
# -0.1229, -0.1712 / -0.1860, 0.1341 / -0.2822, 0.2464 / -0.3415).
PINNED_MECHANICAL = {
    "smrsim A": (-0.1582, -0.1396),
    "smrsim C": (-0.1931, -0.2098),
    "code A": (0.1502, -0.3169),
    "code C": (0.2765, -0.3840),
}


@pytest.mark.regression
@pytest.mark.parametrize("key", list(PINNED_MECHANICAL))
def test_change_detector_mechanical_power(mech, key):
    balance, expansion = PINNED_MECHANICAL[key]
    assert mech[key]["heat balance [MW]"] == pytest.approx(balance, abs=2e-3), key
    assert mech[key]["expansion [MW]"] == pytest.approx(expansion, abs=2e-3), key
