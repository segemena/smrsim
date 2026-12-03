"""Paper-1 Part 3, the natural response of the coupled plant on all three variants
(validation/validate_plant_natural.py; figure plan Q5, DECISIONS 2026-09-20).

- The 2016 rows ARE the step-4c rows: the harness is validate_plant_full's call term by
  term, so every end-state delta equals validate_plant_full.run_case's to roundoff.
- Falsifiable, all variants: the prompt jump of the +5-cent step is the kinetics'
  rho / (beta - rho) = 5.26 % (within 0.3 % of rated, the feedback of the first 5 s); the
  feedback cancels the step; the heater pulse leaves the pressure raised and HELD; the
  valve step lowers both pressures and raises the power; the pressurizer mass closes; the
  secondary inventory closes up to the jump a T_Si step gives the algebraic inventory; no
  case leaves the SG domain (superheat > 0). The p_P sign split of the +5-cent step (2016
  falls, the later two rise) follows the riser subcooling, not the vapour model: each
  pressurizer alone in the equilibrium form shows it (hand-off H-N1, 2026-10-03).
- CHANGE DETECTORS (labelled): the DCA2020 / US460 end-state power deltas. No reference
  prints these; they are the model's own response, pinned so that drift is caught.

Regression-marked: twelve 300-s BDF runs plus the four step-4c ones.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
import validate_plant_full  # noqa: E402
import validate_plant_natural as v  # noqa: E402

pytestmark = pytest.mark.regression

NEW = ("DCA2020", "US460")


@pytest.fixture(scope="module")
def res():
    return v.compute()


@pytest.fixture(scope="module")
def res_4c():
    return validate_plant_full.compute(bridge=False, baseline=False, eigen=False)


def test_2016_rows_equal_the_step_4c_record(res, res_4c):
    for case in v.CASES:
        ours, ref = res["2016"][case]["delta"], res_4c["cases"][case]["delta"]
        for k, val in ref.items():
            assert ours[k] == pytest.approx(val, rel=1e-9, abs=1e-12), (case, k)


@pytest.mark.parametrize("name", list(v.DESIGNS))
def test_prompt_jump_is_the_kinetics(res, name):
    r = res[name]["rho5c"]
    assert r["extrema"]["P_prompt [%]"] == pytest.approx(100 * 0.05 / 0.95, abs=0.3)
    assert abs(r["extrema"]["rho_end"]) < 2e-6
    assert r["delta"]["P [%]"] > 0.2


@pytest.mark.parametrize("name", list(v.DESIGNS))
def test_heater_pulse_pressure_is_held(res, name):
    r = res[name]["qh"]
    assert r["delta"]["p_P [MPa]"] > 0.03
    assert r["delta"]["p_P [MPa]"] > 0.8 * r["extrema"]["p_P_max [MPa]"]
    assert abs(r["delta"]["P [%]"]) < 0.05


@pytest.mark.parametrize("name", list(v.DESIGNS))
def test_valve_and_feedwater_directions(res, name):
    cl, ts = res[name]["cl5"]["delta"], res[name]["tsi"]["delta"]
    assert cl["P [%]"] > 1.0 and cl["p_S [MPa]"] < -0.05 and cl["p_P [MPa]"] < -0.02
    assert cl["T_DR [C]"] < 0.0 and cl["m_C [%]"] > 0.0 and cl["P_m [MW]"] > 0.0
    assert ts["P [%]"] < -0.3 and ts["L1 [m]"] < 0.0 and ts["L2 [m]"] > 0.0 and ts["L3 [m]"] < 0.0


@pytest.mark.parametrize("name", list(v.DESIGNS))
def test_conservation_and_domain(res, name):
    for case, r in res[name].items():
        assert abs(r["conservation"]["pz residual [kg]"]) < 1e-6, (name, case)
        # the inventory is algebraic in T_Si: the tsi residual is the jump the stepped input
        # gives it at the rest state (the step-4c property), every other case's jump is zero
        c = r["conservation"]
        assert abs(c["SG residual [kg]"] - c["SG input jump [kg]"]) < 0.02, (name, case)
        assert (abs(c["SG input jump [kg]"]) > 1.0) == (case == "tsi"), (name, case)
        assert r["extrema"]["superheat_min [K]"] > 10.0, (name, case)


def test_insurge_sign_split_follows_the_riser_subcooling(res):
    """The rho5c primary pressure falls on 2016 and rises on DCA2020 / US460; the isolated
    EQUILIBRIUM pressurizers split the same way for the same insurge, so the cause is the
    riser subcooling (the 2016 one the largest by more than 10 K), and the sign is the
    pressure equation's: dp > 0 exactly where the compression term k exceeds h_f - h_HL."""
    ins = {n: v.insurge_sign(n) for n in v.DESIGNS}
    assert ins["2016"]["dp_P [kPa]"] < -50.0
    assert min(ins[n]["dp_P [kPa]"] for n in NEW) > 10.0
    assert ins["2016"]["T_sat - T_HL [K]"] > max(ins[n]["T_sat - T_HL [K]"] for n in NEW) + 10.0
    for n, c in ins.items():
        assert (c["dp_P [kPa]"] > 0.0) == (c["k [kJ/kg]"] > c["h_f - h_HL [kJ/kg]"]), n
        coupled = res[n]["rho5c"]["delta"]["p_P [MPa]"]
        assert (coupled > 0.0) == (c["dp_P [kPa]"] > 0.0), n


# CHANGE DETECTOR: end-state power delta [% of initial] at 300 s, 2026-09-20; the tsi values
# re-pinned 2026-10-03 for the absolute +7.425 K step (were -0.5007 / -0.7119 at 5 % of T_Si0)
# re-pinned 2026-11-05 (step 5f, D42: the surge's moving-boundary term changes the primary
# pressure path, which reaches the power through alpha_P); until then DCA2020 rho5c 0.7046,
# qh -0.0125, cl5 2.5119; US460 qh -0.0182, cl5 2.2321. The four entries inside their
# tolerance (DCA tsi, US460 rho5c / tsi) are left as they were.
# re-pinned 2026-11-06 (step 5g, D47: UA_FC 662 -> 707 / 829 kW/K, the fuel time constant
# 7.54 -> 7.06 / 6.02 s); until then DCA2020 rho5c 0.7082, tsi -0.4993, cl5 2.4953; US460
# rho5c 0.3277, tsi -0.8768, cl5 2.2171. The two qh entries inside their tolerance stay.
# the two tsi values re-pinned 2026-11-28 for the step of 15 deg F (the user's Q37 (b),
# DECISIONS of that day, later (12)); until then -0.5055 / -0.9030 at +7.425 K.
PINNED_DP = {
    "DCA2020": {"rho5c": 0.7167, "tsi": -0.5679, "qh": 0.0022, "cl5": 2.5266},
    "US460": {"rho5c": 0.3396, "tsi": -1.0165, "qh": -0.0032, "cl5": 2.2862},
}


@pytest.mark.parametrize("name", NEW)
def test_change_detector_end_power(res, name):
    for case, val in PINNED_DP[name].items():
        assert res[name][case]["delta"]["P [%]"] == pytest.approx(val, abs=2e-3), (name, case)
