"""Step 4c: the four Sec. 4.4.2 transient cases of the coupled plant, the Sec. 4.5.1
uncontrolled baseline, the eigenvalue structure, and the conservation quadratures.

Two tiers. Tier 1 asserts what the paper family and physics pin down: directions,
the prompt jump, the heater p_P excursion (+0.115 MPa, PNE Fig. 17), rho returning to
zero, conservation, and end-state deltas inside the published model-family band -- the
NED 2015 "old" and PNE 2016 "new" models differ from EACH OTHER by up to 2.4 MW on the
same cases (Table 5), and the port lands inside or near that spread (D29; the step-4
proposal's +-0.3 MW expectation predates Table 5 and is NOT met -- recorded in the
status log, not silently widened). Tier 2 pins the port's own values as labelled CHANGE
DETECTORS so drift is caught. Regression-marked: each case is a 300 s BDF run."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
import validate_plant_full  # noqa: E402

pytestmark = pytest.mark.regression


@pytest.fixture(scope="module")
def res():
    return validate_plant_full.compute(bridge=False)


# ---------------------------------------------------------------- tier 1: paper-anchored
def test_rho_5cents_case(res):
    """+5 cents (Sec. 4.4.2.1): prompt jump ~8.3 MW, p_S up, p_P DOWN (subcooled
    insurge), L3 up, L2 down, feedback cancels the step. End dP inside the published
    family band (old +0.39 / new +1.35 / port +2.20 MW, D29). L1's sign is not asserted:
    Table 5 bolds it as model-dependent (old +0.02, new -0.01, port +0.01)."""
    r = res["cases"]["rho5c"]
    assert r["extrema"]["P_prompt [MW]"] - 160.0 == pytest.approx(8.3, abs=0.6)
    assert 1.0 < r["delta"]["P [MW]"] < 2.5
    assert r["delta"]["p_S [MPa]"] > 0.02
    assert r["delta"]["p_P [MPa]"] < -0.02
    assert r["delta"]["L3 [m]"] > 0.05
    assert r["delta"]["L2 [m]"] < -0.05
    assert r["extrema"]["m_su_max [kg/s]"] > 0.1  # insurge
    assert r["delta"]["P_m [MW]"] > 0.0
    assert abs(r["extrema"]["rho_end"]) < 2e-6  # feedback cancels the 3.5e-4 step


def test_feedwater_temperature_case(res):
    """T_Si +15 deg F, 8.33 K (Sec. 4.4.2.2, which prints the step as 7.425 C; the stored
    run of 2016 had 15 deg F, validate_plant_full.DT_SI): L1 down, L2 up, L3 down, m_C down,
    power down inside the family band (old -4.00 / new -1.57 / port -3.13 MW, D29). Neither
    p_S direction nor the P_m sign is asserted: Table 5 bolds p_S as model-dependent (old
    +0.036, new -0.022, port +0.016), and the P_m sign follows the dP magnitude through
    the paper's own Eq. 47-48 (with the port's dP they give -0.14 MW, matching).
    L3 IS asserted although Table 5 bolds it as family-split too (old +0.037 / new
    -0.149 m): pinning it to the new-model side is a deliberate choice -- the port is a
    new-model-family implementation and matches that column's sign (review N2)."""
    r = res["cases"]["tsi"]
    assert -3.5 < r["delta"]["P [MW]"] < -1.2
    assert r["delta"]["L1 [m]"] < -0.03
    assert r["delta"]["L2 [m]"] > 0.05
    assert r["delta"]["L3 [m]"] < -0.05
    assert -6.0 < r["delta"]["m_C [kg/s]"] < -2.0  # old -5.9, new -2.6, port -5.4
    assert r["extrema"]["rho_min"] < -1e-5  # negative dip (paper -1.78e-5, port -2.9e-5)
    assert abs(r["extrema"]["rho_end"]) < 2e-6
    assert abs(r["delta"]["P_m [MW]"]) < 0.4


def test_heater_case(res):
    """Q_h +100 kW for 20-120 s (Sec. 4.4.2.3): p_P rises by ~0.115 MPa while the
    heater is on (PNE Fig. 17) and HOLDS the elevated level after -- the pressure is an
    integrator with no restoring mechanism; a small +P through alpha_P; the plant
    returns to 160 MW."""
    r = res["cases"]["qh"]
    t, X = r["t"], r["X"]
    p_P0 = X[0, 17]
    dp_120 = (X[np.searchsorted(t, 120.0), 17] - p_P0) / 1e6
    dp_end = (X[-1, 17] - p_P0) / 1e6
    assert dp_120 == pytest.approx(validate_plant_full.FIG["qh"]["p_P [MPa]"], abs=0.03)
    assert dp_end == pytest.approx(dp_120, abs=0.01)  # no return toward p_P0
    assert 0.0 < (X[:, 0].max() - X[0, 0]) / 1e6 < 0.5  # small +P through alpha_P
    assert r["end"]["P [MW]"] == pytest.approx(160.0, abs=0.3)


def test_steam_valve_case(res):
    """C_L +5 % (Sec. 4.4.2.4): p_S dips, prompt P_m jump (abrupt vaporization),
    outsurge, p_P settles at a LOWER level, power up inside the family band
    (paper ~ +1.35 / port +2.85 MW, D29)."""
    r = res["cases"]["cl5"]
    assert 1.2 < r["delta"]["P [MW]"] < 3.2
    assert r["delta"]["p_S [MPa]"] < -0.05
    assert r["extrema"]["rho_max"] > 5e-6  # positive excursion (paper 9e-6, port 2.1e-5)
    assert r["extrema"]["m_su_min [kg/s]"] < -0.1  # outsurge
    assert r["delta"]["p_P [MPa]"] < -0.02
    ch = r["ch"]
    i5 = np.searchsorted(ch["t"], validate_plant_full.T_STEP + 5.0)
    assert ch["P_m"][i5] > ch["P_m"][0] + 0.1e6  # prompt mechanical-power jump
    assert r["delta"]["P_m [MW]"] > 0.0
    assert abs(r["extrema"]["rho_end"]) < 2e-6


def test_conservation_quadratures(res):
    """Pressurizer mass change equals the integrated surge flow to well under the
    proposal's 1e-6 kg (BDF-consistent quadrature: ~1e-12). The conserved secondary
    inventory drifts only by integration error, EXCEPT in the tsi case, where the h_i
    step instantaneously re-evaluates the subcooled mean density: the algebraic
    inventory jumps ~2 kg with no flow imbalance (a property of the lumped mean-density
    closure, not a leak)."""
    for name, r in res["cases"].items():
        c = r["conservation"]
        assert abs(c["pz residual [kg]"]) < 1e-6, (name, c)
        bound = 2.5 if name == "tsi" else 0.02
        assert abs(c["SG residual [kg]"]) < bound, (name, c)


def test_baseline_451_flow_interpretation(res):
    """Sec. 4.5.1 uncontrolled '+5 % load' is the steam FLOW held at +5 %, not the
    valve-coefficient step: it settles near the dissertation's ~166 MW (port 166.7)
    where the cl5 case reaches only ~162; P_m rises ~+1.4 MW (dissertation +1.7);
    p_P falls with no heater action. This is the step-6 controller baseline."""
    r = res["baseline_451"]
    assert 5.5 < r["delta"]["P [MW]"] < 7.5
    assert 1.0 < r["delta"]["P_m [MW]"] < 2.2
    assert r["delta"]["p_P [MPa]"] < -0.05
    assert r["extrema"]["m_su_min [kg/s]"] < 0.0  # outsurge (primary cools)


def test_eigenvalue_structure(res):
    """The coupled plant carries 2 structural zero modes from the pressurizer mass pair
    (the masses do not feed back at the equilibrium; the volume closure is not
    dynamically enforced -- D12 lineage) in EVERY configuration, plus the SG
    conserved-inventory mode with feedwater='follow'. feedwater='input' removes exactly
    that third mode. Everything else is strictly stable."""
    e_follow = res["eigen"]["dissertation (feedwater follow)"]
    e_input = res["eigen"]["dissertation (feedwater input)"]

    def zeros_and_stability(e):
        lam = e["eigs_sorted_by_abs"]
        n_zero = int(np.sum(np.abs(lam) < 1e-10))
        rest_stable = bool(np.all(lam[np.abs(lam) >= 1e-10].real < 0.0))
        return n_zero, rest_stable

    nz_f, stable_f = zeros_and_stability(e_follow)
    nz_i, stable_i = zeros_and_stability(e_input)
    assert nz_f == 3 and stable_f
    assert nz_i == 2 and stable_i


# ------------------------------------------------- tier 2: labelled CHANGE DETECTORS
def test_transient_end_states_change_detector(res):
    """CHANGE DETECTOR: the port's own 300 s end values (BDF rtol 1e-7), pinned so model
    drift is caught. Paper counterparts and the family spread are in D29 and the
    validate_plant_full report -- these numbers are NOT the paper's."""
    d = {c: res["cases"][c]["delta"] for c in res["cases"]}
    x = {c: res["cases"][c]["extrema"] for c in res["cases"]}
    assert d["rho5c"]["P [MW]"] == pytest.approx(2.199, abs=0.05)
    # the four tsi values re-pinned 2026-11-28 for the step of 15 deg F (the user's Q37 (b);
    # until then -2.772, -0.125, -4.74 and -2.93e-5 at +7.425 K)
    assert d["tsi"]["P [MW]"] == pytest.approx(-3.132, abs=0.05)
    assert d["cl5"]["P [MW]"] == pytest.approx(2.853, abs=0.05)
    assert d["rho5c"]["P_m [MW]"] == pytest.approx(0.728, abs=0.02)
    assert d["tsi"]["P_m [MW]"] == pytest.approx(-0.140, abs=0.02)
    assert d["cl5"]["P_m [MW]"] == pytest.approx(0.585, abs=0.02)
    assert d["tsi"]["m_C [kg/s]"] == pytest.approx(-5.36, abs=0.1)
    assert x["tsi"]["rho_min"] == pytest.approx(-3.30e-5, rel=0.05)
    assert x["cl5"]["rho_max"] == pytest.approx(2.10e-5, rel=0.05)
    # re-pinned 2026-11-05 (step 5f, D42; until then 6.73): the held +5 % steam flow lowers
    # p_P by 0.25 MPa and the boundary term changes how fast it gets there
    assert res["baseline_451"]["delta"]["P [MW]"] == pytest.approx(6.61, abs=0.1)
