"""Paper-1 Part 2, the isolated components on DCA-2020 / US460
(validation/validate_components_dca_us460.py; review 2026-09-10 R4 / W3, 2026-09-17).

- The pressurizer cases over the interface model (equilibrium, tau_c 10 / 30 (shipped) /
  100 s; tau_c is [A], gate Q8). CHANGE DETECTOR: the settled (200-s) excursion of every
  member within 0.003 MPa of the shipped one, on all four cases and both designs (review
  App. B). Falsifiable: the 120-s column is NOT tau_c-independent -- the insurge and outsurge
  peaks grow with tau_c (the vapour space is compressed / expanded before the interface
  relaxes it), so the peak column is the assumption and the settled column the response.
- The +-5-cent isolated-core cases at the MTC envelope edges (ALPHA_C_*_BAND around the
  presets' midpoints; review App. C). Falsifiable: the end power orders with the edge (the
  least-negative edge moves the power most, both signs of the step), the prompt jump does
  not (within 0.25 % of rated between the edges: it is the kinetics', not the feedback's),
  and the feedback cancels the step at every edge.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
import validate_components_dca_us460 as v  # noqa: E402

DESIGNS = list(v.DESIGNS)


@pytest.fixture(scope="module", params=DESIGNS)
def pzr_family(request):
    return request.param, v.run_pzr_tau(request.param)


@pytest.fixture(scope="module", params=DESIGNS)
def core_edges(request):
    name = request.param
    return name, v.run_core(name), v.run_core_mtc(name)


def test_pressurizer_settled_excursion_is_tau_c_independent(pzr_family):
    """Change detector (App. B at 10a61dc): every member's 200-s excursion within 0.003 MPa of
    the shipped tau_c = 30 s one."""
    name, r = pzr_family
    assert set(r["family"]) == set(v.TAU_C_FAMILY)
    for case, dev in r["settled_dev_max [MPa]"].items():
        assert dev <= v.SETTLED_TOL, (name, case, dev)


def test_pressurizer_peak_is_the_assumed_tau_c(pzr_family):
    """Falsifiable: the insurge / outsurge excursion at 120 s grows in magnitude with tau_c
    (equilibrium < 10 < 30 < 100 s), and the spread of the 120-s column over the family is
    at least 10x the settled column's."""
    name, r = pzr_family
    fam = r["family"]
    order = ("equilibrium", "tau_c 10 s", v.SHIPPED, "tau_c 100 s")
    for case in ("insurge +2 kg/s", "outsurge -2 kg/s"):
        peaks = [abs(fam[m]["cases"][case]["dp_at_120s [MPa]"]) for m in order]
        assert peaks == sorted(peaks), (name, case, peaks)
        col = [fam[m]["cases"][case]["dp_at_120s [MPa]"] for m in order]
        assert max(col) - min(col) >= 10 * r["settled_dev_max [MPa]"][case], (name, case)


def test_core_end_power_orders_with_the_mtc_edge(core_edges):
    """Falsifiable: at +-5 cents the end power moves most at the least-negative MTC edge and
    least at the most-negative one, the midpoint between; the prompt jump is the same within
    0.25 % of rated; the net reactivity at 300 s is ~0 at every edge."""
    name, mid, edges = core_edges
    for case in v.MTC_CASES:
        runs = (edges["least negative"], mid, edges["most negative"])
        dP = [abs(r["cases"][case]["P_end [%]"] - 100.0) for r in runs]
        assert dP[0] > dP[1] > dP[2] > 0.0, (name, case, dP)
        prompt = [r["cases"][case]["P_prompt [%]"] for r in runs]
        assert max(prompt) - min(prompt) < 0.25, (name, case, prompt)
        for r in runs:
            assert abs(r["cases"][case]["rho_net_end [pcm]"]) < 0.1, (name, case)
