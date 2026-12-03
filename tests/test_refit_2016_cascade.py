"""H3 (review 2026-09-02 A2; STATUS_LOG 2026-09-03): the direct test of "the interpolation
bias was ABSORBED by the 2016 fit" -- a single-multiplier re-fit of the 2016 (Table 4.3 /
B.1) conductances under the inlet-anchored cascade, in a test, never in the preset.

A2's reading: the length-weighted interfaces bias the region-2 driving force by a few per
cent at EVERY geometry, and the 2016 conductances (D18, fitted at Table 4.3 with those
interfaces) carry the compensation; its T_So consequence scales with 1/L3, so at the 2016
point (L3 1.7 m) the cascade at f = 1 collapses the superheater. A2 expected the re-fit to
land "near +3 % like the DCA" (f_DCA 0.8788 -> 0.9081 under lmtd when the cascade came in,
step 5d). RESULT: it does not -- the 2016 point needs +17 % (cascade with the 2016 arithmetic
driving force) / +20 % (cascade + lmtd) to return to its own T_So, against +3.3 % at the DCA
point: the bias's CONSEQUENCE on the fitted multiplier is geometry-dependent (1/L3), even
if the region-2 bias itself is not. Wording H4 ("absorbed by the 2016 fit") stands; the
"+3 %" expectation is withdrawn. The lmtd closure alone (D32) at the 2016 point needs
+9 %. All three are change detectors on the 2016 preset's closures."""

import numpy as np
import pytest
from scipy.optimize import brentq

from smrsim import SG_DISSERTATION_B1, SteamGenerator


def _refit(base, target_T_So, **switches):
    """The multiplier f on all six 2016 conductances that returns the legacy T_So under
    the given closure switches (the analogue of calibrate.fit_conductances' single f,
    applied to the constant 2016 values through with_)."""
    cache = {}

    def outputs(f):
        p = base.with_(
            UA_i=tuple(f * v for v in base.UA_i), UA_o=tuple(f * v for v in base.UA_o), **switches
        )
        sg = SteamGenerator(p)
        x, u = sg.steady_state(x_guess=cache.get("x"))
        cache["x"] = x
        return sg.outputs(x, u)

    prev, bracket = None, None
    for f in np.linspace(0.8, 1.4, 31):
        try:
            r = outputs(f)["T_So"] - target_T_So
        except (ValueError, RuntimeError):
            prev = None
            continue
        if prev is not None and np.sign(r) != np.sign(prev[1]):
            bracket = (prev[0], f)
            break
        prev = (f, r)
    assert bracket is not None, f"no re-fit bracket for {switches}"
    f = brentq(lambda f: outputs(f)["T_So"] - target_T_So, *bracket, xtol=1e-10)
    return f, outputs(f)


@pytest.fixture(scope="module")
def legacy():
    sg = SteamGenerator(SG_DISSERTATION_B1)
    x, u = sg.steady_state()
    return sg.outputs(x, u)


def test_legacy_point_is_the_2016_one(legacy):
    """Table 4.3 / New.m: T_So ~ 264-265 C, L3 ~ 1.7 m with the fitted 2016 conductances
    under the length-weighted interfaces (D18, D31 as filed)."""
    assert legacy["T_So"] == pytest.approx(265.0, abs=0.1)
    assert legacy["L3"] == pytest.approx(1.71, abs=0.02)


def test_cascade_at_f_one_has_no_three_region_solution_at_the_2016_point():
    """A2: at the 2016 geometry the cascade at f = 1 collapses the superheater (the step-5d
    acceptance test 8 saw -48 K); here the steady state has no dry-steam solution at all."""
    with pytest.raises((ValueError, RuntimeError)):
        SteamGenerator(SG_DISSERTATION_B1.with_(interface_interp="cascade")).steady_state()


@pytest.mark.parametrize(
    ("switches", "f_exp", "L3_exp"),
    [
        (dict(interface_interp="cascade"), 1.170, 1.47),
        (dict(interface_interp="cascade", driving_force="lmtd"), 1.203, 1.52),
        (dict(driving_force="lmtd"), 1.092, 1.67),
    ],
    ids=["cascade+arith", "cascade+lmtd", "length_weighted+lmtd"],
)
def test_single_multiplier_refit_under_the_cascade(legacy, switches, f_exp, L3_exp):
    """Tier 1: the re-fit exists and is a modest multiplier (f in 1.0 .. 1.3: the 2016
    conductances absorb the bias, they are not off by a factor), larger than the DCA's
    +3.3 % (the 1/L3 scaling: the claim A2 asked to test, answered in the negative).
    Tier 2: pins on f and the re-fitted L3."""
    f, out = _refit(SG_DISSERTATION_B1, legacy["T_So"], **switches)
    assert 1.0 < f < 1.3
    assert f - 1.0 > 0.05  # not "near +3 % like the DCA"
    assert out["T_So"] == pytest.approx(legacy["T_So"], abs=1e-6)
    assert f == pytest.approx(f_exp, abs=0.003)
    assert out["L3"] == pytest.approx(L3_exp, abs=0.02)
    assert out["L3"] < legacy["L3"]  # the re-fit shortens the superheater (more conductance)
