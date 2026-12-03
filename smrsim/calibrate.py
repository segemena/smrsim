"""Calibration of the two non-public closures to a cited operating point (step 5, proposal
docs/proposals/step5-presets.md Q5-Q7).

Neither the natural-circulation loop resistance R_p (Eq. 3.19) nor the six SG effective
conductances (UA_i, UA_o per region) are published for any NuScale design; the 2016 model
carried values fitted to its own Table 4.3 point (D18). The two functions here re-fit them to
a cited point (FSAR heat balance) so that a preset can state exactly what was fitted, to what,
and what came out. Presets store the RESULTS as literals (with the fit report in their
docstring) -- importing `smrsim` never runs a fit; `validation/validate_plant_dca.py` and the
tests re-run the fits and compare them with the literals.

fit_loop_resistance
    One number (R_p) to one target (primary flow at rated power and the cited core inlet
    temperature). dL is not identifiable separately from R_p at a single point (proposal Q5)
    and stays what the preset says.

fit_conductances
    ONE multiplier f on the correlation shape (Eq. 3.41 tube bank outside, Eq. 3.42
    Dittus-Boelter inside, the two-phase inside value carried per tube) to ONE target: the
    steam outlet temperature T_So at the cited (m_S, T_Si, T_Pi, m_P, p_S). Proposal Q6
    asked for two multipliers (f_i, f_o) against (T_So, T_Po); at a single operating point
    those two targets are not independent -- with m_S, m_P, T_Pi fixed, the energy balance
    m_S (h(T_So) - h(T_Si)) = m_P (h(T_Pi) - h(T_Po)) ties T_Po to T_So, so the split between
    inside and outside resistance is unobservable and a 2-D root only chases the FSAR's own
    heat-balance rounding (0.5 K at the DCA point). The T_Po residual is therefore REPORTED,
    not fitted (STATUS_LOG 2026-08-30). `htc_scale` keeps both slots so a two-point fit can
    split them later.

fit_flow_law_exponent
    The Reynolds exponent b of R_p_eff = R_p (m/R_p_m0)^(-b) (step 5a2 gate Q6, D30). With
    R_p_m0 = the 100 % flow the 100 % point is invariant in b (closed form in core.flow),
    so R_p is fitted at 100 % as above and b alone at the 50 % ladder point on the
    constant-T_avg program; 75 % and 15 % stay checks.

All fits bracket a sign change by scanning (the SG steady state does not exist for every f:
too little conductance and the outlet is wet steam) and close it with brentq.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .core import CoreParams, ReactorCore
from .steam_generator import SGDomainError, SteamGenerator, SteamGeneratorParams


@dataclass(frozen=True)
class SGOperatingPoint:
    """Cited SG full-load point. All SI: kg/s, degC, Pa. T_Po is optional and only reported."""

    m_S: float  # steam = feedwater flow [kg/s]
    T_Si: float  # feedwater temperature [degC]
    T_Pi: float  # primary inlet (hot) temperature [degC]
    m_P: float  # primary flow [kg/s]
    p_S: float  # steam pressure [Pa]
    T_So: float  # steam outlet temperature [degC] -- the fit target
    T_Po: float | None = None  # cited primary outlet [degC], residual reported


@dataclass(frozen=True)
class ConductanceFit:
    """Result of fit_conductances. `params` is the input preset with htc="constant" and the
    fitted UA_i / UA_o frozen in (htc_scale reset to (1, 1))."""

    f: float  # multiplier on the correlation shape
    UA_i: tuple[float, float, float]  # [W/m/K], whole bundle
    UA_o: tuple[float, float, float]
    x: np.ndarray  # SG steady state at the point
    u: np.ndarray
    T_So: float  # achieved [degC] (= target to the root tolerance)
    T_Po: float  # achieved [degC]
    T_Po_residual: float | None  # achieved - cited [K], None when the point has no T_Po
    Q: float  # SG duty [W]
    params: SteamGeneratorParams


@dataclass(frozen=True)
class LoopFit:
    R_p: float  # fitted loop resistance (Eq. 3.19 units, as CoreParams.R_p)
    m_C: float  # achieved flow [kg/s] (= target to the root tolerance)
    x0: np.ndarray  # core steady state at the point
    params: CoreParams


def _scan_bracket(fun, grid):
    """First adjacent pair of grid points where `fun` is defined and changes sign."""
    prev = None
    for g in grid:
        try:
            r = fun(g)
        except (SGDomainError, ValueError, RuntimeError):
            prev = None
            continue
        if prev is not None and np.sign(r) != np.sign(prev[1]):
            return prev[0], g
        prev = (g, r)
    return None


def fit_conductances(
    sg: SteamGeneratorParams,
    point: SGOperatingPoint,
    f_range: tuple[float, float] = (0.3, 2.0),
    n_scan: int = 18,
    xtol: float = 1e-12,
) -> ConductanceFit:
    """Fit the single multiplier f (htc_scale = (f, f)) so that the SG steady state at
    `point` has the cited T_So; freeze the resulting conductances as htc="constant".

    `sg` supplies geometry, metal properties, the two-phase inside value UA_i[1] (per the
    preset) and p_P; its nominal-point fields are overwritten by `point`. Scans f on a log
    grid over f_range for a sign change of T_So - T_So_target (states where the outlet is
    wet or the root does not converge are skipped), then brentq."""
    base = sg.with_(
        htc="correlation",
        m_S0=point.m_S,
        T_Si0=point.T_Si,
        T_Pi0=point.T_Pi,
        m_P0=point.m_P,
        p_S0=point.p_S,
        T_So0=point.T_So,
    )
    cache: dict[str, np.ndarray | None] = {"x": None}

    def solve(f):
        model = SteamGenerator(base.with_(htc_scale=(f, f)))
        x, u = model.steady_state(x_guess=cache["x"])
        cache["x"] = x
        return model, x, u, model.outputs(x, u)

    def resid(logf):
        return solve(float(np.exp(logf)))[3]["T_So"] - point.T_So

    grid = np.linspace(np.log(f_range[0]), np.log(f_range[1]), n_scan)
    bracket = _scan_bracket(resid, grid)
    if bracket is None:
        raise RuntimeError(
            f"fit_conductances: no f in [{f_range[0]}, {f_range[1]}] reaches T_So = "
            f"{point.T_So} C at the given point (the SG steady state may not exist there, "
            "or the target is outside the correlation family's reach); widen f_range or "
            "check the point"
        )
    cache["x"] = None
    logf = brentq(resid, *bracket, xtol=xtol)
    f = float(np.exp(logf))
    model, x, u, out = solve(f)
    UA_i = tuple(float(v) for v in out["UA_i"])
    UA_o = tuple(float(v) for v in out["UA_o"])
    frozen = base.with_(htc="constant", htc_scale=(1.0, 1.0), UA_i=UA_i, UA_o=UA_o)
    return ConductanceFit(
        f=f,
        UA_i=UA_i,
        UA_o=UA_o,
        x=x,
        u=u,
        T_So=float(out["T_So"]),
        T_Po=float(out["T_Po"]),
        T_Po_residual=None if point.T_Po is None else float(out["T_Po"] - point.T_Po),
        Q=float(out["Q_total"]),
        params=frozen,
    )


def fit_loop_resistance(
    core: CoreParams,
    P: float,
    T_Ci: float,
    m_target: float,
    p_P: float,
    R_range: tuple[float, float] = (1e-3, 1e-1),
    xtol: float = 1e-14,
) -> LoopFit:
    """Fit R_p so that the core's natural-circulation steady state at power P [W], inlet
    temperature T_Ci [degC] and pressure p_P [Pa] carries m_target [kg/s].

    Everything else in `core` (dL, beta_t, the property switches) is used as given; the
    returned params carry the fitted R_p and nothing else changed."""

    def flow_at(logR):
        model = ReactorCore(core.with_(R_p=float(np.exp(logR))))
        x0, _ = model.steady_state(P=P, T_Ci=T_Ci, p_P=p_P)
        return model.flow(x0[3], x0[4], T_Ci, p_P), x0

    def resid(logR):
        return flow_at(logR)[0] - m_target

    bracket = _scan_bracket(resid, np.linspace(np.log(R_range[0]), np.log(R_range[1]), 12))
    if bracket is None:
        raise RuntimeError(
            f"fit_loop_resistance: no R_p in [{R_range[0]}, {R_range[1]}] gives "
            f"{m_target} kg/s at P = {P / 1e6:.1f} MW, T_Ci = {T_Ci} C"
        )
    logR = brentq(resid, *bracket, xtol=xtol)
    R_p = float(np.exp(logR))
    m_C, x0 = flow_at(logR)
    return LoopFit(R_p=R_p, m_C=float(m_C), x0=x0, params=core.with_(R_p=R_p))


@dataclass(frozen=True)
class FlowLawFit:
    R_p: float  # fitted at the 100 % point (unchanged by b: R_p_m0 = m_100)
    b: float  # fitted Reynolds exponent
    m_100: float  # achieved flow at 100 % [kg/s] (= target)
    m_50: float  # achieved flow at the 50 % ladder point [kg/s] (= target)
    T_Ci_50: float  # solved 50 % core inlet temperature on the T_avg program [degC]
    params: CoreParams


def fit_flow_law_exponent(
    core: CoreParams,
    P_100: float,
    T_Ci_100: float,
    m_100: float,
    P_50: float,
    m_50: float,
    T_avg: float,
    p_P: float,
    b_range: tuple[float, float] = (0.05, 1.2),
    xtol: float = 1e-10,
) -> FlowLawFit:
    """Fit (R_p, b) of the Reynolds-dependent loop law (CoreParams.R_p_b / R_p_m0) to two
    ladder points (step 5a2 gate Q6 = review W4, D30).

    R_p is fitted at (P_100, T_Ci_100, m_100) by fit_loop_resistance; with R_p_m0 = m_100
    that point is invariant in b (see the closed form in CoreParams), so b is then fitted
    alone: at P_50 the core inlet temperature is solved so the loop average sits on the
    constant-T_avg program (as FSAR Table 5.1-2 states its ladder), and b matches the
    resulting natural-circulation flow to m_50. The remaining ladder points are checks."""
    base = fit_loop_resistance(core.with_(R_p_m0=m_100), P_100, T_Ci_100, m_100, p_P).params

    def point_50(b):
        model = ReactorCore(base.with_(R_p_b=float(b), R_p_m0=m_100))

        def t_avg_err(T_Ci):
            x, _ = model.steady_state(P=P_50, T_Ci=T_Ci, p_P=p_P)
            return 0.5 * (T_Ci + x[4]) - T_avg

        T_Ci = brentq(t_avg_err, 200.0, T_avg - 1e-3)
        x, _ = model.steady_state(P=P_50, T_Ci=T_Ci, p_P=p_P)
        return model.flow(x[3], x[4], T_Ci, p_P), T_Ci

    bracket = _scan_bracket(lambda b: point_50(b)[0] - m_50, np.linspace(*b_range, 9))
    if bracket is None:
        raise RuntimeError(
            f"fit_flow_law_exponent: no b in [{b_range[0]}, {b_range[1]}] carries "
            f"{m_50} kg/s at P = {P_50 / 1e6:.1f} MW on the T_avg = {T_avg} C program"
        )
    b = float(brentq(lambda b: point_50(b)[0] - m_50, *bracket, xtol=xtol))
    m_50_got, T_Ci_50 = point_50(b)
    fitted = base.with_(R_p_b=b, R_p_m0=m_100)
    model = ReactorCore(fitted)
    x100, _ = model.steady_state(P=P_100, T_Ci=T_Ci_100, p_P=p_P)
    m_100_got = model.flow(x100[3], x100[4], T_Ci_100, p_P)
    if not np.allclose((m_100_got, m_50_got), (m_100, m_50), rtol=1e-8, atol=1e-7):
        raise RuntimeError("returned flow-law parameters do not reproduce both calibration points")
    return FlowLawFit(
        R_p=base.R_p,
        b=b,
        m_100=float(m_100_got),
        m_50=float(m_50_got),
        T_Ci_50=float(T_Ci_50),
        params=fitted,
    )
