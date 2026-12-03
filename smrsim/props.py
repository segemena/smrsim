"""IAPWS-IF97 water/steam properties in SI for smrsim.

Thin wrappers around the low-level region routines of the `iapws` package (0.05-0.1 ms per
call, ~5x faster than constructing an IAPWS97 object). Units: p [Pa], T [degC] in / [K] out
where noted, h [J/kg], v [m^3/kg], rho [kg/m^3], cp [J/kg/K].

The 2016 MATLAB scripts used XSteam/XSteamUS, which is also IAPWS-IF97, so values agree to
rounding of the US-unit conversion factors.
"""

from __future__ import annotations

import numpy as np
from iapws import IAPWS97
from iapws import iapws97 as _w

_T_R13 = 623.15  # region 1/3 boundary temperature [K]
_P_R13 = 16.5292e6  # saturation pressure at 623.15 K [Pa]


def T_sat(p: float) -> float:
    """Saturation temperature [K] at pressure p [Pa]."""
    return _w._TSat_P(p * 1e-6)


def p_sat(T_C: float) -> float:
    """Saturation pressure [Pa] at temperature T_C [degC]."""
    return _w._PSat_T(T_C + 273.15) * 1e6


def sat_liquid(p: float) -> tuple[float, float]:
    """(v_f, h_f) of saturated liquid at p [Pa]."""
    r = _w._Region1(_w._TSat_P(p * 1e-6), p * 1e-6)
    return r["v"], r["h"] * 1e3


def sat_vapor(p: float) -> tuple[float, float]:
    """(v_g, h_g) of saturated vapour at p [Pa]."""
    r = _w._Region2(_w._TSat_P(p * 1e-6), p * 1e-6)
    return r["v"], r["h"] * 1e3


def _state_pT(p, T_C):
    T = T_C + 273.15
    pm = p * 1e-6
    with np.errstate(invalid="ignore"):  # iapws also evaluates the speed of sound, which
        # takes a sqrt that goes negative for far-out-of-range iterates of the root solvers
        if T <= _T_R13 and (p > _P_R13 or T <= _w._TSat_P(pm)):
            return _w._Region1(T, pm)
        if T > _T_R13 and p > _P_R13:
            s = IAPWS97(P=pm, T=T)  # region 3 (rare in this model)
            return {"v": s.v, "h": s.h, "cp": s.cp}
        return _w._Region2(T, pm)


def h_pT(p: float, T_C: float) -> float:
    """Enthalpy [J/kg] of water/steam at p [Pa], T [degC] (single phase)."""
    return _state_pT(p, T_C)["h"] * 1e3


def rho_pT(p: float, T_C: float) -> float:
    """Density [kg/m^3] at p [Pa], T [degC]."""
    return 1.0 / _state_pT(p, T_C)["v"]


def cp_pT(p: float, T_C: float) -> float:
    """Isobaric specific heat [J/kg/K] at p [Pa], T [degC]."""
    return _state_pT(p, T_C)["cp"] * 1e3


def dsat_dp(p: float, dp: float = 1e3) -> tuple[float, float, float]:
    """Central-difference derivatives along the saturation line at p [Pa].

    Returns (dh_f/dp [J/kg/Pa], dv_f/dp [m^3/kg/Pa], dT_sat/dp [K/Pa]).
    """
    v1, h1 = sat_liquid(p + dp)
    v0, h0 = sat_liquid(p - dp)
    return (h1 - h0) / (2 * dp), (v1 - v0) / (2 * dp), (T_sat(p + dp) - T_sat(p - dp)) / (2 * dp)


# ---- (p, h) backward functions and transport properties (added for the steam generator) ----
from iapws import _iapws as _tp  # noqa: E402


def _state_ph(p, h):
    """(IF97 state dict, T [K]) of the single-phase state at p [Pa], h [J/kg].

    The region is chosen from h against (h_f, h_g) at p -- never by re-testing the backward-
    equation temperature against T_sat: _Backward2_T_Ph returns exactly T_sat for h just above
    h_g, and a (p, T) test then lands in Region 1 (liquid). That knife-edge returned the liquid
    density for slightly superheated steam (review 2026-08-25, R4).
    Raises ValueError inside the two-phase dome (h_f < h < h_g) -- region averages in the SG
    model are single-phase by construction, so this is a modelling error, not a state.
    """
    pm, hk = p * 1e-6, h * 1e-3
    if p < _P_R13:
        Ts = _w._TSat_P(pm)
        hf = _w._Region1(Ts, pm)["h"]
        hg = _w._Region2(Ts, pm)["h"]
        if hk <= hf:
            T = _w._Backward1_T_Ph(pm, hk)
            return _w._Region1(T, pm), T
        if hk >= hg:
            T = _w._Backward2_T_Ph(pm, hk)
            return _w._Region2(T, pm), T
        raise ValueError(
            f"two-phase state requested as single phase: p={p:.6g} Pa h={h:.6g} J/kg "
            f"(h_f={hf * 1e3:.6g}, h_g={hg * 1e3:.6g})"
        )
    T = _w._Backward1_T_Ph(pm, hk)
    if T <= _T_R13:
        return _w._Region1(T, pm), T
    T = _w._Backward2_T_Ph(pm, hk)  # above 16.53 MPa (not reached by this model): as before
    return _state_pT(p, T - 273.15), T


def T_ph(p: float, h: float) -> float:
    """Temperature [K] of single-phase water/steam at p [Pa], h [J/kg] (IF97 backward eqs)."""
    return _state_ph(p, h)[1]


def rho_ph(p: float, h: float) -> float:
    """Density [kg/m^3] of single-phase water/steam at p [Pa], h [J/kg] (region from h)."""
    return 1.0 / _state_ph(p, h)[0]["v"]


def cp_ph(p: float, h: float) -> float:
    """Isobaric specific heat [J/kg/K] at p [Pa], h [J/kg] (single phase, region from h)."""
    return _state_ph(p, h)[0]["cp"] * 1e3


def s_ph(p: float, h: float) -> float:
    """Specific entropy [J/kg/K] of single-phase water/steam at p [Pa], h [J/kg]."""
    return _state_ph(p, h)[0]["s"] * 1e3


def sat_entropy(p: float) -> tuple[float, float]:
    """(s_f, s_g) [J/kg/K] at p [Pa]."""
    Ts, pm = _w._TSat_P(p * 1e-6), p * 1e-6
    return _w._Region1(Ts, pm)["s"] * 1e3, _w._Region2(Ts, pm)["s"] * 1e3


def h_ps(p: float, s: float) -> tuple[float, float]:
    """(h [J/kg], quality x) at p [Pa], s [J/kg/K]: inside the dome h = h_f + x h_fg; above
    it the IF97 region-2 backward equation T(p, s); below it region 1 (x = 0 / 1 outside)."""
    s_f, s_g = sat_entropy(p)
    pm, sk = p * 1e-6, s * 1e-3
    if s_f <= s <= s_g:
        x = (s - s_f) / (s_g - s_f)
        v_f, h_f = sat_liquid(p)
        v_g, h_g = sat_vapor(p)
        return h_f + x * (h_g - h_f), x
    if s > s_g:
        return _w._Region2(_w._Backward2_T_Ps(pm, sk), pm)["h"] * 1e3, 1.0
    return _w._Region1(_w._Backward1_T_Ps(pm, sk), pm)["h"] * 1e3, 0.0


def mu_pT(p: float, T_C: float) -> float:
    """Dynamic viscosity [Pa s] at p [Pa], T [degC] (IAPWS 2008 formulation in iapws)."""
    T = T_C + 273.15
    return _tp._Viscosity(rho_pT(p, T_C), T)


def k_pT(p: float, T_C: float) -> float:
    """Thermal conductivity [W/m/K] at p [Pa], T [degC] (IAPWS 2011 formulation in iapws)."""
    T = T_C + 273.15
    return _tp._ThCond(rho_pT(p, T_C), T)


def mu_ph(p: float, h: float) -> float:
    """Dynamic viscosity [Pa s] at p [Pa], h [J/kg] (single phase, region from h)."""
    st, T = _state_ph(p, h)
    return _tp._Viscosity(1.0 / st["v"], T)


def k_ph(p: float, h: float) -> float:
    """Thermal conductivity [W/m/K] at p [Pa], h [J/kg] (single phase, region from h)."""
    st, T = _state_ph(p, h)
    return _tp._ThCond(1.0 / st["v"], T)
