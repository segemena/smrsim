"""Isolated reactor core model (dissertation Ch. 3.1, Eqs. 3.1-3.6, 3.19).

States  x = [P, C, T_F, T_C1, T_C2] (+ C2..Cn, H1..Hm appended at the END: step 6.1b, Q4)
    P     reactor (neutronic) power                  [W]
    C     delayed-neutron precursor (power units)    [W]  (C1 of the six-group form)
    T_F   average fuel temperature                   [degC]
    T_C1  first coolant lump temperature             [degC]
    T_C2  second coolant lump temperature (core out) [degC]

Inputs  u = [rho_ext, T_Ci, p_P]
    rho_ext  external reactivity from control rods   [-]  (absolute, not $)
    T_Ci     core inlet coolant temperature          [degC]
    p_P      primary pressure (for alpha_P feedback) [Pa]

The primary mass flow rate is not a state: it is the algebraic natural-circulation
balance of Eq. 3.19, m_C = sqrt(2 rho beta_t g dL (T_hot - T_cold) / R_p).

Two parameter presets are provided:
  CORE_MATLAB_2016      exact SI conversion of the numbers in Reactor_Core_code_3.m /
                        Complete_Model_Code_3.m (use for validation against the old runs)
  CORE_DISSERTATION_A1  numbers as printed in dissertation Tables 3.1 / A.1
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from . import props
from . import units as U
from .design_points import DCA2020, US460
from .integration import output_grid


@dataclass(frozen=True)
class CoreParams:
    # neutronics
    beta: float = 0.007  # delayed neutron fraction
    Lambda: float = 20e-6  # neutron generation time [s]
    lam: float = 0.1  # precursor decay constant [1/s] (the one-group form, every 2016 preset)
    # Delayed-neutron groups (step-6 gate Q4, 2026-09-03): None = the one-group kinetics of
    # Eqs. 3.1-3.2 with `lam` (bit-identical legacy path); a tuple of (beta_i / beta,
    # lambda_i [1/s]) adds one precursor state per group beyond the first (C2.. appended at
    # the END of the state vector; C stays C1), the total beta unchanged. CORE_DCA2020 /
    # CORE_US460 carry KEEPIN_U235_THERMAL [A, literature].
    groups: tuple[tuple[float, float], ...] | None = None
    # Decay heat (Q4: built, OFF everywhere until step 6b's module-trip scenario): None = the
    # thermal power is the neutronic power P; a tuple of (f_j, lambda_j [1/s]) adds one
    # state H_j per group, dH_j/dt = f_j P - lambda_j H_j, and the heat deposited is
    # P_th = (1 - sum f_j) P + sum lambda_j H_j (= P at steady state). The ANS-5.1 U-235
    # coefficients are typed in when the switch is first used (6b).
    decay_heat: tuple[tuple[float, float], ...] | None = None
    alpha_F: float = -2.16e-5  # fuel temperature coefficient [1/K]
    alpha_C: float = -1.8e-4  # coolant temperature coefficient [1/K]
    alpha_P: float = 0.6e-6 / U.PSI_TO_PA  # primary pressure coefficient [1/Pa]; see note
    # heat transfer
    f_d: float = 0.975  # fraction of power deposited in fuel
    m_F: float = 11252.0  # fuel mass [kg]
    cp_F: float = 467.0  # fuel specific heat [J/kg/K]
    m_C: float = 1466.0  # coolant mass of ONE Mann lump [kg]; the core holds 2 m_C (see rhs)
    cp_C: float = 4960.0  # coolant specific heat [J/kg/K]
    UA_FC: float = 661705.0  # fuel-to-coolant conductance U*A [W/K]
    # natural circulation (Eq. 3.19)
    rho_C: float = 780.3  # core coolant density [kg/m^3] (buoyancy_head "const_beta" only)
    beta_t: float = 1.8587e-3  # volumetric thermal expansion coeff [1/K] ("const_beta" only)
    dL: float = 7.911  # SG centre to core centre height [m]
    R_p: float = 1.0212e-2  # loop flow resistance, SI-consistent with Eq. 3.19
    # Reynolds-dependent loop resistance (step 5a2 gate Q6 = review W4, D30): the flow law
    # uses R_p_eff = R_p (m_C / R_p_m0)^(-R_p_b), i.e. the closed form
    # m_C = (2 rho beta_t g dL dT / (R_p R_p_m0^R_p_b))^(1 / (2 - R_p_b)).
    # R_p_b = 0 (every legacy preset) is exactly Eq. 3.19. With R_p_m0 = the 100 % design
    # flow, the 100 % point is invariant in R_p_b, so R_p is fitted at 100 % and R_p_b
    # alone at 50 % (smrsim.calibrate.fit_flow_law_exponent); b = 0.5 reproduces the FSAR
    # Table 5.1-2 ladder exponent m ~ P^0.40 on the constant-T_avg program.
    R_p_b: float = 0.0  # Reynolds exponent b [-]; 0 = constant R_p
    R_p_m0: float | None = None  # reference flow [kg/s]; required when R_p_b != 0
    # which temperature difference drives buoyancy: "TC1" (as in the 2016 code)
    # or "TC2" (as written in dissertation Eq. 3.15 / 3.19)
    buoyancy_dT: str = "TC1"
    # the FORM of the buoyancy head (step 5e, D40 -> resolved (switch), 2026-09-18):
    #   "const_beta": 2 rho_C beta_t g dL (T_hot - T_Ci), the Boussinesq linearisation of
    #                 Eq. 3.19 with the constant beta_t (every 2016 preset; the default);
    #   "live_rho":   2 g dL [rho(p, T_Ci) - rho(p, T_hot)], the IAPWS density difference
    #                 (CORE_DCA2020 / CORE_US460). beta_t, rho_C and rho_C_live are NOT read
    #                 by the flow law under "live_rho" (they stay for the legacy path).
    # The constant form's dependence on the loop's temperature LEVEL has the wrong sign (D40).
    buoyancy_head: str = "const_beta"
    # property evaluation. Complete_Model_Code_3.m evaluates cp_C and rho_C with XSteamUS at
    # `pres` = 1850 psia and the CURRENT T_C1 every step, and cp_F from a polynomial in T_F
    # [degF]; Reactor_Core_code_3.m keeps all three constant (the defaults here).
    # cp_C_mode: "constant" (cp_C) | "live" (cp at (p, T_C1), the 2016 plant code) |
    # "enthalpy_mean" ((h(T_C2) - h(T_Ci)) / (T_C2 - T_Ci): the primary energy balance in
    # enthalpy form, which is what Table 4.3's 45 K at 160.1 MW implies; step-4 default)
    cp_C_mode: str = "constant"
    rho_C_live: bool = False  # rho_C = rho(p, T_C1) at every call ("const_beta" flow law)
    p_props: float | None = 12.755e6  # [Pa] pressure of the live calls; None -> the p_P input
    # the 2016 code's unit roundings, carried explicitly so the MATLAB presets are exact:
    g: float = 9.80665  # [m/s^2]; the code's acc = 32.174 ft/s^2 = 9.806635 m/s^2
    P_heat_factor: float = 1.0  # heat terms use P_heat_factor * P; the code converts MW to
    # Btu/s with 3412000/3600 = 947.778 (exact 947.817), i.e. 4.1e-5 less heat than P
    # cp_F [Btu/lb/F] = a T^2 + b T + c with T in degF (None -> constant cp_F)
    cp_F_poly_F: tuple[float, float, float] | None = None
    # nominal operating point used to define reactivity-feedback deviations
    P0: float = 160e6  # [W]
    T_F0: float = 504.2  # [degC]
    T_C10: float = 268.3  # [degC]
    T_C20: float = 291.1  # [degC]
    T_Ci0: float = 245.6  # [degC]
    p_P0: float = 12.41e6  # [Pa]

    def with_(self, **kw) -> CoreParams:
        return replace(self, **kw)


# Six delayed-neutron groups, thermal fission of U-235 (Keepin, Physics of Nuclear Kinetics,
# 1965; as tabulated in Duderstadt & Hamilton Table 6-2): (beta_i / beta, lambda_i [1/s]).
# The relative yields sum to 1.000; the absolute beta stays the preset's (FSAR BOC value).
# [A, literature] -- neither FSAR prints group data (core note Sec. 5.4).
KEEPIN_U235_THERMAL: tuple[tuple[float, float], ...] = (
    (0.033, 0.0124),
    (0.219, 0.0305),
    (0.196, 0.111),
    (0.395, 0.301),
    (0.115, 1.14),
    (0.042, 3.01),
)


# --- preset 1: exact conversion of the 2016 MATLAB numbers ----------------------------
_UA_us = 199.7632 * 6275.7  # Btu/hr-ft^2-F * ft^2
_alpha_us = 1.412e-3  # loss coefficient in the wc formula (US)
_alpha_si = _alpha_us * (U.LB_FT3_TO_KG_M3 * U.FT_TO_M**2) / U.LB_TO_KG**2
CORE_MATLAB_2016 = CoreParams(
    beta=0.007,
    Lambda=20e-6,
    lam=0.1,
    alpha_F=-1.2e-5 * 1.8,
    alpha_C=-1e-4 * 1.8,
    alpha_P=0.6e-6 / U.PSI_TO_PA,  # per psi -> per Pa, no degF factor (review 2026-08-25 R1)
    g=32.174 * U.FT_TO_M,
    P_heat_factor=(3412000.0 / 3600.0) / (1e6 / U.BTU_TO_J),
    f_d=0.975,
    m_F=22677.0 * U.LB_TO_KG,
    cp_F=0.1115 * U.BTU_LB_F_TO_J_KG_K,
    m_C=3231.6 * U.LB_TO_KG,
    cp_C=1.1844 * U.BTU_LB_F_TO_J_KG_K,
    UA_FC=_UA_us * U.BTU_TO_J / 3600.0 * 1.8,
    rho_C=48.711 * U.LB_FT3_TO_KG_M3,
    beta_t=1.0326e-3 * 1.8,
    dL=25.9547 * U.FT_TO_M,
    R_p=_alpha_si,
    buoyancy_dT="TC1",
    P0=160e6,
    T_F0=U.F_to_C(939.575),
    T_C10=U.F_to_C(514.993),
    T_C20=U.F_to_C(555.9861),
    T_Ci0=U.F_to_C(474.0),
    p_P0=1799.88 * U.PSI_TO_PA,
)

# --- preset 1b: the core as it sits inside Complete_Model_Code_3.m (step 4) ----------------
# Same constants, but cp_C / rho_C live at 1850 psia and T_C1, cp_F from the code's polynomial
# (0.1075 Btu/lb/F at 939 F instead of 0.1115), and the plant's own reactivity references /
# initial power (159.9365 MW, 1799.88 psia).
CORE_PLANT_2016 = CORE_MATLAB_2016.with_(
    cp_C_mode="live",
    rho_C_live=True,
    p_props=1850.0 * U.PSI_TO_PA,
    cp_F_poly_F=(1e-8, -6e-5, 0.155),
    P0=159.9365e6,
    T_F0=U.F_to_C(939.4165),
    T_C10=U.F_to_C(515.0085),
    T_C20=U.F_to_C(555.9913),
    T_Ci0=U.F_to_C(474.0257),
    p_P0=1799.88 * U.PSI_TO_PA,
)

# --- preset 2: dissertation Tables 3.1 / A.1 --------------------------------------------
CORE_DISSERTATION_A1 = CoreParams()  # defaults above are the Table A.1 numbers

# --- preset 3: DCA-2020, 160 MWt (step 5a, docs/proposals/step5-presets.md Q1-Q5) ----------
# Sources: reference/nuscale_design_data/DESIGN_DATA_SURVEY_2026-08-27.md App. A (FSAR Rev. 5
# Table 4.3-2, Fig. 4.3-13), Sec. 1 (Tables 5.1-1/5.1-2), F9 (fuel mass). Fields not listed
# are carried from the dissertation (cp_F, f_d, lam: no public source; dL and beta_t: see
# below).
#   UA_FC (step 5g, 2026-11-06, docs/proposals/step5g-ua-fc.md Q1 (a) / Q3 (a); D47): derived
#   from the volume-average fuel temperature the FSAR's Ch. 15 analysis starts from --
#   Fig. 15.2-12 [F] 940 F at t = 0, Table 15.2-8 [P] 102 % / T_avg 535 F -- by the model's
#   own fuel balance, f_d P_case / (T_F,avg - T_avg) = 707.2 kW/K (DCA2020.ua_fc; the 2016
#   value 661.7 was carried until then, within 7 %). The analyses bias the initial fuel
#   temperature high for heat-up events (review 2026-11-06 R3), so it is more likely a lower
#   bound of the nominal conductance. T_F0 follows: T_C10 + f_d P0 / UA_FC. DYSN's lumped-rod
#   route puts it at a gap conductance of ~2,700 W/m2/K, a fresh open helium gap (DYSN note
#   Sec. 5, F-4 addendum).
#   dL 7.911 m: carried (2016, Complete_Model_Code_3.m H = 25.9547 ft); consistent with
#   FSAR Table 4.4-1 / 4.4-7 to -1.5 / -0.6 % of the mid-span estimate (SG bundle spanning
#   the upper riser), same riser height 43.3 ft in both designs (RCS note Sec. 3.3).
#   Loop law (step 5e, 2026-09-18, docs/proposals/step5e-live-rho-buoyancy.md Q1-Q2):
#   buoyancy_head "live_rho" with the full core rise (buoyancy_dT "TC2", as dissertation
#   Eq. 3.15 / 3.19 and PNE Eq. 10 write it): K = 2 g dL [rho(T_Ci) - rho(T_C2)], rho from
#   IAPWS at the pressurizer pressure. beta_t (1.8587e-3 /K, 2016 Table A.1) and rho_C are
#   carried but NOT read. R_p is then the loop's physical resistance: 0.999 x the
#   ladder-implied R_100 = 0.04433 Pa s2/kg2 (D35 closes as an identity). Until 5e:
#   "const_beta" / "TC1", R_p 1.634944536635246e-2 = 0.369 R_100, b 0.5427429349907987
#   (the 100 % fit identified only the product of the D5 half-rise proxy and the carried
#   beta_t with the resistance; the level dependence had the wrong sign, D40).
#   beta 0.0059, Lambda 18.35 us: BOC (Q1).  alpha_F -3.33e-5 /K: best-estimate Doppler band
#   midpoint (-1.63 .. -2.07 pcm/F).  alpha_C -3.4e-4 /K: Fig. 4.3-13 (MTC at full power)
#   read at T_avg 543 F, midpoint of the -5.5 .. -32.5 pcm/F band (Q2; the edges are
#   ALPHA_C_DCA2020_BAND; "-32" here until 2026-09-17, a misquote).  m_F 10,687 kg: pellet
#   geometry, dish neglected (Q3).  m_C: core region 89 ft3 x rho(12.755 MPa, T_avg 284.1 C,
#   Table 5.1-2 / Q14) / 2 per Mann lump -- the same T_avg convention as CORE_US460 (review
#   2026-09-02 R5: both presets take the density at the FSAR T_avg of the design point) --
#   Mann lump (Q4).  R_p: FITTED by smrsim.calibrate.fit_loop_resistance so that 160 MW at
#   T_Ci = 258.1 C carries 587.0 kg/s (Table 5.1-2 best-estimate flow), 2026-08-30 (Q5),
#   re-fitted under the live-density head 2026-09-18 (5e Q4); the core steady state there
#   is T_C1 284.04 / T_C2 309.99 C (FSAR T_hot 310.1), the same under both forms.
#   R_p_b: FITTED by smrsim.calibrate.fit_flow_law_exponent at the 50 % ladder point
#   (443.7 kg/s on the constant-T_avg program), 2026-08-30 step 5a2 (gate Q6, D30 ->
#   resolved (switch)), re-fitted 2026-09-18: b = 0.498 = the FSAR ladder's own 50-100 %
#   exponent (0.495); R_p_m0 = 587.0 makes the 100 % point invariant in b. Ladder checks:
#   75 % +0.17 %, 15 % -2.30 % (const_beta: +0.21 / -2.86 %; constant R_p: +2.3 / +11.6 %).
# Energy bookkeeping in enthalpy form, rho live at the pressurizer pressure (as
# PLANT_DISSERTATION, D24).
# Design-point literals (p_P 12.755 MPa, core region 89 ft3, T_avg 284.1 C, 587.0 kg/s,
# 160 MW, T_cold 258.1 C) come from smrsim.design_points.DCA2020 (audit C3, 2026-09-03).
_UA_FC_DCA = DCA2020.ua_fc(CoreParams.f_d)  # [W/K] 707.2 kW/K (step 5g)
CORE_DCA2020 = CoreParams(
    beta=0.0059,
    Lambda=18.35e-6,
    alpha_F=-3.33e-5,
    alpha_C=-3.4e-4,
    m_F=10687.0,
    m_C=props.rho_pT(DCA2020.p_P, DCA2020.T_avg) * DCA2020.V_core / 2.0,
    UA_FC=_UA_FC_DCA,
    groups=KEEPIN_U235_THERMAL,  # step-6 gate Q4 (b'), 2026-09-03; decay heat stays None
    cp_C_mode="enthalpy_mean",
    rho_C_live=True,
    p_props=None,
    buoyancy_head="live_rho",  # step 5e (D40); until 2026-09-18 "const_beta" / "TC1"
    buoyancy_dT="TC2",
    R_p=4.425982868699661e-2,
    R_p_b=0.49820828424441727,
    R_p_m0=DCA2020.m_P,
    P0=DCA2020.P,
    T_F0=284.0445 + CoreParams.f_d * DCA2020.P / _UA_FC_DCA,  # 504.63 C (519.80 until 5g)
    T_C10=284.0445,
    T_C20=309.9891,
    T_Ci0=DCA2020.T_cold,
    p_P0=DCA2020.p_P,
)
# --- preset 4: US460 (NPM-20), 250 MWt (step 5b, docs/proposals/step5-presets.md Sec. 5.5,
# Q9 = (a) BOC) ------------------------------------------------------------------------------
# Sources: survey App. C (FSAR Rev. 2 Tables 4.3-2, 5.1-1, 5.1-2 -- use the Rev. 2 flow/
# temperature pair). Everything not listed = CORE_DCA2020 (m_F 10,687 kg: same printed
# lattice, F9; cp_F, f_d, lam: carried, no public source; UA_FC (step 5g, Q2 (b)): from
# Fig. 15.2-12 [F] 1085 F at t = 0 with Table 15.2-8 [P] 102 % / T_avg 545 F, 828.8 kW/K
# (US460.ua_fc; the 15.1.5 read 1091 F is the check, US460_CH15_FUEL_CHECK, 800.6 kW/K;
# the 2016 value 661.7 carried until then, 19 % low); dL 7.911 m and the
# live-density loop law as in CORE_DCA2020 -- the US460 riser is the same 43.3 ft, Table
# 4.4-7, dL -0.6 % of the mid-span estimate; R_p = 1.010 x the ladder-implied R_100 =
# 0.03575 Pa s2/kg2, the Rev. 2 pair's own 0.8 % imbalance, D35 closes. Until 5e
# (2026-09-18): "const_beta" / "TC1", R_p 1.360888386435124e-2 = 0.381 R_100, b
# 0.2925443010760457).
#   beta 0.0064, Lambda 30e-6 s: BOC (Q9 (a); EOC 0.0048 / 10e-6 is a 3x stiffer
#   sensitivity case).  alpha_F -3.9168e-5 /K = midpoint of the printed Doppler band
#   -2.1e-3..-4.7e-3 $/F x beta 0.0064 x 1.8.  alpha_C -8.64e-4 /K = -0.075 $/F x beta_BOC
#   0.0064 x 1.8: the midpoint of FSAR Rev. 2 Fig. 4.3-15's MTC envelope at 100 % (least /
#   most negative -0.010 / -0.140 $/F, ML25099A249 p. 4.3-42), read the same way as
#   CORE_DCA2020's Fig. 4.3-13 value (H2-alpha, user decision 2026-09-02; docs/notes/
#   fsar_core/ Sec. 5.2; D33 second amendment). The envelope edges with the same beta are
#   ALPHA_C_US460_BAND (the sensitivity pair); the most-negative value x beta_EOC is
#   ALPHA_C_US460_CH15 (the Ch. 15 replica of step 6). With it the model's fixed-inlet
#   static power coefficient at 100 % (core steady states 1 % apart, validate_plant_dca.py
#   Sec. 5) is -40.4 pcm/%, at the most-negative edge of Fig. 4.3-17's -25..-40 band: that
#   band constrains the SUM of the model's too-weak Doppler share and too-strong fixed-inlet
#   moderator share (note Sec. 3.4), so the tests REPORT it and no longer pin it. History:
#   5b carried -1.152e-3 /K (the most-negative curve's 0..100 % midpoint, -48.8 pcm/%,
#   review 2026-09-02 R1); W1 (2026-09-02) -5.94e-4 /K (the Fig. 4.3-17 band midpoint,
#   -32.5 pcm/%). The $ -> dk/k conversion is a +-25 % ambiguity (two printed betas).
#   m_C: core region 88 ft3 (Rev. 2) x rho(13.79 MPa, T_avg 282.22 C) / 2 per Mann lump.
#   R_p: FITTED by smrsim.calibrate.fit_loop_resistance so that 250 MW at T_Ci =
#   249.556 C (481.2 F) carries 726.8 kg/s (Rev. 2 best-estimate flow), 2026-09-01; the
#   core steady state there is T_C1 282.47 / T_C2 315.38 C (FSAR T_hot 314.89: the model's
#   enthalpy-mean dT is 0.5 K wider because the FSAR's own pair carries 247.9 MW, 99.2 %).
#   R_p_b: FITTED by fit_flow_law_exponent at the 50 % ladder point (564.8 kg/s on the
#   constant-T_avg 282.22 C program); R_p_m0 = 726.8 keeps the 100 % point invariant.
#   Both re-fitted under the live-density head 2026-09-18 (5e Q4): b = 0.201 = the FSAR
#   ladder's own 50-100 % exponent (0.200). Ladder checks: 20 % -0.31 %, 75 % -0.06 %
#   (Table 5.1-2; const_beta: -1.07 / +0.08 %).
# Design-point literals (p_P 2,000 psia, core region 88 ft3, T_avg 540.0 F, 726.8 kg/s,
# 250 MW, T_cold 481.2 F) come from smrsim.design_points.US460 (audit C3, 2026-09-03).
_UA_FC_US = US460.ua_fc(CoreParams.f_d)  # [W/K] 828.8 kW/K (step 5g)
CORE_US460 = CORE_DCA2020.with_(
    beta=0.0064,
    Lambda=30e-6,
    alpha_F=-3.9168e-5,
    alpha_C=-8.64e-4,
    m_C=props.rho_pT(US460.p_P, US460.T_avg) * US460.V_core / 2.0,
    UA_FC=_UA_FC_US,
    R_p=3.6114670757565866e-2,
    R_p_b=0.20130469625009137,
    R_p_m0=US460.m_P,
    P0=US460.P,
    T_F0=282.4664 + CoreParams.f_d * US460.P / _UA_FC_US,  # 576.58 C (650.83 until 5g)
    T_C10=282.4664,
    T_C20=315.3772,
    T_Ci0=US460.T_cold,
    p_P0=US460.p_P,
)
# FSAR Rev. 2 Fig. 4.3-15's MTC envelope edges at 100 % (least / most negative -0.010 /
# -0.140 $/F) x beta_BOC 0.0064 x 1.8: the sensitivity pair around CORE_US460.alpha_C
# (H2-alpha, 2026-09-02; D33). Until then: the Fig. 4.3-17 band edges mapped through the
# model's split, (-3.37e-4, -8.51e-4) (W1).
ALPHA_C_US460_BAND = (-1.152e-4, -1.613e-3)  # [1/K]
# FSAR Rev. 5 Fig. 4.3-13's MTC band at full power read at the Table 5.1-2 T_avg 543.3 F
# (least / most negative -5.5 / -32.5 pcm/F, docs/notes/fsar_core/ Sec. 2.2 / 3.1) x 1.8: the
# sensitivity pair around CORE_DCA2020.alpha_C (its midpoint -3.42e-4, carried as -3.4e-4);
# the most-negative edge is ALPHA_C_DCA2020_CH15. Part-2 isolated-core cases (review
# 2026-09-10 R4 / W3).
ALPHA_C_DCA2020_BAND = (-5.5e-5 * 1.8, -3.25e-4 * 1.8)  # [1/K]
# The most-negative MTC at 100 % x beta_EOC 0.0048 x 1.8: the Ch. 15 coefficient set (most
# negative MTC, EOC) for the step-6 replica of 15.1.3 (docs/notes/fsar_core/ Sec. 5.1).
ALPHA_C_US460_CH15 = -1.210e-3  # [1/K]
# The Ch. 15.1.3 coefficient set of the step-6.4 replica (core note Sec. 5.1 / 9: "most
# negative MTC, least negative Doppler"): DCA most-negative MTC at 100 % -58.5 pcm/K (core note
# Sec. 3.4, Fig. 4.3-13 [F]) and the least-negative best-estimate Doppler -1.63 pcm/F (Table
# 4.3-2 [P]); US460 least-negative Doppler -2.1e-3 $/F x beta_BOC 0.0064 x 1.8 (Fig. 4.3-15
# band edge, the comment above CORE_US460). alpha_C for the US460 = ALPHA_C_US460_CH15.
ALPHA_C_DCA2020_CH15 = -5.85e-4  # [1/K]
ALPHA_F_DCA2020_CH15 = -1.63e-5 * 1.8  # [1/K]
ALPHA_F_US460_CH15 = -2.1e-3 * 0.0064 * 1.8  # [1/K]

# Note on alpha_P: Complete_Model_Code_3.m uses alphap = 0.6e-6 in alphap*(pP - 1799.88) with
# pP in psia, i.e. 0.6e-6 /psi = 8.70e-11 /Pa. Table A.1 prints 1.08e-6 "/degC" = 0.6e-6 x 1.8:
# the degF->K factor that belongs to alpha_F and alpha_C was applied to a pressure coefficient
# (a units typo). Both presets use the code's 0.6e-6 /psi. CORE_MATLAB_2016 carried the same
# spurious 1.8 until the 2026-08-25 review (R1); it was latent because Reactor_Core_code_3.m
# has no pressure term and every isolated-core run holds p_P at p_P0. The coupled plant
# (Complete_Model_Code_3.m, step 4) does carry the term.


class ReactorCore:
    """Isolated core: 5 ODE states (+ one per delayed group beyond the first, + one per
    decay-heat group, appended at the END: Q4), algebraic natural-circulation flow."""

    nx, nu = 5, 3
    state_names = ("P", "C", "T_F", "T_C1", "T_C2")
    input_names = ("rho_ext", "T_Ci", "p_P")

    def __init__(self, p: CoreParams = CORE_DISSERTATION_A1):
        self.p = p
        # kinetics tables (the one-group form is (1, lam)); instance attributes shadow the
        # 5-state class attributes only when a switch is on, so every legacy index holds
        self.groups = ((1.0, p.lam),) if p.groups is None else tuple(p.groups)
        self.dh_groups = () if p.decay_heat is None else tuple(p.decay_heat)
        if p.groups is not None and abs(sum(a for a, _ in self.groups) - 1.0) > 1e-6:
            raise ValueError("groups: the relative yields beta_i / beta must sum to 1")
        n_cx = len(self.groups) - 1
        if n_cx or self.dh_groups:
            self.nx = 5 + n_cx + len(self.dh_groups)
            self.state_names = (
                ReactorCore.state_names
                + tuple(f"C{i}" for i in range(2, len(self.groups) + 1))
                + tuple(f"H{j}" for j in range(1, len(self.dh_groups) + 1))
            )
        self._a = np.array([a for a, _ in self.groups])
        self._lam = np.array([lam for _, lam in self.groups])
        self._f_dh = np.array([f for f, _ in self.dh_groups])
        self._lam_dh = np.array([lam for _, lam in self.dh_groups])
        self._generalised = p.groups is not None or p.decay_heat is not None

    def thermal_power(self, x: ArrayLike) -> float:
        """Heat deposited [W]: P with no decay-heat model, else (1 - sum f_j) P + sum
        lambda_j H_j (equal to P at steady state)."""
        x = np.asarray(x, float)
        if not self.dh_groups:
            return float(x[0])
        H = x[5 + len(self.groups) - 1 :]
        return float((1.0 - self._f_dh.sum()) * x[0] + self._lam_dh @ H)

    # ---- properties ------------------------------------------------------------------
    def properties(
        self, T_F: float, T_C1: float, T_C2: float, T_Ci: float, p_P: float | None = None
    ) -> tuple[float, float, float]:
        """(cp_F, cp_C, rho_C) at the current state per the cp_C_mode / rho_C_live switches."""
        p = self.p
        pp = p.p_props if p.p_props is not None else (p.p_P0 if p_P is None else p_P)
        cp_F = p.cp_F
        if p.cp_F_poly_F is not None:
            a, b, c = p.cp_F_poly_F
            TF = U.C_to_F(T_F)
            cp_F = (a * TF**2 + b * TF + c) * U.BTU_LB_F_TO_J_KG_K
        if p.cp_C_mode == "constant":
            cp_C = p.cp_C
        elif p.cp_C_mode == "live":
            cp_C = props.cp_pT(pp, T_C1)
        elif p.cp_C_mode == "enthalpy_mean":
            dT = T_C2 - T_Ci
            if abs(dT) < 1e-6:
                cp_C = props.cp_pT(pp, T_C1)
            else:
                cp_C = (props.h_pT(pp, T_C2) - props.h_pT(pp, T_Ci)) / dT
        else:
            raise ValueError(f"unknown cp_C_mode {p.cp_C_mode!r}")
        rho_C = props.rho_pT(pp, T_C1) if p.rho_C_live else p.rho_C
        return cp_F, cp_C, rho_C

    # ---- algebraic relations ---------------------------------------------------------
    def head(self, T_C1: float, T_C2: float, T_Ci: float, p_P: float | None = None) -> float:
        """The driving density difference of the loop law [kg/m^3] per `buoyancy_head`:
        rho_C beta_t (T_hot - T_Ci) ("const_beta") or rho(T_Ci) - rho(T_hot) ("live_rho"),
        T_hot per `buoyancy_dT`; clipped at zero. The head is g dL times it."""
        p = self.p
        T_hot = T_C1 if p.buoyancy_dT == "TC1" else T_C2
        pp = p.p_props if p.p_props is not None else (p.p_P0 if p_P is None else p_P)
        if p.buoyancy_head == "const_beta":
            rho_C = props.rho_pT(pp, T_C1) if p.rho_C_live else p.rho_C
            return rho_C * p.beta_t * max(T_hot - T_Ci, 0.0)
        if p.buoyancy_head == "live_rho":
            return max(props.rho_pT(pp, T_Ci) - props.rho_pT(pp, T_hot), 0.0)
        raise ValueError(f"unknown buoyancy_head {p.buoyancy_head!r}")

    def flow(self, T_C1: float, T_C2: float, T_Ci: float, p_P: float | None = None) -> float:
        p = self.p
        K = 2.0 * p.g * p.dL * self.head(T_C1, T_C2, T_Ci, p_P)
        if p.R_p_b == 0.0:
            return np.sqrt(K / p.R_p)
        if p.R_p_m0 is None:
            raise ValueError("R_p_b != 0 requires R_p_m0 (the reference flow of the Re term)")
        # R_p_eff = R_p (m/m0)^-b  =>  m^(2-b) = K / (R_p m0^b), closed form (step 5a2 Q6)
        return (K / (p.R_p * p.R_p_m0**p.R_p_b)) ** (1.0 / (2.0 - p.R_p_b))

    def reactivity(self, x: ArrayLike, u: ArrayLike) -> float:
        p = self.p
        T_F, T_C1, T_C2 = x[2], x[3], x[4]
        rho_ext, _, p_P = u
        return (
            rho_ext
            + p.alpha_F * (T_F - p.T_F0)
            + 0.5 * p.alpha_C * ((T_C1 - p.T_C10) + (T_C2 - p.T_C20))
            + p.alpha_P * (p_P - p.p_P0)
        )

    # ---- ODE right-hand side ---------------------------------------------------------
    def rhs(self, t: float, x: ArrayLike, u: ArrayLike) -> NDArray[np.float64]:
        p = self.p
        x = np.asarray(x, float)
        P, C, T_F, T_C1, T_C2 = x[:5]
        _, T_Ci, _ = u
        rho = self.reactivity(x, u)
        p_P = u[2]
        m_C = self.flow(T_C1, T_C2, T_Ci, p_P)
        cp_F, cp_C, _ = self.properties(T_F, T_C1, T_C2, T_Ci, p_P)
        q_FC = p.UA_FC * (T_F - T_C1)
        if not self._generalised:
            # the one-group form of Eqs. 3.1-3.2, verbatim (every 2016 preset; bit-identical)
            P_h = p.P_heat_factor * P
            dP = (rho - p.beta) / p.Lambda * P + p.lam * C
            dC = p.beta / p.Lambda * P - p.lam * C
            tail = ()
        else:
            ng = len(self.groups)
            C_all = np.concatenate([[C], x[5 : 4 + ng]])
            dP = (rho - p.beta) / p.Lambda * P + float(self._lam @ C_all)
            dC_all = self._a * p.beta / p.Lambda * P - self._lam * C_all
            dC = dC_all[0]
            H = x[4 + ng :]
            dH = self._f_dh * P - self._lam_dh * H
            P_h = p.P_heat_factor * self.thermal_power(x)
            tail = np.concatenate([dC_all[1:], dH])
        dT_F = (p.f_d * P_h - q_FC) / (p.m_F * cp_F)
        # Mann model, as in Reactor_Core_code_3.m: two lumps of mass m_C each, half of the
        # heat to each lump (hence 2 m_C cp_C), flow m_C/m_C through each, fuel -> lump 1
        cc = 2.0 * p.m_C * cp_C
        dT_C1 = ((1 - p.f_d) * P_h + q_FC) / cc - (m_C / p.m_C) * (T_C1 - T_Ci)
        dT_C2 = ((1 - p.f_d) * P_h + q_FC) / cc - (m_C / p.m_C) * (T_C2 - T_C1)
        if not self._generalised:
            return np.array([dP, dC, dT_F, dT_C1, dT_C2])
        return np.concatenate([[dP, dC, dT_F, dT_C1, dT_C2], tail])

    # ---- steady state ----------------------------------------------------------------
    def steady_state(
        self, P: float | None = None, T_Ci: float | None = None, p_P: float | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Consistent steady state for given power and inlet temperature.

        Solves the algebraic balance: for a given P, T_Ci the flow, T_C1, T_C2 and T_F follow
        from zero time derivatives; rho_ext is whatever cancels feedback (returned as input).
        """
        p = self.p
        P = p.P0 if P is None else P
        T_Ci = p.T_Ci0 if T_Ci is None else T_Ci
        p_P = p.p_P0 if p_P is None else p_P
        C = p.beta / (p.Lambda * p.lam) * P
        # from dT_C1=0 and dT_C2=0 with q_FC = f_d P at steady state:
        #   m_C (T_C1 - T_Ci) = P/(2 cp_C)  and  m_C (T_C2 - T_C1) = P/(2 cp_C)
        # combined with the buoyancy flow law -> solve scalar equation for T_C1
        from scipy.optimize import brentq

        P_h = p.P_heat_factor * P

        def resid(T_C1):
            T_C2 = 2 * T_C1 - T_Ci
            cp_C = self.properties(T_C1, T_C1, T_C2, T_Ci, p_P)[1]
            return self.flow(T_C1, T_C2, T_Ci, p_P) * (T_C1 - T_Ci) - P_h / (2 * cp_C)

        T_C1 = brentq(resid, T_Ci + 1e-6, T_Ci + 200.0)
        T_C2 = 2 * T_C1 - T_Ci
        T_F = T_C1 + p.f_d * P_h / p.UA_FC
        x0 = np.array([P, C, T_F, T_C1, T_C2])
        if self._generalised:
            # C_i = (beta_i / beta) beta P / (Lambda lambda_i); H_j = f_j P / lambda_j
            C_all = self._a * p.beta / (p.Lambda * self._lam) * P
            x0[1] = C_all[0]
            H = self._f_dh * P / self._lam_dh if self.dh_groups else np.empty(0)
            x0 = np.concatenate([x0, C_all[1:], H])
        u0 = np.array([-self.reactivity(x0, (0.0, T_Ci, p_P)), T_Ci, p_P])
        return x0, u0

    # ---- simulation helpers ----------------------------------------------------------
    def simulate(
        self,
        x0: ArrayLike,
        u_of_t: Callable[[float], ArrayLike],
        t_end: float,
        dt_out: float = 0.01,
        method: str = "BDF",
        rtol: float = 1e-8,
        atol: float = 1e-8,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        t_eval = output_grid(t_end, dt_out)
        sol = solve_ivp(
            lambda t, x: self.rhs(t, x, u_of_t(t)),
            (0.0, t_end),
            x0,
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:  # step 5f (audit F11): a failed solve is not a trajectory
            raise RuntimeError(f"ReactorCore.simulate: {sol.message} (reached t = {sol.t[-1]:g} s)")
        return sol.t, sol.y.T

    def simulate_euler(
        self, x0: ArrayLike, u_of_t: Callable[[float], ArrayLike], t_end: float, dt: float = 0.005
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Fixed-step forward Euler, matching the 2016 MATLAB scripts (validation only)."""
        n = int(round(t_end / dt)) + 1
        t = np.arange(n) * dt
        X = np.empty((n, self.nx))
        x = np.array(x0, float)
        for i in range(n):
            X[i] = x
            x = x + dt * self.rhs(t[i], x, u_of_t(t[i]))
        return t, X
