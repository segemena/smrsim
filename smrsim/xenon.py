"""Xe-135 / I-135 point (0-D) dynamics (step 5c, docs/proposals/step5-presets.md Sec. 5.6,
Q11-Q12 agreed 2026-08-30).

States  x = [I_Xe, X_Xe]   (dimensionless: = 1 at the rated-power equilibrium)
Input   u = [P]            reactor thermal power [W]

Physical one-group balance, with phi = phi0 * P / P0 (the flux-from-power scaling, a stated
assumption -- no FSAR prints a thermal flux for either design, survey App. D.8):

    dI'/dt = gamma_I Sigma_f phi - lam_I I'
    dX'/dt = gamma_Xe Sigma_f phi + lam_I I' - (lam_Xe + sigma_Xe phi) X'

Normalising by the rated-power equilibrium values

    I0' = gamma_I Sigma_f phi0 / lam_I
    X0' = (gamma_I + gamma_Xe) Sigma_f phi0 / (lam_Xe + sigma_Xe phi0)

eliminates Sigma_f and, writing p = P / P0,

    dI/dt = lam_I (p - I)
    dX/dt = lam_Xe_eff [ a p + b I - (1 - c + c p) X ]

    a = gamma_Xe / (gamma_I + gamma_Xe)        (direct fission yield share)
    b = gamma_I  / (gamma_I + gamma_Xe)        (iodine decay share; a + b = 1)
    c = sigma_Xe phi0 / lam_Xe_eff             (burn-off share of the removal)
    lam_Xe_eff = lam_Xe + sigma_Xe phi0        (removal rate at rated flux)

Note: proposal Sec. 5.6 sketches the prefactor as lam_X; the normalisation above shows it is
lam_Xe_eff (the equilibria are identical either way, but the X time constant would be wrong
by the factor 1 - c). Recorded in STATUS_LOG 2026-09-01.

Reactivity: rho_Xe = rho_Xe_eq0 * X (absolute, negative; = rho_Xe_eq0 at rated equilibrium).
The plant adds the DEVIATION rho_Xe_eq0 * (X - X0_ref) through the core's rho_ext path, i.e.
the equilibrium xenon worth at the operating point is absorbed into the reference rod
position (Sec. 5.6); `Plant.outputs` reports the absolute rho_Xe.

The two preset inputs that carry physics are (phi0, rho_Xe_eq0) -- Q11: phi0 sets the time
constants (through c), rho_Xe_eq0 the magnitude. The decay/yield constants are textbook
(Duderstadt & Hamilton Table 15-1; survey App. D.8) -- Q12.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from .integration import output_grid


@dataclass(frozen=True)
class XenonParams:
    phi0: float  # rated-power thermal flux [n/cm^2/s] (assumption, Q11)
    rho_Xe_eq0: float  # equilibrium xenon worth at rated power [-] (absolute, negative)
    P0: float  # rated thermal power [W] (flux scaling phi = phi0 P / P0)
    # textbook constants (Q12: Duderstadt & Hamilton Table 15-1; survey App. D.8)
    gamma_I: float = 0.0639  # I-135 fission yield (U-235 thermal) [-]
    gamma_Xe: float = 0.00237  # Xe-135 direct fission yield [-]
    lam_I: float = 2.93e-5  # I-135 decay constant [1/s] (T_half 6.57 h)
    lam_Xe: float = 2.09e-5  # Xe-135 decay constant [1/s] (T_half 9.2 h)
    sigma_Xe: float = 2.6e-18  # Xe-135 thermal absorption cross-section [cm^2] (2.6e6 b)

    def with_(self, **kw) -> XenonParams:
        return replace(self, **kw)

    # ---- derived constants of the normalised form (docstring above) ----------------------
    @property
    def lam_Xe_eff(self) -> float:
        """Xe removal rate at rated flux, lam_Xe + sigma_Xe phi0 [1/s]."""
        return self.lam_Xe + self.sigma_Xe * self.phi0

    @property
    def abc(self) -> tuple[float, float, float]:
        """(a, b, c) of the normalised X balance."""
        g = self.gamma_I + self.gamma_Xe
        return self.gamma_Xe / g, self.gamma_I / g, self.sigma_Xe * self.phi0 / self.lam_Xe_eff


# --- preset: DCA-2020, 160 MWt (proposal Q11; both numbers are stated assumptions) ---------
# phi0: typical large-PWR 3.5e13 n/cm^2/s scaled by linear heat rate 2.5/5.5 kW/ft -> 1.6e13.
# rho_Xe_eq0: -2,500 pcm (typical PWR -2,600..-3,000, slightly lower at the lower flux).
XENON_DCA2020 = XenonParams(phi0=1.6e13, rho_Xe_eq0=-2500e-5, P0=160e6)

# --- preset: US460, 250 MWt (proposal Q11: 3.9/5.5 kW/ft -> 2.5e13; worth as the DCA) -------
XENON_US460 = XenonParams(phi0=2.5e13, rho_Xe_eq0=-2500e-5, P0=250e6)


class Xenon:
    """Normalised Xe-135 / I-135 pair: 2 slow linear-in-x states (bilinear in power)."""

    nx, nu = 2, 1
    state_names = ("I_Xe", "X_Xe")
    input_names = ("P",)

    def __init__(self, p: XenonParams):
        self.p = p

    def rhs(self, t: float, x: ArrayLike, u: ArrayLike) -> NDArray[np.float64]:
        p = self.p
        i, xx = x
        frac = u[0] / p.P0
        a, b, c = p.abc
        di = p.lam_I * (frac - i)
        dx = p.lam_Xe_eff * (a * frac + b * i - (1.0 - c + c * frac) * xx)
        return np.array([di, dx])

    def reactivity(self, x: ArrayLike) -> float:
        """Absolute xenon worth rho_Xe = rho_Xe_eq0 * X [-]."""
        return self.p.rho_Xe_eq0 * float(np.asarray(x)[1])

    def equilibrium(self, P: float | None = None) -> NDArray[np.float64]:
        """[I_eq, X_eq] at constant power P: I = p, X = p / (1 - c + c p)."""
        p = self.p
        frac = 1.0 if P is None else P / p.P0
        c = p.abc[2]
        return np.array([frac, frac / (1.0 - c + c * frac)])

    def steady_state(
        self, P: float | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        P = self.p.P0 if P is None else P
        return self.equilibrium(P), np.array([P])

    def simulate(
        self,
        x0: ArrayLike,
        u_of_t: Callable[[float], ArrayLike],
        t_end: float,
        dt_out: float = 60.0,
        method: str = "BDF",
        rtol: float = 1e-10,
        atol: float = 1e-12,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # the shared bounded grid (review 2026-11-20 F03: np.arange(0, t_end + 1e-9, dt_out)
        # put the last sample of t_end = 0.3, dt_out = 0.1 outside the integration interval)
        t_eval = output_grid(t_end, dt_out)
        sol = solve_ivp(
            lambda t, x: self.rhs(t, x, u_of_t(t)),
            (0.0, t_end),
            np.asarray(x0, float),
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.t, sol.y.T
