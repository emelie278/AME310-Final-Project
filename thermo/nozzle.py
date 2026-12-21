"""Converging-diverging rocket nozzle: steady-state, steady-flow (SSSF) device.

Assumptions
-----------
* Quasi-one-dimensional, adiabatic, steady flow of an ideal gas with constant
  specific heats. Stagnation conditions equal the tank conditions (gas velocity
  inside the tank is negligible), so P0 = P_tank and T0 = T_tank.
* Isentropic flow everywhere except across a normal shock (when one forms).
* Optional discharge coefficient C_d scales the mass flow for real throats.

SSSF energy equation (q = w = 0, dPE = 0):   h0 = h_e + V_e^2 / 2
Thrust:        F   = mdot V_e + (P_e - P_a) A_e
Specific impulse:  Isp = F / (mdot g0)
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from .gases import Gas, G0


# ---------------------------------------------------------------------------
# Isentropic-flow relations
# ---------------------------------------------------------------------------
def T_ratio(M, k):
    """T/T0 for isentropic flow."""
    return 1.0 / (1.0 + 0.5 * (k - 1.0) * M * M)


def P_ratio(M, k):
    """P/P0 for isentropic flow."""
    return T_ratio(M, k) ** (k / (k - 1.0))


def area_ratio(M, k):
    """A/A* as a function of Mach number."""
    return (1.0 / M) * ((2.0 / (k + 1.0)) * (1.0 + 0.5 * (k - 1.0) * M * M)) ** (
        (k + 1.0) / (2.0 * (k - 1.0)))


@lru_cache(maxsize=4096)
def mach_from_area(eps, k, supersonic=True):
    """Invert the area-Mach relation with Brent's method (bracketed root)."""
    if eps <= 1.0 + 1e-12:
        return 1.0
    f = lambda M: area_ratio(M, k) - eps
    if supersonic:
        return brentq(f, 1.0 + 1e-9, 50.0, xtol=1e-12)
    return brentq(f, 1e-9, 1.0 - 1e-9, xtol=1e-12)


def critical_pressure_ratio(k):
    """P*/P0, the throat pressure ratio at which the flow chokes."""
    return (2.0 / (k + 1.0)) ** (k / (k - 1.0))


def choked_flux_parameter(k):
    """Gamma(k) in  mdot = Gamma * A* * P0 / sqrt(R T0)."""
    return np.sqrt(k) * (2.0 / (k + 1.0)) ** ((k + 1.0) / (2.0 * (k - 1.0)))


def normal_shock_p_ratio(M1, k):
    """Static-pressure ratio P2/P1 across a normal shock."""
    return 1.0 + 2.0 * k / (k + 1.0) * (M1 * M1 - 1.0)


def optimum_area_ratio(P0, Pa, k):
    """Area ratio that expands exactly to the ambient pressure (Pe = Pa)."""
    if Pa <= 0 or Pa >= P0 * critical_pressure_ratio(k):
        return 1.0
    Me = np.sqrt(2.0 / (k - 1.0) * ((P0 / Pa) ** ((k - 1.0) / k) - 1.0))
    return area_ratio(Me, k)


def plume_geometry(k, Me, Pe, Pa):
    """Size of the free jet leaving the nozzle, in units of the exit radius r_e.

    Underexpanded (Pe > Pa): the jet expands until its pressure reaches Pa. Treating the jet
    boundary as an isentropic expansion of the exit flow, the widest section is
        (r_max/r_e)^2 = A(M_a)/A(M_e),   P0e = Pe/(Pe/P0)(M_e),  M_a from Pa and P0e.
    The Mach disk (normal shock closing the first barrel) sits at the Ashkenas-Sherman distance
        x_disk / d_e = 0.67 sqrt(Pe/Pa)   (empirical, sonic-orifice jets).
    Overexpanded (Pe < Pa): the jet is compressed to Pa and contracts, same area relation with M_a < M_e.
    Returns dict(r_max, x_disk, barrel_len) with r_max and lengths in units of r_e (x_disk = nan if no disk).
    """
    out = dict(r_max=1.0, x_disk=float("nan"), barrel_len=1.0)
    if not (np.isfinite(Pe) and Pa > 0 and Me > 1.0):
        return out
    P0e = Pe / P_ratio(Me, k)                     # stagnation pressure of the exit stream
    if P0e <= Pa:
        return out
    Ma = np.sqrt(2.0 / (k - 1.0) * ((P0e / Pa) ** ((k - 1.0) / k) - 1.0))
    Ma = max(Ma, 1.0001)
    out["r_max"] = float(np.sqrt(area_ratio(Ma, k) / area_ratio(Me, k)))
    if Pe > Pa:
        out["x_disk"] = float(0.67 * 2.0 * np.sqrt(Pe / Pa))      # 0.67 d_e sqrt(Pe/Pa), d_e = 2 r_e
        out["barrel_len"] = out["x_disk"]
    else:
        out["barrel_len"] = float(2.0 * out["r_max"] * np.sqrt(abs(Pa / Pe - 1.0)) + 2.0)
    return out


# ---------------------------------------------------------------------------
# Full nozzle operating point
# ---------------------------------------------------------------------------
REGIMES = {
    "no_flow": "No flow (tank at or below ambient)",
    "subsonic": "Unchoked - subsonic throughout",
    "shock_in_nozzle": "Choked - normal shock inside nozzle",
    "overexpanded": "Choked - overexpanded (oblique shocks at exit)",
    "ideal": "Choked - ideally expanded (Pe = Pa)",
    "underexpanded": "Choked - underexpanded (expansion fans at exit)",
}


def nozzle_performance(gas: Gas, P0: float, T0: float, Pa: float,
                       d_throat: float, eps: float, Cd: float = 1.0) -> dict:
    """Operating point of the nozzle fed from stagnation state (P0, T0).

    Parameters
    ----------
    d_throat : throat diameter [m]
    eps      : exit-to-throat area ratio Ae/A* [-]
    Cd       : discharge coefficient applied to mass flow [-]
    """
    k, R, cp = gas.k, gas.R, gas.cp
    At = 0.25 * np.pi * d_throat ** 2
    Ae = eps * At
    out = dict(regime="no_flow", mdot=0.0, Me=0.0, Pe=Pa, Te=T0, Ve=0.0,
               thrust=0.0, Isp=0.0, Cf=0.0, At=At, Ae=Ae, P0=P0, T0=T0, Pa=Pa,
               Pe_design=np.nan, Pe_shock_exit=np.nan, separation_risk=False,
               energy_residual=0.0, shock_area_ratio=np.nan)
    if P0 <= Pa * (1.0 + 1e-9):
        return out

    # Exit pressures that bound the flow regimes for this area ratio
    M_sub = mach_from_area(eps, k, supersonic=False)
    M_sup = mach_from_area(eps, k, supersonic=True)
    Pe_sub = P0 * P_ratio(M_sub, k)                       # choked, subsonic exit
    Pe_sup = P0 * P_ratio(M_sup, k)                       # design (supersonic) exit
    Pe_ns = Pe_sup * normal_shock_p_ratio(M_sup, k)       # normal shock at exit plane
    out["Pe_design"], out["Pe_shock_exit"] = Pe_sup, Pe_ns
    mdot_choked = Cd * choked_flux_parameter(k) * At * P0 / np.sqrt(R * T0)

    if Pa >= Pe_sub:
        # Unchoked: exit is subsonic and matches ambient pressure
        Me = np.sqrt(2.0 / (k - 1.0) * ((P0 / Pa) ** ((k - 1.0) / k) - 1.0))
        Te = T0 * T_ratio(Me, k)
        Ve = Me * np.sqrt(k * R * Te)
        rho_e = Pa / (R * Te)
        mdot = Cd * rho_e * Ve * Ae
        Pe, regime = Pa, "subsonic"
    elif Pa > Pe_ns:
        # Choked with a normal shock inside the diverging section. The exit is
        # subsonic with Pe = Pa. Using mass conservation across the shock
        # (P0 A* = P02 A2*), the exit Mach number satisfies
        #   (Pe/P0)(Ae/A*) = Gamma_A / (Me sqrt(1 + (k-1)/2 Me^2))
        mdot = mdot_choked
        Gam_A = (2.0 / (k + 1.0)) ** ((k + 1.0) / (2.0 * (k - 1.0)))
        target = (Pa / P0) * eps
        g = lambda M: Gam_A / (M * np.sqrt(1.0 + 0.5 * (k - 1.0) * M * M)) - target
        Me = brentq(g, 1e-6, 1.0)
        Te = T0 * T_ratio(Me, k)
        Ve = Me * np.sqrt(k * R * Te)
        Pe, regime = Pa, "shock_in_nozzle"
        # Locate the shock: stagnation-pressure ratio across it gives M1
        P02 = Pa / P_ratio(Me, k)
        p0_ratio = P02 / P0
        def p0_loss(M1):
            a = ((k + 1) * M1 ** 2 / ((k - 1) * M1 ** 2 + 2)) ** (k / (k - 1))
            b = ((k + 1) / (2 * k * M1 ** 2 - (k - 1))) ** (1 / (k - 1))
            return a * b - p0_ratio
        try:
            M1 = brentq(p0_loss, 1.0 + 1e-9, M_sup)
            out["shock_area_ratio"] = area_ratio(M1, k)
        except ValueError:
            pass
    else:
        mdot = mdot_choked
        Me = M_sup
        Te = T0 * T_ratio(Me, k)
        Ve = Me * np.sqrt(k * R * Te)
        Pe = Pe_sup
        if abs(Pe - Pa) <= 0.02 * Pa:
            regime = "ideal"
        elif Pe < Pa:
            regime = "overexpanded"
        else:
            regime = "underexpanded"
        # Summerfield criterion: separation likely when Pe < ~0.4 Pa
        out["separation_risk"] = Pe < 0.4 * Pa

    thrust = mdot * Ve + (Pe - Pa) * Ae
    out.update(regime=regime, mdot=mdot, Me=Me, Pe=Pe, Te=Te, Ve=Ve,
               thrust=thrust,
               Isp=thrust / (mdot * G0) if mdot > 0 else 0.0,
               Cf=thrust / (P0 * At),
               # SSSF energy equation check:  h0 - (h_e + Ve^2/2) should be 0
               energy_residual=cp * T0 - (cp * Te + 0.5 * Ve * Ve))
    return out
