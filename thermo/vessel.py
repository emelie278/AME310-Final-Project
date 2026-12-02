"""Pressure vessel: the transient control volume.

Geometry: cylinder of inner radius r and straight length L with two
hemispherical heads, so V = pi r^2 L + (4/3) pi r^3.

Thermodynamics (uniform state inside the tank, rigid walls, no shaft work):
    mass:    dm/dt = mdot_in - mdot_out
    energy:  dU/dt = mdot_in h_in - mdot_out h_tank + Qdot_wall
with U = m cv T and P = m R T / V.

Wall heat transfer uses a lumped-capacitance wall:
    Qdot_wall = h_i A_i (T_wall - T)
    m_w c_w dT_wall/dt = -Qdot_wall + h_o A_o (T_amb - T_wall)

Structure (thin-wall theory, valid when t << r):
    hoop stress  sigma_h = P r / t
    axial stress sigma_a = P r / (2 t)
    von Mises    sigma_vm = sqrt(sigma_h^2 - sigma_h sigma_a + sigma_a^2)
                          = (sqrt(3)/2) P r / t
    safety factor SF = S_y / sigma_vm  (hemispherical heads see only P r / 2t)
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Material:
    name: str
    yield_strength: float   # [Pa]
    density: float          # [kg/m^3]
    c: float                # specific heat [J/(kg K)]


MATERIALS = {
    "Aluminum 6061-T6": Material("Aluminum 6061-T6", 276e6, 2700.0, 896.0),
    "Steel AISI 4130":  Material("Steel AISI 4130", 460e6, 7850.0, 477.0),
    "Titanium Ti-6Al-4V": Material("Titanium Ti-6Al-4V", 880e6, 4430.0, 526.0),
}

HEAT_MODELS = {   # inner convective coefficient h_i [W/(m^2 K)]
    "Adiabatic (h = 0)": 0.0,
    "Natural convection (h = 15)": 15.0,
    "Forced convection (h = 150)": 150.0,
    "Near-isothermal (h = 5000)": 5000.0,
}


@dataclass
class VesselSettings:
    r: float = 0.06               # inner radius [m]
    L: float = 0.40               # straight cylinder length [m]
    t: float = 0.006              # wall thickness [m]
    material: str = "Aluminum 6061-T6"
    h_inner: float = 15.0         # inner convection coefficient [W/(m^2 K)]
    h_outer: float = 10.0         # outer convection coefficient [W/(m^2 K)]
    T_amb: float = 293.15         # ambient temperature [K]
    SF_min: float = 1.5           # required safety factor
    burst_check: bool = True      # stop the run if SF < 1 (yield)

    @property
    def mat(self) -> Material:
        return MATERIALS[self.material]

    @property
    def volume(self) -> float:
        return np.pi * self.r ** 2 * self.L + 4.0 / 3.0 * np.pi * self.r ** 3

    @property
    def area_inner(self) -> float:
        return 2.0 * np.pi * self.r * self.L + 4.0 * np.pi * self.r ** 2

    @property
    def area_outer(self) -> float:
        ro = self.r + self.t
        return 2.0 * np.pi * ro * self.L + 4.0 * np.pi * ro ** 2

    @property
    def wall_mass(self) -> float:
        ro = self.r + self.t
        v_wall = (np.pi * (ro ** 2 - self.r ** 2) * self.L
                  + 4.0 / 3.0 * np.pi * (ro ** 3 - self.r ** 3))
        return v_wall * self.mat.density

    def stresses(self, P_gauge: float) -> dict:
        """Thin-wall stresses for internal gauge pressure P_gauge [Pa]."""
        P_gauge = max(P_gauge, 0.0)
        s_h = P_gauge * self.r / self.t
        s_a = P_gauge * self.r / (2.0 * self.t)
        s_vm = np.sqrt(s_h ** 2 - s_h * s_a + s_a ** 2)
        SF = self.mat.yield_strength / s_vm if s_vm > 0 else np.inf
        return {"hoop": s_h, "axial": s_a, "von_mises": s_vm, "SF": SF}

    def max_pressure(self, SF: float) -> float:
        """Gauge pressure at which the safety factor equals SF."""
        return self.mat.yield_strength * self.t / (SF * np.sqrt(3.0) / 2.0 * self.r)

    @property
    def thin_wall_ok(self) -> bool:
        """Thin-wall theory is accurate to ~5 % when r/t > 10."""
        return self.r / self.t >= 10.0
