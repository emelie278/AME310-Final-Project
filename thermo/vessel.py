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
For a layered (composite) wall m_w c_w is the sum over the layers.

Structure. Three constructions are modelled, following the standard
pressure-vessel "types" used for COPVs (composite overwrapped pressure vessels):

  Type I   all-metal shell.  Thin-wall theory:
               hoop  sigma_h = P r / t,   axial sigma_a = P r / (2 t)
               von Mises sigma_vm = (sqrt(3)/2) P r / t,   SF = S_y / sigma_vm
  Type III load-sharing metal liner + carbon (or glass/aramid) fibre overwrap.
  Type IV  polymer liner (HDPE) that carries no load + fibre overwrap.

Composite overwrap - netting analysis. The resin is assumed to carry no load and
the fibres carry the membrane forces N_h = P r (hoop) and N_a = P r / 2 (axial).
A laminate of hoop plies plus helical plies at +/- alpha is "balanced" when both
ply families reach the same fibre stress. For such a laminate the fibre stress is
independent of the helix angle:

        sigma_f = (N_h + N_a) / t_c = 1.5 P r / t_c

which is the same result as a pure geodesic winding at alpha = 54.7 deg
(tan^2 alpha = 2). The helical plies alone must satisfy
t_hel = N_a / (sigma_f cos^2 alpha), so the hoop/helical split follows from alpha.

Type III load sharing: liner and overwrap are bonded, so they have the same hoop
strain. Each layer takes a share of N_h proportional to its hoop stiffness
E t (for the balanced overwrap, E_hoop ~ E_1 times the hoop-fibre fraction).

Safety factors:
  burst SF (overwrap) = X_t / sigma_f   (X_t = lamina fibre-direction strength)
  liner SF            = S_y,liner / sigma_vm,liner   (Type III only)
  vessel SF           = min of the two.
Flight COPVs are typically designed to a burst factor of 1.5 (AIAA S-081);
ground-service cylinders use much larger fibre stress ratios.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Material:
    name: str
    yield_strength: float   # [Pa]  (for fibre laminates: fibre-direction tensile strength X_t)
    density: float          # [kg/m^3]
    c: float                # specific heat [J/(kg K)]
    E: float = 70e9         # Young's modulus [Pa] (laminates: fibre-direction E_1)
    k_th: float = 167.0     # thermal conductivity [W/(m K)]
    cost_per_kg: float = 5.0  # raw material cost [USD/kg], used in Mission Director mode
    note: str = ""


# ---------------------------------------------------------------- metals
MATERIALS = {
    "Aluminum 6061-T6": Material("Aluminum 6061-T6", 276e6, 2700.0, 896.0, 68.9e9, 167.0, 6.0,
                                 "Common liner alloy for Type III COPVs; easy to spin-form."),
    "Steel AISI 4130": Material("Steel AISI 4130", 460e6, 7850.0, 477.0, 205e9, 42.7, 4.0,
                                "Chrome-moly steel; standard Type I high-pressure cylinder."),
    "Titanium Ti-6Al-4V": Material("Titanium Ti-6Al-4V", 880e6, 4430.0, 526.0, 114e9, 6.7, 35.0,
                                   "Highest specific strength of the metals; flight tankage."),
}

# --------------------------------------------- liners that carry no load (Type IV)
POLYMER_LINERS = {
    "HDPE": Material("HDPE", 26e6, 950.0, 1900.0, 1.0e9, 0.45, 3.0,
                     "High-density polyethylene liner: gas barrier only, carries no load."),
    "Polyamide PA6": Material("Polyamide PA6", 70e6, 1140.0, 1700.0, 2.8e9, 0.25, 5.0,
                              "Nylon liner: lower permeation than HDPE, used for H2 and He."),
}

# ------------------------------------------- unidirectional fibre/epoxy laminates
# Typical unidirectional lamina values at a fibre volume fraction of about 0.6
# (Daniel & Ishai, Engineering Mechanics of Composite Materials; Toray data sheets).
FIBERS = {
    "Carbon T700S / epoxy": Material("Carbon T700S / epoxy", 2550e6, 1600.0, 900.0, 135e9, 0.7, 45.0,
                                     "Standard-modulus carbon: the default COPV fibre."),
    "Carbon T1000G / epoxy": Material("Carbon T1000G / epoxy", 3040e6, 1580.0, 900.0, 165e9, 0.7, 110.0,
                                      "Intermediate-modulus carbon used on flight COPVs."),
    "Aramid Kevlar 49 / epoxy": Material("Aramid Kevlar 49 / epoxy", 1380e6, 1380.0, 1100.0, 76e9, 0.3, 40.0,
                                         "Tough and light, but prone to stress rupture under sustained load."),
    "S-glass / epoxy": Material("S-glass / epoxy", 1700e6, 2000.0, 850.0, 50e9, 0.4, 15.0,
                                "Cheap and damage tolerant; heavy and subject to stress rupture."),
}

CONSTRUCTIONS = [
    "Type I - all-metal",
    "Type III - metal liner + fibre overwrap",
    "Type IV - polymer liner + fibre overwrap",
]

HEAT_MODELS = {   # inner convective coefficient h_i [W/(m^2 K)]
    "Adiabatic (h = 0)": 0.0,
    "Natural convection (h = 15)": 15.0,
    "Forced convection (h = 150)": 150.0,
    "Near-isothermal (h = 5000)": 5000.0,
}


def _shell_volume(r_in, r_out, L):
    """Volume of a cylinder + two hemispherical heads between radii r_in and r_out."""
    return np.pi * (r_out ** 2 - r_in ** 2) * L + 4.0 / 3.0 * np.pi * (r_out ** 3 - r_in ** 3)


@dataclass
class VesselSettings:
    r: float = 0.06               # inner radius [m]
    L: float = 0.40               # straight cylinder length [m]
    t: float = 0.006              # metal wall (Type I) or liner (Type III/IV) thickness [m]
    material: str = "Aluminum 6061-T6"   # metal wall (Type I) or metal liner (Type III)
    h_inner: float = 15.0         # inner convection coefficient [W/(m^2 K)]
    h_outer: float = 10.0         # outer convection coefficient [W/(m^2 K)]
    T_amb: float = 293.15         # ambient temperature [K]
    SF_min: float = 1.5           # required safety factor (burst factor for COPVs)
    burst_check: bool = True      # stop the run if SF < 1
    # ---- composite overwrap (Type III / IV)
    construction: str = CONSTRUCTIONS[0]
    fiber: str = "Carbon T700S / epoxy"
    t_comp: float = 0.004         # overwrap thickness [m]
    helix_deg: float = 15.0       # helical winding angle from the axis [deg]
    polymer_liner: str = "HDPE"
    T_service_min: float = 233.15  # resin/liner qualification window, -40 C ...
    T_service_max: float = 358.15  # ... +85 C (e.g. SAE J2579 / ISO 11119 practice)

    # ------------------------------------------------------------ types
    @property
    def is_composite(self) -> bool:
        return not self.construction.startswith("Type I ")

    @property
    def is_type4(self) -> bool:
        return self.construction.startswith("Type IV")

    @property
    def liner(self) -> Material:
        return POLYMER_LINERS[self.polymer_liner] if self.is_type4 else MATERIALS[self.material]

    @property
    def fib(self) -> Material:
        return FIBERS[self.fiber]

    @property
    def t_total(self) -> float:
        return self.t + (self.t_comp if self.is_composite else 0.0)

    # ------------------------------------------------------------ geometry
    @property
    def volume(self) -> float:
        return np.pi * self.r ** 2 * self.L + 4.0 / 3.0 * np.pi * self.r ** 3

    @property
    def area_inner(self) -> float:
        return 2.0 * np.pi * self.r * self.L + 4.0 * np.pi * self.r ** 2

    @property
    def area_outer(self) -> float:
        ro = self.r + self.t_total
        return 2.0 * np.pi * ro * self.L + 4.0 * np.pi * ro ** 2

    # ------------------------------------------------------------ masses
    @property
    def liner_mass(self) -> float:
        return _shell_volume(self.r, self.r + self.t, self.L) * self.liner.density

    @property
    def overwrap_mass(self) -> float:
        if not self.is_composite:
            return 0.0
        r1 = self.r + self.t
        return _shell_volume(r1, r1 + self.t_comp, self.L) * self.fib.density

    @property
    def wall_mass(self) -> float:
        return self.liner_mass + self.overwrap_mass

    @property
    def wall_heat_capacity(self) -> float:
        """m_w c_w of the layered wall [J/K]."""
        return self.liner_mass * self.liner.c + self.overwrap_mass * (self.fib.c if self.is_composite else 0.0)

    @property
    def mat(self) -> Material:
        """Effective wall material (keeps the Type I interface used by the solver and reports)."""
        if not self.is_composite:
            return MATERIALS[self.material]
        m = self.wall_mass
        return Material(f"{self.liner.name} liner + {self.fib.name}",
                        self.fib.yield_strength, m / _shell_volume(self.r, self.r + self.t_total, self.L),
                        self.wall_heat_capacity / m, self.fib.E, self.fib.k_th)

    @property
    def material_cost(self) -> float:
        c = self.liner_mass * self.liner.cost_per_kg
        if self.is_composite:
            c += self.overwrap_mass * self.fib.cost_per_kg
        return c

    # ------------------------------------------------------------ composite layup
    @property
    def ply_split(self) -> dict:
        """Hoop / helical thickness fractions of a balanced netting laminate."""
        a = np.radians(self.helix_deg)
        # fibre-stress-equal design: t_hel = N_a/(s cos^2 a), t_hoop = (N_h - N_a tan^2 a)/s,
        # with N_h = 2 N_a and t_hel + t_hoop = 3 N_a / s
        f_hel = (1.0 / np.cos(a) ** 2) / 3.0
        f_hoop = 1.0 - f_hel
        return {"hoop": max(f_hoop, 0.0), "helical": min(f_hel, 1.0),
                "feasible": f_hoop >= 0.0}   # alpha > 54.7 deg would need negative hoop plies

    @property
    def overwrap_hoop_modulus(self) -> float:
        """Approximate hoop stiffness of the balanced overwrap (fibres only)."""
        split = self.ply_split
        a = np.radians(self.helix_deg)
        return self.fib.E * (split["hoop"] + split["helical"] * np.sin(a) ** 4)

    def liner_share(self) -> float:
        """Fraction of the hoop load carried by the liner (0 for Type IV)."""
        if not self.is_composite:
            return 1.0
        if self.is_type4:
            return 0.0
        kl = self.liner.E * self.t
        kc = self.overwrap_hoop_modulus * self.t_comp
        return kl / (kl + kc)

    # ------------------------------------------------------------ stresses
    def stresses(self, P_gauge: float) -> dict:
        """Stresses for internal gauge pressure P_gauge [Pa].

        'hoop' is the hoop stress in the layer that governs the design (the metal
        wall for Type I, the overwrap fibres for Type III/IV), so plots and the
        solver's failure event work for every construction.
        """
        P_gauge = max(P_gauge, 0.0)
        if not self.is_composite:
            s_h = P_gauge * self.r / self.t
            s_a = P_gauge * self.r / (2.0 * self.t)
            s_vm = np.sqrt(s_h ** 2 - s_h * s_a + s_a ** 2)
            SF = self.mat.yield_strength / s_vm if s_vm > 0 else np.inf
            return {"hoop": s_h, "axial": s_a, "von_mises": s_vm, "SF": SF,
                    "SF_liner": SF, "SF_burst": np.inf, "fiber_stress": 0.0,
                    "liner_hoop": s_h, "mode": "liner yield"}
        share = self.liner_share()
        N_h = P_gauge * self.r
        # liner (Type III): same hoop strain as the overwrap
        if self.is_type4:
            l_h = l_a = l_vm = 0.0
            SF_l = np.inf
        else:
            l_h = share * N_h / self.t
            l_a = 0.5 * l_h
            l_vm = np.sqrt(l_h ** 2 - l_h * l_a + l_a ** 2)
            SF_l = self.liner.yield_strength / l_vm if l_vm > 0 else np.inf
        # overwrap: netting analysis on the remaining membrane load
        s_f = 1.5 * (1.0 - share) * N_h / self.t_comp
        SF_b = self.fib.yield_strength / s_f if s_f > 0 else np.inf
        SF = min(SF_l, SF_b)
        return {"hoop": s_f, "axial": s_f * self.ply_split["helical"], "von_mises": l_vm, "SF": SF,
                "SF_liner": SF_l, "SF_burst": SF_b, "fiber_stress": s_f, "liner_hoop": l_h,
                "mode": "overwrap fibre burst" if SF_b <= SF_l else "liner yield"}

    def max_pressure(self, SF: float) -> float:
        """Gauge pressure at which the governing safety factor equals SF (stress is linear in P)."""
        ref = 1e5
        return ref * self.stresses(ref)["SF"] / SF

    @property
    def thin_wall_ok(self) -> bool:
        """Thin-wall theory is accurate to ~5 % when r/t > 10."""
        return self.r / self.t_total >= 10.0

    def service_window_violations(self, T_min: float, T_max: float) -> list:
        """Gas temperatures outside the resin/liner qualification window (composites only)."""
        if not self.is_composite:
            return []
        out = []
        if T_max > self.T_service_max:
            out.append("Gas reached %.0f K, above the %.0f K (%.0f C) qualification limit of the "
                       "%s liner / epoxy matrix: softening, liner creep and loss of the liner-to-overwrap bond."
                       % (T_max, self.T_service_max, self.T_service_max - 273.15, self.liner.name))
        if T_min < self.T_service_min:
            out.append("Gas fell to %.0f K, below the %.0f K (%.0f C) qualification limit: the liner shrinks "
                       "away from the overwrap and the epoxy can micro-crack (thermal-strain mismatch)."
                       % (T_min, self.T_service_min, self.T_service_min - 273.15))
        return out
