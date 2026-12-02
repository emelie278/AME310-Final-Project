"""Working-fluid property model.

Assumption: every working fluid is an ideal gas with constant specific heats
evaluated near 300 K (Borgnakke & Sonntag, Table A.5). Internal energy and
enthalpy are referenced to 0 K so that u = cv*T and h = cp*T. Because only
differences in u and h enter the balances, the reference state cancels out.
"""
from dataclasses import dataclass

G0 = 9.80665          # standard gravity [m/s^2], used for specific impulse
P_ATM = 101_325.0     # sea-level atmospheric pressure [Pa]


@dataclass(frozen=True)
class Gas:
    name: str
    R: float      # specific gas constant [J/(kg K)]
    cp: float     # constant-pressure specific heat [J/(kg K)]

    @property
    def cv(self) -> float:
        """Constant-volume specific heat [J/(kg K)], cv = cp - R."""
        return self.cp - self.R

    @property
    def k(self) -> float:
        """Specific-heat ratio k = cp/cv [-]."""
        return self.cp / self.cv

    # --- simple ideal-gas helpers -----------------------------------------
    def u(self, T):
        """Specific internal energy [J/kg]."""
        return self.cv * T

    def h(self, T):
        """Specific enthalpy [J/kg]."""
        return self.cp * T

    def pressure(self, m, T, V):
        """Ideal-gas law P = mRT/V [Pa]."""
        return m * self.R * T / V

    def mass(self, P, T, V):
        """Ideal-gas law solved for mass [kg]."""
        return P * V / (self.R * T)


# Values from Borgnakke & Sonntag, Fundamentals of Thermodynamics, Table A.5
GASES = {
    "Nitrogen (N2)": Gas("Nitrogen (N2)", R=296.8, cp=1042.0),
    "Air":           Gas("Air",           R=287.0, cp=1004.0),
    "Helium (He)":   Gas("Helium (He)",   R=2077.1, cp=5193.0),
}
