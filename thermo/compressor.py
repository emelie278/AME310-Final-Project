"""Compressor and aftercooler: steady-state, steady-flow (SSSF) devices.

Compressor model
----------------
* N stages with equal pressure ratio r = (P_out/P_in)^(1/N).
* Each stage: adiabatic with isentropic efficiency eta_c.
      T_2s = T_1 * r^((k-1)/k)
      T_2  = T_1 + (T_2s - T_1)/eta_c
      w_stage = cp (T_2 - T_1)          (SSSF energy eq., q = 0, dKE = dPE = 0)
* Optional intercooling returns the gas to the inlet temperature between stages
  (heat removed q_ic = cp (T_2 - T_1) per intercooler).
* Optional aftercooler after the last stage cools the gas to T_ac before it
  enters the tank: q_ac = cp (T_out - T_ac).

The discharge pressure follows the tank pressure (the compressor always
discharges into the vessel), so the operating point changes with time while
each instant is treated as steady flow (quasi-steady assumption).
"""
from dataclasses import dataclass
import numpy as np
from .gases import Gas


@dataclass
class CompressorSettings:
    mdot: float = 0.01            # delivered mass flow [kg/s]
    eta: float = 0.75             # isentropic efficiency of each stage [-]
    stages: int = 1               # number of compression stages
    intercool: bool = False       # cool to inlet T between stages
    aftercool: bool = False       # cool discharge to T_aftercool before the tank
    T_aftercool: float = 300.0    # aftercooler exit temperature [K]
    P_in: float = 101_325.0       # suction pressure [Pa]
    T_in: float = 293.15          # suction temperature [K]
    T_limit: float = 450.0        # maximum allowable discharge temperature [K]


def compressor_state(gas: Gas, c: CompressorSettings, P_out: float) -> dict:
    """Return the SSSF operating point when discharging at pressure P_out.

    Returns per-unit-mass work and heat, the stage discharge temperature,
    the temperature delivered to the tank and the power/heat rates.
    """
    P_out = max(P_out, c.P_in)               # cannot discharge below suction
    k = gas.k
    r = (P_out / c.P_in) ** (1.0 / c.stages)  # pressure ratio per stage
    T1 = c.T_in
    w_total = 0.0          # specific shaft work input [J/kg]
    q_ic = 0.0             # specific heat removed in intercoolers [J/kg]
    T_stage_out = T1
    for i in range(c.stages):
        T2s = T1 * r ** ((k - 1.0) / k)
        T2 = T1 + (T2s - T1) / c.eta
        w_total += gas.cp * (T2 - T1)
        T_stage_out = max(T_stage_out, T2)
        if c.intercool and i < c.stages - 1:
            q_ic += gas.cp * (T2 - c.T_in)
            T1 = c.T_in
        else:
            T1 = T2
    T_discharge = T1                          # leaving the last stage
    if c.aftercool and T_discharge > c.T_aftercool:
        q_ac = gas.cp * (T_discharge - c.T_aftercool)
        T_delivered = c.T_aftercool
    else:
        q_ac = 0.0
        T_delivered = T_discharge
    # Minimum (reversible isothermal) work for the same pressure rise, used as
    # an engineering benchmark: w_min = R T_in ln(P_out/P_in)
    w_iso = gas.R * c.T_in * np.log(P_out / c.P_in)
    return {
        "pressure_ratio": P_out / c.P_in,
        "stage_ratio": r,
        "w": w_total,
        "q_intercool": q_ic,
        "q_aftercool": q_ac,
        "T_max_stage": T_stage_out,
        "T_discharge": T_discharge,
        "T_delivered": T_delivered,
        "h_delivered": gas.h(T_delivered),
        "power": c.mdot * w_total,
        "Q_intercool": c.mdot * q_ic,
        "Q_aftercool": c.mdot * q_ac,
        "isothermal_eff": w_iso / w_total if w_total > 0 else 1.0,
        # SSSF energy balance closure: h_in + w = h_delivered + q_ic + q_ac
        "energy_residual": gas.h(c.T_in) + w_total - gas.h(T_delivered) - q_ic - q_ac,
    }
