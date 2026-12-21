"""Automated checks. Run with:  python -m pytest -q   (or: python tests/test_model.py)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import validation
from thermo.simulation import SimConfig, simulate


def test_nozzle_tables():
    for row in validation.check_nozzle_tables():
        assert row["rel_error"] < 1e-3, row


def test_nozzle_energy_equation():
    for row in validation.check_nozzle_energy():
        assert row["rel_residual"] < 1e-12, row


def test_adiabatic_blowdown_matches_exact():
    assert validation.check_blowdown()["max_rel_error"] < 1e-5
    assert validation.check_blowdown("Helium (He)")["max_rel_error"] < 1e-5


def test_adiabatic_filling_matches_exact():
    f = validation.check_filling()
    assert f["max_rel_error_T"] < 1e-3 and f["max_rel_error_m"] < 1e-10


def test_full_mission_conserves_mass_and_energy():
    v, _ = validation.check_full_mission()
    assert v["mass_residual_rel"] < 1e-10
    assert v["energy_residual_rel"] < 1e-10
    assert v["system_energy_residual_rel"] < 1e-10
    assert v["compressor_energy_residual_rel"] < 1e-10


def test_solver_independence():
    for row in validation.check_solver_independence():
        if row["rtol"] <= 1e-8:
            assert row["rel_diff"] < 1e-5, row


def test_vessel_yield_is_detected():
    cfg = SimConfig(P_init=101_325.0, P_cutoff=300e5, t_end=2000)
    cfg.vessel.t = 0.002                 # far too thin for 300 bar
    cfg.compressor.stages, cfg.compressor.intercool = 4, True
    cfg.compressor.mdot = 0.02
    r = simulate(cfg)
    assert r["status"] == "VESSEL YIELDED"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)


# ------------------------------------------------------------------ composite vessels (v2)
def test_type1_unchanged_by_composite_model():
    from thermo.vessel import VesselSettings
    v = VesselSettings()
    st = v.stresses(200e5)
    assert abs(st["hoop"] - 200e5 * 0.06 / 0.006) < 1e-6
    assert abs(v.max_pressure(1.5) / 1e5 - 212.4) < 0.5


def test_netting_fibre_stress_and_load_share():
    from thermo.vessel import VesselSettings
    v4 = VesselSettings(construction="Type IV - polymer liner + fibre overwrap", t=0.003, t_comp=0.004)
    assert v4.liner_share() == 0.0
    assert abs(v4.stresses(100e5)["fiber_stress"] - 1.5 * 100e5 * 0.06 / 0.004) < 1e-3
    for a in (5.0, 15.0, 40.0):
        v4.helix_deg = a
        sp = v4.ply_split
        assert abs(sp["hoop"] + sp["helical"] - 1.0) < 1e-12
    v3 = VesselSettings(construction="Type III - metal liner + fibre overwrap", t=0.002, t_comp=0.004)
    assert 0.0 < v3.liner_share() < 1.0


def test_composite_run_conserves_mass_and_energy():
    from thermo.simulation import SimConfig, simulate
    c = SimConfig(P_init=101_325.0, P_cutoff=150e5, t_fire=200.0, t_end=400.0)
    c.compressor.stages, c.compressor.intercool, c.compressor.aftercool = 5, True, True
    c.vessel.construction = "Type III - metal liner + fibre overwrap"
    c.vessel.t, c.vessel.t_comp = 0.002, 0.004
    r = simulate(c)
    assert r["validation"]["mass_residual_rel"] < 1e-10
    assert r["validation"]["energy_residual_rel"] < 1e-10
