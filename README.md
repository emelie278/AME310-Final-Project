# Pressure-Fed Rocket Test Stand: Thermodynamics Virtual Lab

AME 310 Engineering Thermodynamics I final project (Part F: SSSF devices combined with a transient system).

```
Atmosphere → Multistage compressor (SSSF) → Pressure vessel (transient CV) → C-D nozzle (SSSF) → Thrust
```

## Version 2 (instructor feedback)

- **Composite parts**: Type III (metal liner + carbon overwrap) and Type IV (polymer liner) COPVs with
  netting analysis, liner load sharing, burst factor and the composite service-temperature window.
- **Realistic 3D hardware** (`viz3d.py`): stand assembly, nozzle cutaway coloured by Mach number,
  tank cutaway showing liner, hoop and helical plies.
- **Engineer levels** (`levels.py`): Junior Engineer → Test Engineer → Lead Engineer → Mission Director,
  each with its own test-stand access, plus training, fault diagnosis, failure investigations and a
  campaign planner (budget, schedule, reliability, crew).
- **Real-time telemetry** (`telemetry.py`), **engineering tutor** (`tutor.py`), **automated PDF test
  reports** (`report.py`), and Mission 6 (composite flight tank).
- Version 1 is preserved on the `v1-backup` branch.

## Version 3 (instructor feedback on physics and telemetry)

- **Open tank reaches ambient**: with the valve open the tank blows down to the local ambient pressure (all altitudes);
  the charge mission starts from an empty tank at local ambient pressure.
- **Telemetry shows the true state**: tank P and T are the simulated values (noise is optional and off by default);
  new channels for compressor discharge pressure, delivered gas temperature, nozzle exit pressure and ambient pressure,
  plus a nozzle-regime annunciator (underexpanded / ideal / overexpanded / shock / unchoked).
- **Plume from the real exit state**: `thermo.nozzle.plume_geometry` gives the jet radius and Mach-disk position from Pe/Pa
  and is used by the 3D scene, the Plotly view and the schematic.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the automated validation:

```bash
python validation.py           # prints every validation check
python -m pytest -q            # 7 pass/fail tests
python investigations.py       # regenerates the report figures in figures/
```

## Project structure

| File | Contents |
|---|---|
| `thermo/gases.py` | Ideal-gas property model (N₂, air, He) |
| `thermo/compressor.py` | Multistage compressor, intercooler and aftercooler (SSSF energy equation) |
| `thermo/nozzle.py` | Isentropic C-D nozzle, choked flow, normal shocks, thrust and Isp |
| `thermo/vessel.py` | Vessel geometry, wall heat transfer, thin-wall stresses, safety factor |
| `thermo/simulation.py` | Transient mass/energy integration (`solve_ivp`), events and conservation bookkeeping |
| `validation.py` | Checks against tables, exact solutions, conservation laws and solver settings |
| `missions.py` | Five engineering missions with criteria-based scoring |
| `viz.py` | Animated system diagram (SVG) and Plotly charts |
| `viz3d.py` | 3D hardware: assembly, nozzle and tank cutaways |
| `levels.py` | Engineer levels, access rights, training, faults, investigations, campaign planner |
| `telemetry.py` | Control-room telemetry console (sensor noise, alarms, strip charts) |
| `tutor.py` | Engineering tutor (run analysis + optional Claude API) |
| `report.py` | Automated PDF engineering test report |
| `app.py` | Streamlit interface: main menu, free play, missions, comparison, validation, theory |
| `investigations.py` | The five parametric studies used in the report |
| `tests/test_model.py` | Automated tests |

## App modules

- **Main Menu**: overview and navigation
- **Free Play**: unrestricted operation, animated playback, performance feedback, CSV export
- **Mission Mode**: five challenges, each with pass/fail requirements and an engineering score
- **Comparison Mode**: two cases side by side, with overlaid histories and a difference table
- **Validation Lab**: live verification results
- **Theory & Assumptions**: governing equations, assumptions and numerical methods
