# Pressure-Fed Rocket Test Stand: Thermodynamics Virtual Lab

AME 310 Engineering Thermodynamics I final project (Part F: SSSF devices combined with a transient system).

```
Atmosphere → Multistage compressor (SSSF) → Pressure vessel (transient CV) → C-D nozzle (SSSF) → Thrust
```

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
