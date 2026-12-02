"""Visualization: animated system diagram (SVG) and Plotly charts.

Nothing in this file affects the physics; it only displays results produced by
thermo/simulation.py.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}  # validated categorical order
REGIME_COLORS = {
    "no_flow": "#9aa0a6", "subsonic": "#9aa0a6", "shock_in_nozzle": "#e4572e",
    "overexpanded": "#f3a712", "ideal": "#17a398", "underexpanded": "#2a6fdb",
}
REGIME_LABELS = {
    "no_flow": "No flow", "subsonic": "Subsonic (unchoked)",
    "shock_in_nozzle": "Normal shock in nozzle", "overexpanded": "Overexpanded",
    "ideal": "Ideally expanded", "underexpanded": "Underexpanded",
}


def _pressure_color(frac):
    """Blue (low) -> amber -> red (high) for the tank fill."""
    frac = float(np.clip(frac, 0, 1))
    stops = [(0.0, (190, 215, 245)), (0.5, (243, 167, 18)), (1.0, (228, 87, 46))]
    for (f0, c0), (f1, c1) in zip(stops[:-1], stops[1:]):
        if frac <= f1:
            a = (frac - f0) / (f1 - f0)
            c = [int(c0[i] + a * (c1[i] - c0[i])) for i in range(3)]
            return "rgb(%d,%d,%d)" % tuple(c)
    return "rgb(228,87,46)"


def _plume(regime, thrust_frac, x0, y0):
    """SVG for the exhaust plume. Shape reflects the expansion state."""
    if regime in ("no_flow",) or thrust_frac <= 0.01:
        return ""
    L = 60 + 140 * np.clip(thrust_frac, 0, 1)
    col = REGIME_COLORS.get(regime, "#2a6fdb")
    if regime == "underexpanded":         # plume bulges outward
        path = f"M{x0},{y0-18} C{x0+L*0.3},{y0-48} {x0+L*0.7},{y0-40} {x0+L},{y0-10} " \
               f"L{x0+L},{y0+10} C{x0+L*0.7},{y0+40} {x0+L*0.3},{y0+48} {x0},{y0+18} Z"
    elif regime == "overexpanded":        # plume pinches inward, shock diamonds
        path = f"M{x0},{y0-18} C{x0+L*0.3},{y0-8} {x0+L*0.6},{y0-12} {x0+L},{y0-6} " \
               f"L{x0+L},{y0+6} C{x0+L*0.6},{y0+12} {x0+L*0.3},{y0+8} {x0},{y0+18} Z"
    elif regime == "ideal":               # straight, parallel plume
        path = f"M{x0},{y0-18} L{x0+L},{y0-16} L{x0+L},{y0+16} L{x0},{y0+18} Z"
    else:                                 # subsonic or shock: short weak jet
        L = 40 + 40 * thrust_frac
        path = f"M{x0},{y0-18} L{x0+L},{y0-24} L{x0+L},{y0+24} L{x0},{y0+18} Z"
    diamonds = ""
    if regime in ("overexpanded", "underexpanded", "ideal"):
        for i in range(1, 4):
            cx = x0 + i * L / 4
            diamonds += (f'<polygon points="{cx-8},{y0} {cx},{y0-6} {cx+8},{y0} {cx},{y0+6}" '
                         f'fill="white" opacity="0.7"/>')
    return (f'<path d="{path}" fill="{col}" opacity="0.55">'
            f'<animate attributeName="opacity" values="0.45;0.7;0.45" dur="0.4s" repeatCount="indefinite"/></path>'
            + diamonds)


def system_svg(state: dict, cfg, P_max: float, F_max: float) -> str:
    """Integrated system diagram at one instant.

    state keys: P, T, Tw, m, phase, regime, thrust, SF, comp_power, T_discharge, t
    """
    comp, ves = cfg.compressor, cfg.vessel
    charging = state["phase"] == "CHARGE" or (state["phase"] == "FIRE" and state["comp_power"] > 0)
    firing = state["phase"] == "FIRE"
    fill = _pressure_color(state["P"] / max(P_max, 1.0))
    sf = state["SF"]
    sf_col = "#17a398" if sf >= ves.SF_min else ("#f3a712" if sf >= 1.0 else "#e4572e")
    flow_in = 'stroke-dasharray="8 6"><animate attributeName="stroke-dashoffset" from="28" to="0" dur="0.6s" repeatCount="indefinite"/>' if charging else '>'
    flow_out = 'stroke-dasharray="8 6"><animate attributeName="stroke-dashoffset" from="28" to="0" dur="0.3s" repeatCount="indefinite"/>' if firing else '>'
    rot = '<animateTransform attributeName="transform" type="rotate" from="0 95 130" to="360 95 130" dur="0.8s" repeatCount="indefinite"/>' if charging else ''
    td = state.get("T_discharge")
    td_txt = "%.0f K" % td if td is not None and np.isfinite(td) else "-"
    td_col = "#e4572e" if (td is not None and np.isfinite(td) and td > comp.T_limit) else "#333"
    cooler = []
    if comp.intercool and comp.stages > 1:
        cooler.append("intercooled")
    if comp.aftercool:
        cooler.append("aftercooler")
    reg = state["regime"] if firing else "no_flow"
    plume = _plume(reg, state["thrust"] / max(F_max, 1e-9), 772, 130) if firing else ""
    valve_col = "#17a398" if firing else "#e4572e"
    valve_txt = "OPEN" if firing else "CLOSED"
    return f"""
<svg viewBox="0 0 1000 300" xmlns="http://www.w3.org/2000/svg" style="width:100%;font-family:Inter,Arial,sans-serif">
  <rect x="0" y="0" width="1000" height="300" fill="#fbfbfd" rx="12"/>
  <text x="20" y="28" font-size="15" font-weight="700" fill="#222">t = {state['t']:.1f} s   |   phase: {state['phase']}</text>
  <text x="20" y="250" font-size="12" fill="#666">AMBIENT  {cfg.Pa/1e3:.1f} kPa, {comp.T_in:.0f} K</text>
  <!-- intake -->
  <line x1="20" y1="130" x2="55" y2="130" stroke="#888" stroke-width="6" {flow_in}</line>
  <!-- compressor (SSSF) -->
  <circle cx="95" cy="130" r="40" fill="#e9eef7" stroke="#2a6fdb" stroke-width="3"/>
  <g>{rot}<path d="M95,95 L102,130 L95,165 L88,130 Z" fill="#2a6fdb"/><path d="M60,130 L95,123 L130,130 L95,137 Z" fill="#2a6fdb"/></g>
  <text x="95" y="190" text-anchor="middle" font-size="12" font-weight="700">COMPRESSOR (SSSF)</text>
  <text x="95" y="206" text-anchor="middle" font-size="11">{comp.stages} stage(s){', ' + ', '.join(cooler) if cooler else ''}</text>
  <text x="95" y="222" text-anchor="middle" font-size="11" fill="{td_col}">T_dis = {td_txt}   W = {state['comp_power']/1e3:.2f} kW</text>
  <!-- feed line -->
  <line x1="135" y1="130" x2="290" y2="130" stroke="#888" stroke-width="6" {flow_in}</line>
  <rect x="200" y="117" width="30" height="26" fill="{'#17a398' if charging else '#bbb'}" rx="4"/>
  <text x="215" y="110" text-anchor="middle" font-size="10">fill valve</text>
  <!-- vessel (transient CV) -->
  <rect x="290" y="70" width="300" height="120" rx="60" fill="{fill}" stroke="{sf_col}" stroke-width="5"/>
  <text x="440" y="60" text-anchor="middle" font-size="12" font-weight="700">PRESSURE VESSEL (TRANSIENT CV)</text>
  <text x="440" y="118" text-anchor="middle" font-size="22" font-weight="700" fill="#111">{state['P']/1e5:.1f} bar</text>
  <text x="440" y="142" text-anchor="middle" font-size="14" fill="#111">T = {state['T']:.0f} K   m = {state['m']*1e3:.0f} g</text>
  <text x="440" y="164" text-anchor="middle" font-size="12" fill="#222">wall {state['Tw']:.0f} K</text>
  <text x="440" y="215" text-anchor="middle" font-size="13" font-weight="700" fill="{sf_col}">Safety factor {sf:.2f}  (req. {ves.SF_min:.1f})</text>
  <text x="440" y="232" text-anchor="middle" font-size="11" fill="#555">{ves.material}, t = {ves.t*1e3:.1f} mm, V = {ves.volume*1e3:.2f} L</text>
  <!-- main valve + line -->
  <line x1="590" y1="130" x2="700" y2="130" stroke="#888" stroke-width="6" {flow_out}</line>
  <rect x="630" y="117" width="30" height="26" fill="{valve_col}" rx="4"/>
  <text x="645" y="110" text-anchor="middle" font-size="10">main valve {valve_txt}</text>
  <!-- C-D nozzle (SSSF) -->
  <path d="M700,105 L740,122 L772,100 L772,160 L740,138 L700,155 Z" fill="#555"/>
  <text x="736" y="190" text-anchor="middle" font-size="12" font-weight="700">C-D NOZZLE (SSSF)</text>
  <text x="736" y="206" text-anchor="middle" font-size="11">eps = {cfg.nozzle.eps:.1f}, d* = {cfg.nozzle.d_throat*1e3:.1f} mm</text>
  {plume}
  <text x="880" y="200" text-anchor="middle" font-size="18" font-weight="700" fill="#111">F = {state['thrust']:.1f} N</text>
  <text x="880" y="222" text-anchor="middle" font-size="12" fill="{REGIME_COLORS.get(reg,'#666')}">{REGIME_LABELS.get(reg,'')}</text>
</svg>"""


def state_at(res, i):
    keys = ["t", "P", "T", "Tw", "m", "thrust", "SF", "comp_power", "T_discharge"]
    s = {k: float(res[k][i]) for k in keys}
    s["phase"], s["regime"] = res["phase"][i], res["regime"][i]
    return s


# ------------------------------------------------------------------ plots
def history_figure(results: dict, height=860):
    """Time histories for one or more runs. results = {label: SimulationResult}."""
    fig = make_subplots(rows=3, cols=2, shared_xaxes=False, vertical_spacing=0.13,
                        subplot_titles=("Tank pressure [bar]", "Gas and wall temperature [K]",
                                        "Gas mass in tank [g]", "Thrust [N]",
                                        "Specific impulse [s]", "Mass flow [g/s]"))
    for (label, r), col in zip(results.items(), PALETTE.values()):
        t = r["t"]
        show = True
        def add(y, row, c, name=label, dash=None, sl=None):
            fig.add_trace(go.Scatter(x=t, y=y, name=name, legendgroup=label,
                                     showlegend=show if sl is None else sl,
                                     line=dict(color=col, dash=dash, width=2)), row=row, col=c)
        add(r["P"] / 1e5, 1, 1)
        add(r["T"], 1, 2, sl=False)
        add(r["Tw"], 1, 2, name=label + " wall", dash="dot", sl=False)
        add(r["m"] * 1e3, 2, 1, sl=False)
        add(r["thrust"], 2, 2, sl=False)
        isp = np.where(r["mdot_out"] > 0, r["Isp"], np.nan)
        add(isp, 3, 1, sl=False)
        add(r["mdot_in"] * 1e3, 3, 2, name=label + " in", dash="dot", sl=False)
        add(r["mdot_out"] * 1e3, 3, 2, name=label + " out", sl=False)
    for i in range(1, 4):
        for j in range(1, 3):
            fig.update_xaxes(title_text="time [s]", row=i, col=j)
    fig.update_layout(height=height, margin=dict(l=40, r=20, t=70, b=30),
                      legend=dict(orientation="h", y=1.06), template="plotly_white")
    fig.update_annotations(yshift=6)
    return fig


def ts_figure(results: dict):
    """Process path of the tank gas on T-s and P-v coordinates."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("T-s path of tank gas", "P-v path of tank gas"))
    for (label, r), col in zip(results.items(), PALETTE.values()):
        gas, cfg = r["gas"], r["config"]
        s = gas.cp * np.log(r["T"] / 293.15) - gas.R * np.log(r["P"] / 101_325.0)
        v = cfg.vessel.volume / r["m"]
        fig.add_trace(go.Scatter(x=s, y=r["T"], name=label, line=dict(color=col)), row=1, col=1)
        fig.add_trace(go.Scatter(x=v, y=r["P"] / 1e5, name=label, showlegend=False,
                                 line=dict(color=col)), row=1, col=2)
    fig.update_xaxes(title_text="s - s_ref [J/(kg K)]", row=1, col=1)
    fig.update_yaxes(title_text="T [K]", row=1, col=1)
    fig.update_xaxes(title_text="specific volume v [m^3/kg]", type="log", row=1, col=2)
    fig.update_yaxes(title_text="P [bar]", type="log", row=1, col=2)
    fig.update_layout(height=380, template="plotly_white", margin=dict(l=40, r=20, t=50, b=30))
    return fig


def energy_figure(r):
    """First-law bookkeeping for the tank control volume (kJ)."""
    U0, U1 = r["U"][0], r["U"][-1]
    terms = {"Enthalpy in (compressor)": r["H_in"][-1], "Enthalpy out (nozzle)": -r["H_out"][-1],
             "Heat from wall": r["Q_wall_cum"][-1], "Change in internal energy": U1 - U0}
    resid = (U1 - U0) - (r["H_in"][-1] - r["H_out"][-1] + r["Q_wall_cum"][-1])
    names = list(terms) + ["Residual"]
    vals = [v / 1e3 for v in terms.values()] + [resid / 1e3]
    cols = ["#2a6fdb", "#e4572e", "#f3a712", "#17a398", "#555"]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=cols,
                           text=["%.2f" % v for v in vals], textposition="outside"))
    fig.update_layout(height=340, template="plotly_white", yaxis_title="kJ",
                      title="Tank energy balance:  dU = H_in - H_out + Q", margin=dict(t=50, b=30))
    return fig


def regime_strip(r):
    """Colored band showing the nozzle flow regime over the burn."""
    fire = [i for i, p in enumerate(r["phase"]) if p == "FIRE"]
    fig = go.Figure()
    if fire:
        t = r["t"][fire]
        regs = [r["regime"][i] for i in fire]
        for reg in REGIME_COLORS:
            mask = np.array([x == reg for x in regs])
            if mask.any():
                fig.add_trace(go.Scatter(x=t[mask], y=[1] * mask.sum(), mode="markers",
                                         marker=dict(color=REGIME_COLORS[reg], size=10, symbol="square"),
                                         name=REGIME_LABELS[reg]))
    fig.update_layout(height=150, template="plotly_white", yaxis=dict(visible=False),
                      xaxis_title="time [s]", margin=dict(l=20, r=20, t=10, b=30),
                      legend=dict(orientation="h", y=1.4))
    return fig


def bar_compare(summaries: dict, metrics: list):
    """Grouped bars comparing summary metrics between cases."""
    fig = make_subplots(rows=1, cols=len(metrics), subplot_titles=[m[1] for m in metrics])
    for j, (key, title) in enumerate(metrics, start=1):
        for (label, s), col in zip(summaries.items(), PALETTE.values()):
            fig.add_trace(go.Bar(x=[label], y=[s[key]], marker_color=col, showlegend=False,
                                 text=["%.3g" % s[key]], textposition="outside"), row=1, col=j)
    fig.update_layout(height=320, template="plotly_white", margin=dict(t=50, b=20))
    return fig
