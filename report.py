"""Automated engineering test report (PDF), built with matplotlib only.

Page 1  title block, test configuration, results and limit checks
Page 2  time histories (pressure, temperatures, thrust, safety factor)
Page 3  engineering analysis (tutor findings), warnings, event log,
        the engineer's design justification and the sign-off block
"""
import io
import textwrap
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import tutor

INK, MUTED, ACC = "#111111", "#555555", "#0b5394"


def _page():
    fig = plt.figure(figsize=(8.5, 11))
    fig.patch.set_facecolor("white")
    return fig


def _text(fig, x, y, s, size=9, color=INK, weight="normal", family="DejaVu Sans", wrap=None):
    if wrap:
        s = "\n".join(textwrap.fill(p, wrap) for p in s.split("\n"))
    fig.text(x, y, s, fontsize=size, color=color, weight=weight, family=family, va="top")
    return s.count("\n") + 1


def _table(fig, rect, rows, col_w, header=True, size=8):
    ax = fig.add_axes(rect)
    ax.axis("off")
    t = ax.table(cellText=rows[1:] if header else rows, colLabels=rows[0] if header else None,
                 colWidths=col_w, loc="upper left", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(size)
    t.scale(1, 1.25)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if header and r == 0:
            cell.set_facecolor("#e8eef6")
            cell.set_text_props(weight="bold")
    return t


def build_report(res, engineer="", level="", test_id="", justification="", mission=None):
    cfg, s, v = res["config"], res["summary"], res["config"].vessel
    comp, noz = cfg.compressor, cfg.nozzle
    buf = io.BytesIO()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    test_id = test_id or "TS-" + datetime.now().strftime("%Y%m%d-%H%M")
    with PdfPages(buf) as pdf:
        # ------------------------------------------------------------ page 1
        fig = _page()
        fig.add_artist(plt.Rectangle((0.06, 0.905), 0.88, 0.065, transform=fig.transFigure, color=ACC))
        _text(fig, 0.08, 0.958, "ENGINEERING TEST REPORT", 15, "white", "bold")
        _text(fig, 0.08, 0.928, "Pressure-fed cold-gas rocket test stand  ·  AME 310 virtual laboratory", 9, "white")
        meta = [["Test ID", test_id, "Date", now],
                ["Engineer", engineer or "-", "Level / role", level or "-"],
                ["Working gas", cfg.gas, "Site altitude", f"{cfg.altitude:.0f} m  (Pa = {cfg.Pa / 1e3:.1f} kPa)"],
                ["Result", res["status"].upper(), "Mission", mission or "Free test"]]
        _table(fig, [0.06, 0.80, 0.88, 0.09], meta, [0.16, 0.34, 0.16, 0.34], header=False)
        _text(fig, 0.06, 0.785, "1. Test article and configuration", 11, ACC, "bold")
        vessel_desc = (f"{v.construction}; {v.liner.name} liner {v.t * 1e3:.1f} mm + {v.fib.name} "
                       f"{v.t_comp * 1e3:.1f} mm (helix ±{v.helix_deg:.0f}°)" if v.is_composite
                       else f"{v.construction}; {v.material}, wall {v.t * 1e3:.1f} mm")
        conf = [["Item", "Setting"],
                ["V-101 run tank", textwrap.fill(vessel_desc, 70)],
                ["Tank geometry", f"r = {v.r * 100:.1f} cm, L = {v.L * 100:.0f} cm, V = {v.volume * 1e3:.2f} L, "
                                  f"mass {v.wall_mass:.2f} kg"],
                ["Allowable pressure", f"{v.max_pressure(v.SF_min) / 1e5:.0f} bar at SF {v.SF_min:.1f}"],
                ["C-101 compressor", f"{comp.stages} stage(s), η = {comp.eta:.2f}, ṁ = {comp.mdot * 1e3:.1f} g/s, "
                                     f"intercool {'yes' if comp.intercool else 'no'}, aftercool {'yes' if comp.aftercool else 'no'}"],
                ["Initial state", f"{cfg.P_init / 1e5:.1f} bar, {cfg.T_init:.0f} K; switch {cfg.P_cutoff / 1e5:.0f} bar"],
                ["N-101 nozzle", f"d* = {noz.d_throat * 1e3:.2f} mm, Ae/A* = {noz.eps:.1f}, Cd = {noz.Cd:.2f}"],
                ["Sequence", f"main valve {'at t = %.0f s' % cfg.t_fire if cfg.t_fire is not None else 'not opened'}, "
                             f"max run {cfg.t_end:.0f} s"]]
        _table(fig, [0.06, 0.55, 0.88, 0.22], conf, [0.25, 0.75])
        _text(fig, 0.06, 0.525, "2. Results", 11, ACC, "bold")
        resr = [["Quantity", "Value", "Quantity", "Value"],
                ["Peak pressure", f"{s['P_max_bar']:.1f} bar", "Total impulse", f"{s['total_impulse']:.1f} N·s"],
                ["Min. safety factor", f"{s['SF_min']:.2f}" if np.isfinite(s['SF_min']) else "inf",
                 "Average Isp", f"{s['avg_Isp']:.1f} s"],
                ["Gas T range", f"{s['T_min']:.0f}-{s['T_max']:.0f} K", "Peak thrust", f"{s['peak_thrust']:.1f} N"],
                ["Compressor work", f"{s['comp_work_kJ']:.1f} kJ", "Burn time", f"{s['burn_time']:.1f} s"],
                ["Max. discharge T", "-" if not np.isfinite(s['comp_T_max']) else f"{s['comp_T_max']:.0f} K",
                 "Mass charged / expelled", f"{1e3 * s['mass_charged']:.0f} / {1e3 * s['mass_expelled']:.0f} g"],
                ["Mass balance error", f"{res['validation']['mass_residual_rel']:.1e}",
                 "Energy balance error", f"{res['validation']['energy_residual_rel']:.1e}"]]
        _table(fig, [0.06, 0.33, 0.88, 0.18], resr, [0.22, 0.28, 0.22, 0.28])
        _text(fig, 0.06, 0.30, "3. Limit checks", 11, ACC, "bold")
        lim = [["Limit", "Requirement", "Achieved", "Status"],
               ["Vessel safety factor", f"≥ {v.SF_min:.1f}", f"{s['SF_min']:.2f}",
                "PASS" if s["SF_min"] >= v.SF_min else "FAIL"],
               ["Compressor discharge", f"< {comp.T_limit:.0f} K",
                "-" if not np.isfinite(s["comp_T_max"]) else f"{s['comp_T_max']:.0f} K",
                "PASS" if not np.isfinite(s["comp_T_max"]) or s["comp_T_max"] < comp.T_limit else "FAIL"]]
        if v.is_composite:
            ok = s["T_min"] >= v.T_service_min and s["T_max"] <= v.T_service_max
            lim.append(["Composite service window", f"{v.T_service_min:.0f}-{v.T_service_max:.0f} K",
                        f"{s['T_min']:.0f}-{s['T_max']:.0f} K", "PASS" if ok else "FAIL"])
        lim.append(["Thin-wall validity", "r/t ≥ 10", f"{v.r / v.t_total:.1f}", "PASS" if v.thin_wall_ok else "FAIL"])
        _table(fig, [0.06, 0.13, 0.88, 0.15], lim, [0.3, 0.25, 0.25, 0.2])
        _text(fig, 0.06, 0.05, "Generated automatically by the Test Stand virtual laboratory. All values are traceable "
                               "to the governing equations listed in the Theory page.", 7, MUTED)
        pdf.savefig(fig)
        plt.close(fig)
        # ------------------------------------------------------------ page 2
        fig = _page()
        _text(fig, 0.06, 0.965, f"4. Time histories  ·  {test_id}", 11, ACC, "bold")
        t = res["t"]
        specs = [("Tank pressure [bar]", [(res["P"] / 1e5, "PT-101", ACC)]),
                 ("Temperature [K]", [(res["T"], "gas TT-101", "#cc4125"), (res["Tw"], "wall TT-102", "#999999")]),
                 ("Thrust [N]", [(res["thrust"], "LC-101", "#38761d")]),
                 ("Safety factor [-]", [(np.minimum(res["SF"], 20), "SF", "#674ea7")])]
        for j, (yl, ser) in enumerate(specs):
            ax = fig.add_axes([0.11, 0.72 - j * 0.215, 0.83, 0.17])
            for y, lab, col in ser:
                ax.plot(t, y, color=col, lw=1.3, label=lab)
            if cfg.t_fire is not None and cfg.t_fire < t[-1]:
                ax.axvline(cfg.t_fire, color="#888", ls=":", lw=1)
            if "Safety" in yl:
                ax.axhline(v.SF_min, color="#cc0000", ls="--", lw=0.8)
            if "Temperature" in yl and v.is_composite:
                for lim_ in (v.T_service_min, v.T_service_max):
                    ax.axhline(lim_, color="#cc0000", ls="--", lw=0.8)
            ax.set_ylabel(yl, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, loc="best", frameon=False)
            if j == 3:
                ax.set_xlabel("time [s]", fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
        # ------------------------------------------------------------ page 3
        fig = _page()
        y = 0.965
        _text(fig, 0.06, y, "5. Engineering analysis", 11, ACC, "bold")
        y -= 0.03
        tags = {"alarm": "CRITICAL", "warn": "ATTENTION", "ok": "OK", "info": "NOTE"}
        for lvl, title, txt in tutor.analyze(res):
            n = _text(fig, 0.06, y, f"[{tags[lvl]}] {title}", 8.5, "#cc0000" if lvl in ("alarm", "warn") else INK, "bold")
            y -= 0.016 * n
            n = _text(fig, 0.08, y, txt, 7.8, INK, wrap=118)
            y -= 0.0135 * n + 0.008
            if y < 0.36:
                break
        _text(fig, 0.06, y - 0.005, "6. Event log", 11, ACC, "bold")
        y -= 0.03
        for tt, msg in res["events"][:10]:
            _text(fig, 0.08, y, f"t = {tt:8.2f} s   {msg}", 7.8, INK, family="DejaVu Sans Mono")
            y -= 0.015
        _text(fig, 0.06, y - 0.005, "7. Design justification (engineer's statement)", 11, ACC, "bold")
        y -= 0.03
        n = _text(fig, 0.08, y, justification.strip() or "No justification recorded.", 8, INK, wrap=110)
        y -= 0.014 * n + 0.02
        sign = [["Prepared by", engineer or "", "Signature / date", ""],
                ["Reviewed by (Lead Engineer)", "", "Signature / date", ""],
                ["Approved by (Mission Director)", "", "Signature / date", ""]]
        _table(fig, [0.06, max(y - 0.08, 0.04), 0.88, 0.08], sign, [0.3, 0.25, 0.2, 0.25], header=False)
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue(), test_id
