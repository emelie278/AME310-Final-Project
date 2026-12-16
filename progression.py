"""Game layer: XP, objectives for the next level, achievements, and saving progress in the URL.

All of it is derived from one progress record kept in st.session_state, so the
rules for unlocking a level live in levels.unlocked_level() and nowhere else.
"""
import base64
import json
import zlib

import levels as lv

# ------------------------------------------------------------------ XP
XP = {"training": 100, "faults": 150, "investigations": 300, "mission_base": 200, "mission_score": 200,
      "first_run": 50, "campaign": 500}


def xp_total(state) -> int:
    sol = state["solved"]
    xp = XP["training"] * len(sol.get("training", ()))
    xp += XP["faults"] * len(sol.get("faults", ()))
    xp += XP["investigations"] * len(sol.get("investigations", ()))
    xp += sum(XP["mission_base"] + XP["mission_score"] * sc for sc in state["mission_log"].values())
    xp += XP["first_run"] if state["flags"].get("first_run") else 0
    xp += XP["campaign"] if state["flags"].get("campaign") else 0
    return int(xp)


# ------------------------------------------------------------------ objectives for the next level
def objectives(state, level: int):
    """Checklist for leaving `level`: (text, done, have, need, page, mission_key)."""
    p = state["progress"]
    if level == 1:
        return [("Pass 3 training challenges", p["training"] >= 3, p["training"], 3, "Training", None)]
    if level == 2:
        return [("Diagnose 2 faults from telemetry", p["faults"] >= 2, p["faults"], 2, "Fault diagnosis", None),
                ("Pass 2 missions (any of Missions 1-4)", p["missions"] >= 2, p["missions"], 2, "Mission mode", None)]
    if level == 3:
        return [("Close 2 failure investigations", p["investigations"] >= 2, p["investigations"], 2,
                 "Failure investigation", None),
                ("Pass Mission 6: Composite Flight Tank", bool(p["copv_passed"]), int(bool(p["copv_passed"])), 1,
                 "Mission mode", "copv")]
    return [("Get a test campaign approved (budget, schedule, reliability)", bool(state["flags"].get("campaign")),
             int(bool(state["flags"].get("campaign"))), 1, "Campaign planner", None)]


def level_progress(state, level: int) -> float:
    obs = objectives(state, level)
    return sum(min(have / need, 1.0) for _, _, have, need, _, _ in obs) / len(obs)


# ------------------------------------------------------------------ achievements
def achievements(state):
    sol, p, f, ml = state["solved"], state["progress"], state["flags"], state["mission_log"]
    return [
        ("rocket_launch", "First light", "Run your first test on the stand.", bool(f.get("first_run"))),
        ("task_alt", "First try", "Solve a training challenge on the first attempt.", bool(f.get("first_try"))),
        ("school", "By the book", "Pass all 4 training challenges.", len(sol.get("training", ())) >= 4),
        ("sensors", "Sharp eye", "Catch the drifting pressure transducer.", "pt_drift" in sol.get("faults", ())),
        ("troubleshoot", "Fault finder", "Diagnose 3 different faults.", len(sol.get("faults", ())) >= 3),
        ("flag", "Mission ready", "Pass any mission.", len(ml) >= 1),
        ("workspace_premium", "Gold standard", "Score 90 % or more on a mission.", any(v >= 0.9 for v in ml.values())),
        ("layers", "Composite qualified", "Pass Mission 6 with a COPV.", bool(p["copv_passed"])),
        ("search", "Root cause", "Close a failure investigation.", len(sol.get("investigations", ())) >= 1),
        ("gavel", "Review board", "Close all 3 failure investigations.", len(sol.get("investigations", ())) >= 3),
        ("payments", "On budget", "Get a test campaign approved.", bool(f.get("campaign"))),
        ("military_tech", "Mission Director", "Reach Level 4.", lv.unlocked_level(p) >= 4),
    ]


# ------------------------------------------------------------------ save / load in the URL
def encode(state) -> str:
    data = {"s": {k: sorted(v) for k, v in state["solved"].items()},
            "m": {k: round(v, 4) for k, v in state["mission_log"].items()},
            "f": {k: 1 for k, v in state["flags"].items() if v},
            "l": state["level"], "n": state.get("engineer", "")}
    raw = zlib.compress(json.dumps(data, separators=(",", ":")).encode())
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode(code: str):
    try:
        raw = zlib.decompress(base64.urlsafe_b64decode(code + "=" * (-len(code) % 4)))
        d = json.loads(raw)
        solved = {k: set(v) for k, v in d.get("s", {}).items()}
        ml = {k: float(v) for k, v in d.get("m", {}).items()}
        flags = {k: bool(v) for k, v in d.get("f", {}).items()}
        prog = {"training": len(solved.get("training", ())), "faults": len(solved.get("faults", ())),
                "missions": len(ml), "investigations": len(solved.get("investigations", ())),
                "copv_passed": "copv" in ml}
        return {"solved": solved, "mission_log": ml, "flags": flags, "progress": prog,
                "level": int(d.get("l", 1)), "engineer": d.get("n", "")}
    except Exception:
        return None
