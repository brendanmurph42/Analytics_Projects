"""Game and season stat logic. Pure functions on plain dicts, so it is easy to test.

A game is a dict like the rows in the `games` table:
    {"id", "kind": "game" | "prior", "mode": "live" | "box", "date", "opp", "site",
     "len" (quarter minutes), "period", "rem" (seconds left in period), "running",
     "tick_at" (epoch seconds of the last clock credit), "status": "live" | "final",
     "opp_score", "box": {player_id: {stat: n}}, "on_court": [player_id], "log": [event]}

The "prior" game (id "prior") holds season-to-date totals from before the app was used,
with a "gp" count per player instead of a "played" flag.
"""
from __future__ import annotations

import time
import uuid

import pandas as pd

KEYS = ["p2m", "p2a", "p3m", "p3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "to", "pf"]

# Live stat buttons: label -> increments for the player
BUTTONS: dict[str, dict[str, int]] = {
    "2 ✓": {"p2m": 1, "p2a": 1},
    "2 ✗": {"p2a": 1},
    "3 ✓": {"p3m": 1, "p3a": 1},
    "3 ✗": {"p3a": 1},
    "FT ✓": {"ftm": 1, "fta": 1},
    "FT ✗": {"fta": 1},
    "OREB": {"oreb": 1},
    "DREB": {"dreb": 1},
    "AST": {"ast": 1},
    "STL": {"stl": 1},
    "BLK": {"blk": 1},
    "TO": {"to": 1},
    "FOUL": {"pf": 1},
}

OT_MINUTES = 4
LOG_LIMIT = 600


def n0(v) -> float:
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def pts(s: dict) -> int:
    return int(2 * n0(s.get("p2m")) + 3 * n0(s.get("p3m")) + n0(s.get("ftm")))


def team_points(game: dict) -> int:
    return sum(pts(s) for s in (game.get("box") or {}).values())


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def new_game(date: str, opp: str, site: str, quarter_len: int, mode: str) -> dict:
    now = time.time()
    return {
        "id": new_id(), "kind": "game", "mode": mode, "date": date, "opp": opp.strip(), "site": site,
        "len": quarter_len, "period": 1, "rem": quarter_len * 60.0, "running": False, "tick_at": now,
        "status": "live" if mode == "live" else "final", "opp_score": 0,
        "box": {}, "on_court": [], "log": [],
    }


# ---------- live game ----------

def _tick(game: dict, now: float) -> float:
    t = game.get("tick_at")
    return now if t is None else n0(t)


def credit(game: dict, now: float | None = None) -> None:
    """Run the game clock forward to `now`, crediting seconds to players on the floor."""
    now = time.time() if now is None else now
    if not game.get("running"):
        game["tick_at"] = now
        return
    dt = max(0.0, min(now - _tick(game, now), n0(game.get("rem"))))
    game["tick_at"] = now
    game["rem"] = n0(game.get("rem")) - dt
    box = game.setdefault("box", {})
    for pid in game.get("on_court") or []:
        s = box.setdefault(pid, {})
        s["sec"] = n0(s.get("sec")) + dt
    if game["rem"] <= 0:
        game["rem"] = 0.0
        game["running"] = False


def clock_now(game: dict, now: float | None = None) -> float:
    """Seconds left in the period right now, without changing the game."""
    now = time.time() if now is None else now
    rem = n0(game.get("rem"))
    if game.get("running"):
        rem -= max(0.0, now - _tick(game, now))
    return max(0.0, rem)


def _apply(game: dict, changes: dict, opp: int, sign: int) -> None:
    box = game.setdefault("box", {})
    for pid, delta in changes.items():
        s = box.setdefault(pid, {})
        for k, v in delta.items():
            s[k] = n0(s.get(k)) + sign * v
    game["opp_score"] = int(n0(game.get("opp_score")) + sign * opp)


def _log(game: dict, label: str, changes: dict, opp: int = 0) -> None:
    log = game.setdefault("log", [])
    log.append({"label": label, "ch": changes, "opp": opp})
    if len(log) > LOG_LIMIT:
        del log[: len(log) - LOG_LIMIT]


def record_stat(game: dict, pid: str, button: str, label_name: str = "") -> None:
    """Add one stat for a player. Made shots add +/- for everyone on the floor."""
    delta = dict(BUTTONS[button])
    changes = {pid: delta}
    made = pts(delta)
    if made:
        for other in game.get("on_court") or []:
            changes.setdefault(other, {})
            changes[other] = {**changes[other], "pm": changes[other].get("pm", 0) + made}
    _apply(game, changes, 0, 1)
    game["box"][pid]["played"] = True
    _log(game, f"{label_name} {button}".strip(), changes)


def record_opponent(game: dict, points: int) -> None:
    changes = {pid: {"pm": -points} for pid in game.get("on_court") or []}
    _apply(game, changes, points, 1)
    _log(game, f"{game.get('opp') or 'Opponent'} +{points}", changes, points)


def undo(game: dict) -> str | None:
    log = game.get("log") or []
    if not log:
        return None
    e = log.pop()
    _apply(game, e.get("ch") or {}, int(e.get("opp") or 0), -1)
    return e.get("label")


def set_on_court(game: dict, pids: list[str]) -> None:
    game["on_court"] = list(pids)
    box = game.setdefault("box", {})
    for pid in pids:
        box.setdefault(pid, {})["played"] = True


def toggle_clock(game: dict) -> None:
    if not game.get("running") and n0(game.get("rem")) <= 0:
        return
    game["running"] = not game.get("running")
    game["tick_at"] = time.time()


def next_period(game: dict) -> None:
    game["running"] = False
    game["period"] = int(n0(game.get("period"))) + 1
    game["rem"] = (OT_MINUTES if game["period"] > 4 else int(n0(game.get("len")) or 8)) * 60.0


def period_label(period: int) -> str:
    return f"Q{period}" if period <= 4 else ("OT" if period == 5 else f"OT{period - 4}")


def end_game(game: dict) -> None:
    game["running"] = False
    game["status"] = "final"


def mmss(sec: float) -> str:
    import math
    t = max(0, math.ceil(sec))
    return f"{t // 60}:{t % 60:02d}"


def player_line(s: dict) -> str:
    fgm = n0(s.get("p2m")) + n0(s.get("p3m"))
    fga = n0(s.get("p2a")) + n0(s.get("p3a"))
    i = lambda k: int(n0(s.get(k)))
    pm = i("pm")
    return (f"{pts(s)} PTS · {int(fgm)}-{int(fga)} FG · {i('p3m')}-{i('p3a')} 3P · {i('ftm')}-{i('fta')} FT · "
            f"{i('oreb') + i('dreb')} REB · {i('ast')} AST · {i('stl')} STL · {i('blk')} BLK · {i('to')} TO · "
            f"{i('pf')} PF · {mmss(n0(s.get('sec')))} MIN · {'+' if pm > 0 else ''}{pm}")


# ---------- season ----------

def season_totals(games: list[dict]) -> dict[str, dict]:
    """Totals per player from final games plus the earlier-season ("prior") totals."""
    tot: dict[str, dict] = {}

    def add(pid, s, gp):
        t = tot.setdefault(pid, {"gp": 0, "sec": 0.0, "pm": 0.0, **{k: 0.0 for k in KEYS}})
        for k in KEYS + ["sec", "pm"]:
            t[k] += n0(s.get(k))
        t["gp"] += gp

    for g in games:
        box = g.get("box") or {}
        if g.get("kind") == "prior":
            for pid, s in box.items():
                add(pid, s, int(n0(s.get("gp"))))
        elif g.get("status") == "final":
            for pid, s in box.items():
                if s.get("played"):
                    add(pid, s, 1)
    return tot


def team_games(games: list[dict]) -> int:
    finals = sum(1 for g in games if g.get("kind") != "prior" and g.get("status") == "final")
    prior = next((g for g in games if g.get("kind") == "prior"), None)
    prior_gp = max([int(n0(s.get("gp"))) for s in (prior or {}).get("box", {}).values()] or [0])
    return finals + prior_gp


def _ratio(a, b):
    return a / b if b else None


def stat_row(t: dict, gp: int) -> dict:
    """One season-table row in the team spreadsheet's column order (then MIN/G, PF, +/-)."""
    fg = n0(t.get("p2m")) + n0(t.get("p3m"))
    fga = n0(t.get("p2a")) + n0(t.get("p3a"))
    p3, p3a, ft, fta = n0(t.get("p3m")), n0(t.get("p3a")), n0(t.get("ftm")), n0(t.get("fta"))
    oreb, dreb = n0(t.get("oreb")), n0(t.get("dreb"))
    per = lambda v: _ratio(v, gp)
    return {
        "GP": gp,
        "FG": fg, "FGA": fga, "FG%": _ratio(fg, fga),
        "3PT": p3, "3PTA": p3a, "3PT%": _ratio(p3, p3a),
        "eFG%": _ratio(fg + 0.5 * p3, fga),
        "FT": ft, "FTA": fta, "FT%": _ratio(ft, fta),
        "PTS": pts(t), "PPG": per(pts(t)),
        "OREB": oreb, "OREB/G": per(oreb),
        "DREB": dreb, "DREB/G": per(dreb),
        "TREB": oreb + dreb, "REB/G": per(oreb + dreb),
        "AST": n0(t.get("ast")), "AST/G": per(n0(t.get("ast"))),
        "TO": n0(t.get("to")), "TO/G": per(n0(t.get("to"))),
        "STL": n0(t.get("stl")), "STL/G": per(n0(t.get("stl"))),
        "BLK": n0(t.get("blk")), "BLK/G": per(n0(t.get("blk"))),
        "MIN/G": per(n0(t.get("sec")) / 60) if n0(t.get("sec")) else None,
        "PF": n0(t.get("pf")),
        "+/-": n0(t.get("pm")),
    }


PCT_COLS = ["FG%", "3PT%", "eFG%", "FT%"]
PER_GAME_COLS = ["PPG", "OREB/G", "DREB/G", "REB/G", "AST/G", "TO/G", "STL/G", "BLK/G", "MIN/G"]


def season_table(players: list[dict], games: list[dict]) -> pd.DataFrame:
    """Season table: one row per active player, plus a Team row at the bottom."""
    tot = season_totals(games)
    rows = []
    team = {"gp": 0, "sec": 0.0, "pm": 0.0, **{k: 0.0 for k in KEYS}}
    for p in sorted_players(players):
        t = tot.get(p["id"], {"gp": 0})
        rows.append({"#": str(p.get("num", "")), "Player": p.get("name", ""), **stat_row(t, int(t.get("gp", 0)))})
        for k in KEYS:
            team[k] += n0(t.get(k))
    if rows:
        tg = team_games(games)
        row = {"#": "", "Player": "Team", **stat_row(team, tg)}
        row["MIN/G"] = None
        row["+/-"] = None
        rows.append(row)
    return pd.DataFrame(rows)


def sorted_players(players: list[dict]) -> list[dict]:
    def key(p):
        num = str(p.get("num", ""))
        return (0, int(num), "") if num.isdigit() else (1, 0, num)
    return sorted((p for p in players if p.get("active", True)), key=key)


# ---------- box score editor ----------

BOX_COLS = [("sec", "MIN"), ("p2m", "2PM"), ("p2a", "2PA"), ("p3m", "3PM"), ("p3a", "3PA"), ("ftm", "FTM"),
            ("fta", "FTA"), ("oreb", "OREB"), ("dreb", "DREB"), ("ast", "AST"), ("stl", "STL"), ("blk", "BLK"),
            ("to", "TO"), ("pf", "PF")]


def box_frame(players: list[dict], game: dict) -> pd.DataFrame:
    prior = game.get("kind") == "prior"
    rows = []
    for p in sorted_players(players):
        s = (game.get("box") or {}).get(p["id"], {})
        row = {"id": p["id"], "#": str(p.get("num", "")), "Player": p.get("name", "")}
        if prior:
            row["GP"] = int(n0(s.get("gp")))
        else:
            row["Played"] = bool(s.get("played"))
        for k, label in BOX_COLS:
            row[label] = int(round(n0(s.get("sec")) / 60)) if k == "sec" else int(n0(s.get(k)))
        rows.append(row)
    return pd.DataFrame(rows)


def box_from_frame(df: pd.DataFrame, game: dict) -> dict:
    """Turn edited box-score rows back into a game's box. Keeps exact seconds when minutes didn't change."""
    prior = game.get("kind") == "prior"
    old_box = game.get("box") or {}
    box = {}
    for _, r in df.iterrows():
        pid = r["id"]
        old = old_box.get(pid, {})
        s = dict(old)
        any_val = False
        for k, label in BOX_COLS:
            v = max(0, int(n0(r.get(label))))
            if k == "sec":
                if round(n0(old.get("sec")) / 60) != v:
                    s["sec"] = v * 60.0
            else:
                s[k] = v
            any_val = any_val or v > 0
        if prior:
            s["gp"] = max(0, int(n0(r.get("GP"))))
            any_val = any_val or s["gp"] > 0
        else:
            s["played"] = bool(r.get("Played")) or any_val
        if any_val or s.get("played") or old:
            box[pid] = s
    return box


def box_warnings(df: pd.DataFrame) -> list[str]:
    out = []
    for _, r in df.iterrows():
        for m, a in (("2PM", "2PA"), ("3PM", "3PA"), ("FTM", "FTA")):
            if n0(r.get(m)) > n0(r.get(a)):
                out.append(f"#{r['#']} {r['Player']}: {m} is more than {a}")
    return out
