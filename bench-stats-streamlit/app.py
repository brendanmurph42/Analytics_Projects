"""Bench Stats: live stat entry and season stats for a high school basketball team."""
from __future__ import annotations

import datetime as dt
import hmac
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from bench_stats import stats as S
from bench_stats.store import LocalStore, SupabaseStore

st.set_page_config(page_title="Bench Stats", page_icon="🏀", layout="wide")

DEFAULT_COLORS = {"main": "#4fb3e8", "acc": "#ff7a1a", "board": "#10223a"}
PRESETS = {
    "Sky & orange": DEFAULT_COLORS,
    "Red & black": {"main": "#b31b1b", "acc": "#e8333a", "board": "#141414"},
    "Royal & gold": {"main": "#1d4ed8", "acc": "#f5b700", "board": "#0f1d4a"},
    "Green & gold": {"main": "#1f7a3a", "acc": "#f2b705", "board": "#0e2a17"},
    "Maroon & white": {"main": "#7a1f2b", "acc": "#e05468", "board": "#2a0c11"},
    "Purple & gold": {"main": "#5b2a86", "acc": "#f2b705", "board": "#1e0f2e"},
    "Black & orange": {"main": "#1f1f1f", "acc": "#ff7a1a", "board": "#000000"},
    "Navy & silver": {"main": "#1b2f5b", "acc": "#9fb3c8", "board": "#0b1730"},
}
PAGES = ["Roster & season", "Games", "Live game", "Box score"]


# ---------- setup ----------

def secret(name: str, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:  # no secrets file at all
        return default


@st.cache_resource
def get_store():
    url, key = secret("SUPABASE_URL"), secret("SUPABASE_KEY")
    if url and key:
        return SupabaseStore(url, key)
    return LocalStore(Path(__file__).parent / "local_data.json")


def db_error_message(e: Exception) -> str:
    """Plain-language help for the usual setup mistakes, followed by Supabase's own message."""
    text = str(e)
    if "PGRST125" in text or "Invalid path" in text:
        why = ("Supabase didn't recognize the address. In the app's Secrets, SUPABASE_URL should be just the "
               "project URL, like https://abcd1234.supabase.co (nothing after .co).")
    elif "PGRST205" in text or "Could not find the table" in text or "does not exist" in text:
        why = "Connected to Supabase, but the tables aren't there yet. Run schema.sql in Supabase's SQL Editor, then reload."
    elif "42501" in text or "permission denied" in text:
        why = ("Connected to Supabase, but the app isn't allowed to use the tables yet. Newer Supabase projects "
               "don't open new tables to the API automatically. Run schema.sql again in Supabase's SQL Editor "
               "(it now includes the GRANT lines), then reload.")
    elif "Invalid API key" in text or "401" in text or "JWT" in text or "No API key" in text:
        why = ("Supabase refused the key. In the app's Secrets, SUPABASE_KEY should be the secret key "
               "(service_role, or one starting with sb_secret_), copied in full, not the anon or publishable key.")
    else:
        why = "Can't reach the database right now. Check the internet connection and reload."
    return f"{why}\n\nDetails from Supabase: {text}"


def password_gate() -> None:
    pw = secret("APP_PASSWORD")
    if not pw or st.session_state.get("authed"):
        return
    st.title("Bench Stats")
    with st.form("login"):
        entered = st.text_input("Team password", type="password")
        if st.form_submit_button("Open", type="primary"):
            if hmac.compare_digest(entered, str(pw)):
                st.session_state.authed = True
                st.rerun()
            st.error("That password isn't right.")
    st.stop()


def text_on(hex_color: str) -> str:
    def lin(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#10223a" if 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b) > 0.36 else "#ffffff"


def valid_colors(c) -> dict:
    c = c if isinstance(c, dict) else {}
    ok = lambda v: isinstance(v, str) and len(v) == 7 and v.startswith("#")
    return {k: (c.get(k) if ok(c.get(k)) else d) for k, d in DEFAULT_COLORS.items()}


def inject_css(c: dict) -> None:
    st.markdown(f"""<style>
    .bs-band {{background:{c['main']};color:{text_on(c['main'])};padding:14px 20px;border-radius:12px;margin-bottom:8px;
      display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px}}
    .bs-band .t {{margin:0;font-size:30px;font-weight:700;line-height:1.1}}
    .bs-band span {{font-size:14px;opacity:.85}}
    .stButton button[kind=primary], .stFormSubmitButton button[kind=primary] {{background:{c['acc']};border-color:{c['acc']};color:{text_on(c['acc'])}}}
    .bs-board {{background:{c['board']};color:{text_on(c['board'])};border-radius:14px;padding:12px 20px;display:grid;
      grid-template-columns:1fr auto 1fr;align-items:center;gap:12px}}
    .bs-board .sc {{font-size:56px;font-weight:700;line-height:1}}
    .bs-board .us .sc {{color:{c['acc']}}}
    .bs-board .r {{text-align:right}}
    .bs-board .mid {{text-align:center;font-size:18px}}
    .bs-clock {{font-size:44px;font-weight:700;font-variant-numeric:tabular-nums;text-align:center;line-height:1.1}}
    div[data-testid="stHorizontalBlock"] .stButton button {{min-height:52px;font-weight:600}}
    </style>""", unsafe_allow_html=True)


def esc(v) -> str:
    return (str(v if v is not None else "").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#39;"))


def go(page: str, **state) -> None:
    """Switch pages on the next run (the page picker can't be changed once it's drawn)."""
    st.session_state.next_page = page
    st.session_state.update(state)


def sval(v) -> str:
    return "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()


def save_game(store, game: dict) -> bool:
    try:
        store.save_game(game)
        return True
    except Exception as e:  # network or Supabase error
        st.session_state.flash = ("error", f"Couldn't save: {e}")
        return False


def fmt_date(s: str) -> str:
    try:
        d = dt.date.fromisoformat(str(s))
        return f"{d:%b} {d.day}"
    except ValueError:
        return str(s or "")


def n_tick(g: dict) -> float:
    return S.n0(g.get("tick_at"))


def player_label(p: dict) -> str:
    return f"#{p.get('num', '')} {p.get('name', '')}"


# ---------- roster & season ----------

def page_roster(store, players, games):
    st.subheader("Roster")
    st.caption("Add a row for each player. Edit cells directly; select rows and press Delete to remove them. Then save.")
    df = pd.DataFrame([{"id": p["id"], "#": str(p.get("num", "")), "Name": p.get("name", ""),
                        "Position": p.get("pos") or None, "Grade": p.get("grade") or None}
                       for p in S.sorted_players(players)], columns=["id", "#", "Name", "Position", "Grade"])
    edited = st.data_editor(
        df, key="roster_editor", num_rows="dynamic", hide_index=True, use_container_width=True,
        column_order=["#", "Name", "Position", "Grade"],
        column_config={
            "#": st.column_config.TextColumn(max_chars=3, required=True, width="small"),
            "Name": st.column_config.TextColumn(required=True),
            "Position": st.column_config.SelectboxColumn(options=["G", "F", "C", "G/F", "F/C"]),
            "Grade": st.column_config.SelectboxColumn(options=["9", "10", "11", "12"]),
        })
    if st.button("Save roster", type="primary"):
        before = {p["id"]: p for p in players}
        keep = set()
        for _, r in edited.iterrows():
            num, name = sval(r["#"]), sval(r["Name"])
            if not num or not name:
                continue
            pid = r["id"] if isinstance(r["id"], str) and r["id"] else S.new_id()
            keep.add(pid)
            row = {"id": pid, "num": num, "name": name, "pos": sval(r["Position"]), "grade": sval(r["Grade"]),
                   "active": True}
            old = before.get(pid)
            if not old or any(str(old.get(k) or "") != str(row[k]) for k in ("num", "name", "pos", "grade")):
                store.save_player(row)
        for pid, p in before.items():
            if p.get("active", True) and pid not in keep:
                store.delete_player(pid)
        st.session_state.pop("roster_editor", None)
        st.session_state.flash = ("success", "Roster saved.")
        st.rerun()

    finals = sum(1 for g in games if g.get("kind") != "prior" and g.get("status") == "final")
    prior = next((g for g in games if g.get("kind") == "prior"), None)
    left, right = st.columns([3, 1])
    left.subheader("Season stats")
    left.caption(f"{finals} final game{'s' if finals != 1 else ''}{' + earlier-season totals' if prior else ''}. "
                 "eFG% = (FG + 0.5 × 3PT) ÷ FGA. Click a column header to sort.")
    right.button("Earlier-season totals", use_container_width=True,
                 on_click=go, args=("Box score",), kwargs={"box_id": "prior"})
    table = S.season_table(players, games)
    if table.empty:
        st.info("No players yet. Add the roster above: number and name are all you need.")
        return
    num_cols = list(table.columns[2:])
    table[num_cols] = table[num_cols].apply(pd.to_numeric, errors="coerce").astype(float)
    for c in S.PCT_COLS:
        table[c] = table[c] * 100
    cfg = {"#": st.column_config.TextColumn(pinned=True, width="small"),
           "Player": st.column_config.TextColumn(pinned=True)}
    for c in table.columns[2:]:
        if c in S.PCT_COLS:
            cfg[c] = st.column_config.NumberColumn(format="%.1f%%")
        elif c in S.PER_GAME_COLS:
            cfg[c] = st.column_config.NumberColumn(format="%.1f")
        elif c == "+/-":
            cfg[c] = st.column_config.NumberColumn(format="%+d")
        else:
            cfg[c] = st.column_config.NumberColumn(format="%d")
    st.dataframe(table, hide_index=True, use_container_width=True, column_config=cfg,
                 height=min(38 * (len(table) + 1) + 4, 700))
    st.download_button("Download season stats (CSV)", table.to_csv(index=False).encode(), "season_stats.csv",
                       "text/csv")


# ---------- games ----------

def page_games(store, players, games):
    st.subheader("New game")
    with st.form("new_game", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns([1, 2, 1, 1])
        date = c1.date_input("Date", value=dt.date.today())
        opp = c2.text_input("Opponent", placeholder="e.g. Central")
        site = c3.selectbox("Site", ["Home", "Away", "Neutral"])
        qlen = c4.selectbox("Quarter length", [8, 7, 6, 10], format_func=lambda m: f"{m} min")
        b1, b2, _ = st.columns([1, 1, 3])
        live = b1.form_submit_button("Start live game", type="primary", use_container_width=True)
        box = b2.form_submit_button("Enter box score after", use_container_width=True)
    if live or box:
        if not opp.strip():
            st.warning("Enter the opponent's name.")
        else:
            g = S.new_game(date.isoformat(), opp, site, int(qlen), "live" if live else "box")
            if save_game(store, g):
                if live:
                    go("Live game", live_id=g["id"])
                else:
                    go("Box score", box_id=g["id"])
                st.rerun()

    st.subheader("Games")
    real = sorted((g for g in games if g.get("kind") != "prior"),
                  key=lambda g: (str(g.get("date") or ""), str(g.get("id"))), reverse=True)
    if not real:
        st.info("No games yet. Start one live, or enter a box score for a game that's already been played.")
        return
    armed = st.session_state.get("armed")
    for g in real:
        us, them = S.team_points(g), int(S.n0(g.get("opp_score")))
        final = g.get("status") == "final"
        res = ("W" if us > them else "L" if us < them else "T") if final else ""
        prefix = "@ " if g.get("site") == "Away" else "vs "
        c = st.columns([1, 3, 1.4, 1.2, 1.3, 1.2, 1.3])
        c[0].write(fmt_date(g.get("date")))
        c[1].write(f"**{prefix}{g.get('opp', '')}**")
        c[2].write(f"**{res}** {us}–{them}")
        c[3].write("Final" if final else ":orange[In progress]")
        if g.get("mode") == "live":
            c[4].button("Reopen live" if final else "Open live", key=f"open_{g['id']}", use_container_width=True,
                        on_click=reopen, args=(store, g["id"]))
        c[5].button("Box score", key=f"box_{g['id']}", use_container_width=True,
                    on_click=go, args=("Box score",), kwargs={"box_id": g["id"]})
        if c[6].button("Confirm delete" if armed == g["id"] else "Delete", key=f"del_{g['id']}",
                       use_container_width=True):
            if armed == g["id"]:
                store.delete_game(g["id"])
                st.session_state.armed = None
            else:
                st.session_state.armed = g["id"]
            st.rerun()


def reopen(store, gid):
    g = store.game(gid)
    if g:
        g["status"] = "live"
        g["tick_at"] = time.time()
        save_game(store, g)
    go("Live game", live_id=gid)


# ---------- live ----------

def live_action(store, gid, fn, *args):
    """Load the latest copy of the game, run the clock forward, apply one change, save."""
    g = store.game(gid)
    if not g:
        return
    S.credit(g)
    fn(g, *args)
    save_game(store, g)


def on_court_changed(store, gid, label_to_id):
    picked = [label_to_id[x] for x in st.session_state.get("on_court_pick", [])]
    live_action(store, gid, S.set_on_court, picked)


def stat_clicked(store, gid, button, by_id):
    pid = st.session_state.get("live_player")
    if not pid:
        st.session_state.flash = ("warning", "Pick a player first, then tap the stat.")
        return
    p = by_id.get(pid, {})
    live_action(store, gid, S.record_stat, pid, button, f"#{p.get('num', '')}")


def page_live(store, players, games):
    gid = st.session_state.get("live_id")
    if not gid:  # after a reload, pick up the most recent game still in progress
        in_progress = sorted((x for x in games if x.get("mode") == "live" and x.get("status") == "live"),
                             key=lambda x: (str(x.get("date") or ""), n_tick(x)), reverse=True)
        gid = in_progress[0]["id"] if in_progress else None
        st.session_state.live_id = gid
    g = store.game(gid) if gid else None
    if not g:
        st.info("No live game open. Start one from the Games page.")
        st.button("Go to Games", on_click=go, args=("Games",))
        return
    ps = S.sorted_players(players)
    by_id = {p["id"]: p for p in ps}
    on = [pid for pid in (g.get("on_court") or []) if pid in by_id]

    us, them = S.team_points(g), int(S.n0(g.get("opp_score")))
    st.markdown(f"""<div class="bs-board"><div class="us"><div>Us</div><div class="sc">{us}</div></div>
      <div class="mid">{S.period_label(int(S.n0(g.get('period')) or 1))}{' · Final' if g.get('status') == 'final' else ''}</div>
      <div class="r"><div>{esc(g.get('opp'))}</div><div class="sc">{them}</div></div></div>""", unsafe_allow_html=True)

    @st.fragment(run_every=1 if g.get("running") else None)
    def clock():
        st.markdown(f'<div class="bs-clock">{S.mmss(S.clock_now(g))}</div>', unsafe_allow_html=True)
    clock()

    c = st.columns(4) + st.columns(4)
    c[0].button("Stop clock" if g.get("running") else "Start clock", type="secondary" if g.get("running") else "primary",
                use_container_width=True, on_click=live_action, args=(store, gid, S.toggle_clock))
    c[1].button("Next period", use_container_width=True, on_click=live_action, args=(store, gid, S.next_period))
    for i, v in enumerate((1, 2, 3)):
        c[2 + i].button(f"Opp +{v}", use_container_width=True, on_click=live_action,
                        args=(store, gid, S.record_opponent, v))
    c[5].button("Undo last", use_container_width=True, disabled=not g.get("log"),
                on_click=live_action, args=(store, gid, S.undo))
    c[6].button("Edit box score", use_container_width=True, on_click=go, args=("Box score",), kwargs={"box_id": gid})
    c[7].button("End game", use_container_width=True, disabled=g.get("status") == "final",
                on_click=live_action, args=(store, gid, S.end_game))

    if not ps:
        st.info("Add players on the Roster & season page first.")
        return

    label_to_id = {player_label(p): p["id"] for p in ps}
    st.session_state.on_court_pick = [player_label(by_id[pid]) for pid in on]
    st.multiselect("On the floor (minutes and +/- count for these players while the clock runs)",
                   list(label_to_id), key="on_court_pick", max_selections=5,
                   on_change=on_court_changed, args=(store, gid, label_to_id))

    order = on + [p["id"] for p in ps if p["id"] not in on]
    if st.session_state.get("live_player") not in order:
        st.session_state.live_player = None
    st.segmented_control("Player", order, key="live_player",
                         format_func=lambda pid: ("🟢 " if pid in on else "") + player_label(by_id[pid]))
    labels = list(S.BUTTONS)
    for row in (labels[:7], labels[7:]):
        cols = st.columns(7)
        for col, b in zip(cols, row):
            col.button(b, key=f"stat_{b}", use_container_width=True, type="primary" if "✓" in b else "secondary",
                       on_click=stat_clicked, args=(store, gid, b, by_id))

    recent = [e.get("label", "") for e in (g.get("log") or [])[-8:]][::-1]
    st.caption("Recent: " + (" · ".join(recent) if recent else "nothing yet"))

    rows = []
    for pid in order:
        s = (g.get("box") or {}).get(pid, {})
        fgm, fga = S.n0(s.get("p2m")) + S.n0(s.get("p3m")), S.n0(s.get("p2a")) + S.n0(s.get("p3a"))
        i = lambda k: int(S.n0(s.get(k)))
        rows.append({"": "🟢" if pid in on else "", "#": by_id[pid].get("num", ""), "Player": by_id[pid].get("name", ""),
                     "PTS": S.pts(s), "FG": f"{int(fgm)}-{int(fga)}", "3P": f"{i('p3m')}-{i('p3a')}",
                     "FT": f"{i('ftm')}-{i('fta')}", "REB": i("oreb") + i("dreb"), "AST": i("ast"),
                     "STL": i("stl"), "BLK": i("blk"), "TO": i("to"),
                     "PF": f"{i('pf')}{' ⚠️' if i('pf') >= 4 else ''}", "MIN": S.mmss(S.n0(s.get("sec"))),
                     "+/-": f"{'+' if i('pm') > 0 else ''}{i('pm')}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=38 * (len(rows) + 1) + 4)


# ---------- box score editor ----------

def page_box(store, players, games):
    bid = st.session_state.get("box_id")
    g = None
    if bid == "prior":
        g = store.game("prior") or {"id": "prior", "kind": "prior", "status": "final", "box": {}}
    elif bid:
        g = store.game(bid)
    if not g:
        st.info("Pick a game's Box score button on the Games page.")
        st.button("Go to Games", on_click=go, args=("Games",))
        return
    prior = g.get("kind") == "prior"
    if prior:
        st.subheader("Earlier-season totals")
        st.caption("Totals from games played before you started using this app. They add to each player's season "
                   "stats. Enter total minutes and the number of games each player played.")
    else:
        prefix = "@ " if g.get("site") == "Away" else "vs "
        st.subheader(f"Box score: {prefix}{g.get('opp', '')} · {fmt_date(g.get('date'))}")
        st.caption("Type each player's totals. Minutes are whole minutes. Anyone with a number gets a game played; "
                   "tick Played for someone who got in but didn't record a stat.")
    df = S.box_frame(players, g)
    if df.empty:
        st.info("Add players on the Roster & season page first.")
        return
    num_cfg = {label: st.column_config.NumberColumn(min_value=0, step=1, width="small") for _, label in S.BOX_COLS}
    edited = st.data_editor(df, key=f"box_editor_{g['id']}", hide_index=True, use_container_width=True,
                            disabled=["#", "Player"], column_order=[c for c in df.columns if c != "id"],
                            column_config={**num_cfg, "#": st.column_config.TextColumn(width="small"),
                                           "GP": st.column_config.NumberColumn(min_value=0, step=1, width="small")})
    team = int(sum(2 * S.n0(r["2PM"]) + 3 * S.n0(r["3PM"]) + S.n0(r["FTM"]) for _, r in edited.iterrows()))
    c1, c2, c3 = st.columns([1, 1, 1])
    opp_score = None
    if not prior:
        opp_score = c1.number_input("Opponent score", min_value=0, step=1, value=int(S.n0(g.get("opp_score"))))
    c2.metric("Team points", team)
    for w in S.box_warnings(edited):
        st.warning("Check: " + w)
    if c3.button("Save" if prior else "Save as final", type="primary", use_container_width=True):
        g["box"] = S.box_from_frame(edited, g)
        if not prior:
            g["opp_score"] = int(opp_score or 0)
            g["status"] = "final"
            g["running"] = False
        if save_game(store, g):
            st.session_state.flash = ("success", "Saved.")
            go("Roster & season" if prior else "Games")
            st.rerun()


# ---------- colors (sidebar) ----------

def colors_sidebar(store, colors):
    with st.sidebar.expander("Colors"):
        preset = st.selectbox("Preset", ["Custom"] + list(PRESETS), key="preset")
        base = PRESETS.get(preset, colors)
        main = st.color_picker("Header", base["main"], key=f"cmain_{preset}")
        acc = st.color_picker("Accent (score, made shots)", base["acc"], key=f"cacc_{preset}")
        board = st.color_picker("Scoreboard", base["board"], key=f"cboard_{preset}")
        if st.button("Save colors for everyone", use_container_width=True):
            store.save_setting("colors", {"main": main, "acc": acc, "board": board})
            st.rerun()


# ---------- main ----------

def main():
    password_gate()
    store = get_store()
    try:
        players, games = store.players(), store.games()
        colors = valid_colors(store.setting("colors"))
    except Exception as e:
        st.error(db_error_message(e))
        st.stop()
    inject_css(colors)
    st.markdown(f'<div class="bs-band"><div class="t">Bench Stats</div><span>'
                f'{"Saving to Supabase" if store.shared else "Saving to a local file on this computer"}</span></div>',
                unsafe_allow_html=True)
    if "next_page" in st.session_state:
        st.session_state.page = st.session_state.pop("next_page")
    if "page" not in st.session_state:
        st.session_state.page = PAGES[0]
    st.segmented_control("Page", PAGES, key="page", label_visibility="collapsed")
    page = st.session_state.get("page") or PAGES[0]
    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])
    if not store.shared:
        st.sidebar.warning("No Supabase settings found, so data is saved in local_data.json on this computer. "
                           "See the README to connect Supabase.")
    colors_sidebar(store, colors)
    {"Roster & season": page_roster, "Games": page_games, "Live game": page_live,
     "Box score": page_box}.get(page, page_roster)(store, players, games)


main()
