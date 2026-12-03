import pandas as pd
import pytest

from bench_stats import stats as S


def make_game(**kw):
    g = S.new_game("2026-12-01", "Central", "Home", 8, "live")
    g.update(kw)
    return g


def test_points():
    assert S.pts({"p2m": 4, "p3m": 2, "ftm": 3}) == 17


def test_made_shot_counts_plus_minus_for_players_on_floor():
    g = make_game()
    S.set_on_court(g, ["a", "b"])
    S.record_stat(g, "a", "3 ✓")
    assert g["box"]["a"]["p3m"] == 1 and g["box"]["a"]["p3a"] == 1
    assert g["box"]["a"]["pm"] == 3 and g["box"]["b"]["pm"] == 3
    S.record_opponent(g, 2)
    assert g["opp_score"] == 2 and g["box"]["a"]["pm"] == 1


def test_missed_shot_does_not_score():
    g = make_game()
    S.record_stat(g, "a", "2 ✗")
    assert S.team_points(g) == 0 and g["box"]["a"]["p2a"] == 1


def test_undo_reverses_last_event():
    g = make_game()
    S.set_on_court(g, ["a"])
    S.record_stat(g, "a", "2 ✓")
    S.record_opponent(g, 3)
    S.undo(g)
    assert g["opp_score"] == 0 and g["box"]["a"]["pm"] == 2
    S.undo(g)
    assert S.team_points(g) == 0 and g["box"]["a"]["pm"] == 0
    assert S.undo(g) is None


def test_clock_credits_minutes_only_while_running():
    g = make_game(on_court=["a"], running=True, tick_at=1000.0, rem=480.0)
    S.credit(g, now=1030.0)
    assert g["box"]["a"]["sec"] == pytest.approx(30)
    assert g["rem"] == pytest.approx(450)
    g["running"] = False
    S.credit(g, now=2000.0)
    assert g["box"]["a"]["sec"] == pytest.approx(30)


def test_clock_stops_at_zero():
    g = make_game(on_court=["a"], running=True, tick_at=0.0, rem=10.0)
    S.credit(g, now=100.0)
    assert g["rem"] == 0 and not g["running"] and g["box"]["a"]["sec"] == pytest.approx(10)


def test_next_period_and_overtime_length():
    g = make_game(period=4)
    S.next_period(g)
    assert g["period"] == 5 and g["rem"] == S.OT_MINUTES * 60 and S.period_label(5) == "OT"


def test_season_counts_final_games_and_prior_totals():
    final = make_game(status="final", box={"a": {"p2m": 4, "p2a": 8, "p3m": 2, "p3a": 5, "played": True}})
    live = make_game(status="live", box={"a": {"p2m": 10, "p2a": 10, "played": True}})
    dnp = make_game(status="final", box={"b": {}})
    prior = {"id": "prior", "kind": "prior", "box": {"a": {"gp": 3, "ftm": 6, "fta": 9}}}
    tot = S.season_totals([final, live, dnp, prior])
    assert tot["a"]["gp"] == 4
    assert tot["a"]["p2m"] == 4 and tot["a"]["ftm"] == 6
    assert "b" not in tot
    assert S.team_games([final, live, dnp, prior]) == 2 + 3


def test_stat_row_matches_spreadsheet_formulas():
    row = S.stat_row({"p2m": 8, "p2a": 16, "p3m": 4, "p3a": 10, "ftm": 6, "fta": 8, "oreb": 4, "dreb": 10,
                      "ast": 6, "to": 4}, gp=2)
    assert row["FG"] == 12 and row["FGA"] == 26
    assert row["FG%"] == pytest.approx(12 / 26)
    assert row["eFG%"] == pytest.approx((12 + 0.5 * 4) / 26)
    assert row["PTS"] == 34 and row["PPG"] == 17
    assert row["TREB"] == 14 and row["REB/G"] == 7
    assert S.stat_row({}, 0)["FG%"] is None and S.stat_row({}, 0)["PPG"] is None


def test_season_table_columns_and_team_row():
    players = [{"id": "a", "num": "3", "name": "Alex"}, {"id": "b", "num": "10", "name": "Jordan"}]
    g = make_game(status="final", box={"a": {"p2m": 2, "p2a": 4, "played": True},
                                      "b": {"p3m": 1, "p3a": 2, "played": True}})
    t = S.season_table(players, [g])
    expected = ["#", "Player", "GP", "FG", "FGA", "FG%", "3PT", "3PTA", "3PT%", "eFG%", "FT", "FTA", "FT%", "PTS",
                "PPG", "OREB", "OREB/G", "DREB", "DREB/G", "TREB", "REB/G", "AST", "AST/G", "TO", "TO/G", "STL",
                "STL/G", "BLK", "BLK/G", "MIN/G", "PF", "+/-"]
    assert list(t.columns) == expected
    assert list(t["Player"]) == ["Alex", "Jordan", "Team"]
    assert t.iloc[-1]["PTS"] == 7 and t.iloc[-1]["GP"] == 1


def test_box_editor_round_trip_keeps_exact_seconds():
    players = [{"id": "a", "num": "3", "name": "Alex"}, {"id": "b", "num": "10", "name": "Jordan"}]
    g = make_game(box={"a": {"sec": 605.0, "p2m": 1, "p2a": 2, "played": True}})
    df = S.box_frame(players, g)
    assert df.loc[0, "MIN"] == 10
    df.loc[1, "FTM"] = 2
    df.loc[1, "FTA"] = 2
    box = S.box_from_frame(df, g)
    assert box["a"]["sec"] == 605.0
    assert box["b"]["ftm"] == 2 and box["b"]["played"] is True


def test_box_warnings_flag_makes_over_attempts():
    df = pd.DataFrame([{"#": "3", "Player": "Alex", "2PM": 3, "2PA": 2, "3PM": 0, "3PA": 0, "FTM": 0, "FTA": 0}])
    assert S.box_warnings(df) == ["#3 Alex: 2PM is more than 2PA"]


@pytest.mark.parametrize("pasted", [
    "https://abcd1234.supabase.co",
    "https://abcd1234.supabase.co/",
    "https://abcd1234.supabase.co/rest/v1/",
    "https://abcd1234.supabase.co/rest/v1",
    " abcd1234.supabase.co ",
    '"https://abcd1234.supabase.co"',
    "https://supabase.com/dashboard/project/abcd1234/settings/api",
])
def test_supabase_url_is_normalized(pasted):
    from bench_stats.store import normalize_url
    assert normalize_url(pasted) == "https://abcd1234.supabase.co"
