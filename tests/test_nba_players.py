from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import nba_model as nm
from src import nba_players as npl
from src import nba_source as ns


def test_parse_players_and_box_frame():
    summary = {"boxscore": {"players": [{
        "team": {"id": "13"},
        "statistics": [{
            "names": ["MIN", "PTS", "FG", "3PT", "FT", "REB", "AST", "TO", "STL", "BLK", "OREB", "DREB", "PF", "+/-"],
            "athletes": [
                {"athlete": {"id": "1", "displayName": "Star One"}, "starter": True, "didNotPlay": False,
                 "stats": ["36", "30", "11-20", "3-7", "5-6", "8", "7", "3", "2", "1", "1", "7", "2", "+9"]},
                {"athlete": {"id": "2", "displayName": "Bench Two"}, "starter": False, "didNotPlay": True,
                 "reason": "COACH'S DECISION", "stats": []},
            ]}]}]}}
    parsed = ns.parse_players(summary)
    assert list(parsed) == ["13"]
    box = ns.box_frame({"g1": parsed}).set_index("athlete_id")
    star = box.loc["1"]
    assert (star["min"], star["pts"], star["fgm"], star["fga"], star["ftm"], star["fta"], star["pm"]) == \
        (36, 30, 11, 20, 5, 6, 9)
    assert star["starter"] == 1 and box.loc["2", "min"] == 0 and box.loc["2", "pts"] == 0
    assert ns.parse_players({}) == {}


def test_play_probability():
    d = date(2026, 12, 18)
    assert npl.play_probability("Out", "Out for the season.", None, d) == (0.0, "fuera")
    assert npl.play_probability("Out", "Expected back Sunday.", "2026-12-18", d)[0] == 0.5
    assert npl.play_probability("Day-To-Day", "X is doubtful for Friday's game.", None, d)[0] == 0.25
    assert npl.play_probability("Day-To-Day", "X is questionable for Friday.", None, d)[0] == 0.5
    assert npl.play_probability("Day-To-Day", "X is probable to play Friday.", None, d)[0] == 0.9
    assert npl.play_probability("Day-To-Day", "X won't play Friday against Utah.", None, d)[0] == 0.0
    assert npl.play_probability("Day-To-Day", "Recalled from the G League.", None, d) == (0.5, "duda")


def test_play_probability_note_about_another_game():
    """Una nota de "Day-To-Day" que habla de otro día no dice nada del partido: cuenta como duda."""
    friday, sunday = date(2026, 12, 18), date(2026, 12, 20)
    note = "Davis (back) has been ruled out for Friday's game against the Knicks."
    assert npl.play_probability("Day-To-Day", note, None, sunday) == (0.5, "duda: nota de otro partido")
    assert npl.play_probability("Day-To-Day", note, None, friday) == (0.0, "fuera")
    assert npl.play_probability("Day-To-Day", "X is probable for Friday's game.", None, sunday)[0] == 0.5
    assert npl.play_probability("Day-To-Day", "X is questionable for Sunday's game.", None, sunday) == (0.5, "duda")
    assert npl.play_probability("Day-To-Day", "X won't play Sunday against Utah.", None, sunday)[0] == 0.0
    assert npl.play_probability("Day-To-Day", "X missed Friday's game and is doubtful for Sunday.", None,
                                sunday)[0] == 0.25
    assert npl.play_probability("Out", "Ruled out for Friday's game.", None, sunday) == (0.0, "fuera")


def _league(n_days: int = 40):
    """Dos equipos que juegan entre sí todos los días: en A juega una estrella (30 puntos en 35 minutos) y un
    suplente; en B, dos jugadores comunes. El último día la estrella no juega."""
    days = pd.date_range("2026-11-01", periods=n_days, freq="D")
    games, box = [], []
    for i, d in enumerate(days):
        gid = f"g{i}"
        games.append({"id": gid, "day": d, "season": 2027, "completed": True, "home_id": "A", "away_id": "B",
                      "home_score": 110, "away_score": 105})
        star_plays = i < n_days - 1
        lines = [("A", "star", 35 if star_plays else 0, 30 if star_plays else 0, 11, 20),
                 ("A", "bench", 25 if star_plays else 40, 8, 3, 8),
                 ("B", "b1", 30, 15, 6, 13), ("B", "b2", 30, 15, 6, 13)]
        for team, a, mins, pts, fgm, fga in lines:
            played = mins > 0
            box.append({"id": gid, "team_id": team, "athlete_id": a, "name": a.title(), "starter": 1, "min": mins,
                        "pts": pts, "fgm": fgm * played, "fga": fga * played, "ftm": 0, "fta": 0, "oreb": 0,
                        "dreb": 4 * played, "ast": 3 * played, "stl": 0, "blk": 0, "tov": 1 * played,
                        "pf": 2 * played, "pm": 0})
    return pd.DataFrame(games), pd.DataFrame(box)


def test_player_state_and_team_delta():
    games, box = _league()
    b = npl.prepare_box(box, games)
    last = games["day"].max()
    state = npl.player_state(b, last, 2027)
    assert state.value["star"] > 0 > state.value["bench"]  # el suplente rinde menos que un reemplazo
    assert state.role["star"] == pytest.approx(35) and state.team_of["star"] == "A"
    assert state.base[("A", "star")] == pytest.approx(35)
    full = npl.team_delta(state, "A", {"star": 1.0, "bench": 1.0})
    assert full.gs == pytest.approx(0, abs=1e-9)  # juega el de siempre: no cambia nada
    without = npl.team_delta(state, "A", {"bench": 1.0}, {"star": "fuera"})
    assert without.gs < 0
    out = without.out()
    assert [p.athlete_id for p in out] == ["star"] and out[0].note == "fuera"
    assert out[0].points == pytest.approx(state.params.margin_gs * state.value["star"] * -35)
    pred = nm.Prediction(112, 106, 6, 218, 0.66, nm.Params())
    adj = npl.adjust(pred, without, npl.TeamDelta(0.0, []))
    assert adj.margin < pred.margin and adj.margin == pytest.approx(adj.home_points - adj.away_points)
    assert adj.p_home < pred.p_home and adj.params.margin_sd == state.params.margin_sd
    # en la historia, el último día la estrella no jugó: el cambio de A sale negativo, el de B cero
    hist = npl.history_deltas(b, games, [2027]).set_index("id")
    assert hist.loc[f"g{len(games) - 1}", "home_gs"] == pytest.approx(without.gs)
    assert hist["away_gs"].abs().max() < 1e-9


def test_live_plays_roster_and_injuries():
    games, box = _league()
    b = npl.prepare_box(box, games)
    state = npl.player_state(b, games["day"].max() + pd.Timedelta(days=1), 2027)
    injuries = pd.DataFrame([{"team_id": "A", "athlete_id": "star", "name": "Star", "status": "Day-To-Day",
                              "comment": "Star is questionable for Saturday.", "return_date": None, "updated": None}])
    plays, notes = npl.live_plays(state, "A", {"star", "bench"}, injuries, date(2026, 12, 12))
    assert plays == {"star": 0.5, "bench": 1.0} and notes == {"star": "duda"}
    plays, notes = npl.live_plays(state, "A", {"bench"}, injuries.iloc[0:0], date(2026, 12, 12))
    assert plays == {"bench": 1.0} and notes["star"] == "ya no está en el equipo"
    plays, _ = npl.live_plays(state, "B", None, injuries, date(2026, 12, 12))
    assert plays == {"b1": 1.0, "b2": 1.0}


def test_with_deltas_keeps_base_columns():
    wf = pd.DataFrame({"id": ["1", "2"], "pred_margin": [4.0, -2.0], "pred_total": [220.0, 210.0],
                       "pred_home": [112.0, 104.0], "pred_away": [108.0, 106.0], "p_home": [0.6, 0.45]})
    deltas = pd.DataFrame({"id": ["1"], "home_gs": [-10.0], "away_gs": [0.0]})
    out = npl.with_deltas(wf, deltas).set_index("id")
    p = npl.PlayerParams()
    assert out.loc["1", "pred_margin"] == pytest.approx(4.0 - 10 * p.margin_gs)
    assert out.loc["1", "pred_total"] == pytest.approx(220.0 - 10 * p.total_gs)
    assert out.loc["1", "pred_home"] - out.loc["1", "pred_away"] == pytest.approx(out.loc["1", "pred_margin"])
    assert out.loc["1", "base_margin"] == 4.0 and out.loc["2", "pred_margin"] == -2.0
    assert out.loc["2", "p_home"] == 0.45 and np.isfinite(out.loc["1", "p_home"])
