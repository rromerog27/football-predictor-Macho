"""Pruebas de la fuente de la NBA (lectura de ESPN) y del modelo de equipos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import nba_model as nm
from src import nba_source as ns


def _event(event_id="1", season_type=2, home=("11", "IND"), away=("22", "POR"), completed=True,
           scores=("100", "108"), odds=None):
    def comp(team, home_away, score):
        return {"homeAway": home_away, "score": score,
                "team": {"id": team[0], "abbreviation": team[1], "displayName": f"Team {team[1]}"},
                "statistics": [{"name": "fieldGoalsAttempted", "displayValue": "2400" if not completed else "84"}]}
    return {"id": event_id, "date": "2026-12-18T00:00Z", "season": {"year": 2027, "type": season_type},
            "status": {"type": {"name": "STATUS_FINAL" if completed else "STATUS_SCHEDULED", "completed": completed}},
            "competitions": [{"neutralSite": False, "odds": [odds] if odds else [],
                              "competitors": [comp(home, "home", scores[0]), comp(away, "away", scores[1])]}]}


ODDS = {
    "moneyline": {"home": {"close": {"odds": "+108"}, "open": {"odds": "-106"}},
                  "away": {"close": {"odds": "-127"}, "open": {"odds": "-112"}}},
    "pointSpread": {"home": {"close": {"line": "+1.5", "odds": "-106"}, "open": {"line": "+2.5", "odds": "-110"}},
                    "away": {"close": {"line": "-1.5", "odds": "-114"}, "open": {"line": "-2.5", "odds": "-110"}}},
    "total": {"over": {"close": {"line": "o227.5", "odds": "-108"}, "open": {"line": "o225.5", "odds": "-111"}},
              "under": {"close": {"line": "u227.5", "odds": "-112"}, "open": {"line": "u225.5", "odds": "-109"}}},
}


def test_parse_odds_reads_close_and_open_lines():
    o = ns.parse_odds(ODDS)
    assert o["ml_home"] == pytest.approx(2.08) and o["ml_away"] == pytest.approx(1 + 100 / 127)
    assert o["spread_home"] == 1.5 and o["spread_open"] == 2.5
    assert o["total"] == 227.5 and o["total_open"] == 225.5
    assert o["over_odds"] == pytest.approx(1 + 100 / 108)
    assert ns.parse_odds(None) is None and ns.parse_odds({}) is None


def test_parse_odds_old_format_signs_the_spread_by_favorite():
    o = ns.parse_odds({"spread": 6.5, "overUnder": 215.5, "homeTeamOdds": {"favorite": True, "moneyLine": -250},
                       "awayTeamOdds": {"favorite": False, "moneyLine": 200}})
    assert o["spread_home"] == -6.5 and o["total"] == 215.5
    assert o["ml_home"] == pytest.approx(1.4) and o["ml_away"] == pytest.approx(3.0)


def test_trim_event_filters_and_hides_season_stats_before_the_game():
    assert ns.trim_event(_event(season_type=1)) is None  # pretemporada
    assert ns.trim_event(_event(home=("31", "EAST"))) is None  # partido de las estrellas
    done = ns.trim_event(_event(odds=ODDS))
    assert done["home"]["score"] == 100 and done["home"]["fga"] == 84 and done["type"] == "Regular"
    assert done["odds"]["spread_home"] == 1.5
    upcoming = ns.trim_event(_event(completed=False, scores=("0", "0")))
    assert upcoming["home"]["score"] is None and upcoming["home"]["fga"] is None  # 2400 era el total de la temporada


def test_season_helpers():
    from datetime import date
    assert ns.season_of(date(2026, 12, 18)) == 2027 and ns.season_of(date(2026, 5, 1)) == 2026
    assert ns.season_label(2027) == "2026-27"


def _synthetic(n_days=120, seed=0, home_adv=3.0):
    """Liga de 6 equipos con fuerzas conocidas: cada día juegan 3 partidos."""
    rng = np.random.default_rng(seed)
    strength = {"1": 6, "2": 3, "3": 0, "4": 0, "5": -3, "6": -6}
    rows, start = [], pd.Timestamp("2026-10-20 23:00", tz="UTC")
    teams = list(strength)
    for d in range(n_days):
        if d % 3 == 2:
            continue  # un día de descanso cada tres: hay partidos con y sin noche seguida
        order = rng.permutation(teams)
        for k in range(3):
            h, a = order[2 * k], order[2 * k + 1]
            margin = strength[h] - strength[a] + home_adv + rng.normal(0, 8)
            total = 225 + rng.normal(0, 12)
            rows.append({"id": f"{d}-{k}", "date": start + pd.Timedelta(days=d), "status": "STATUS_FINAL",
                         "completed": True, "season": 2027, "type": "Regular", "neutral": False,
                         "home_id": h, "away_id": a, "home_abbr": h, "away_abbr": a,
                         "home_score": round((total + margin) / 2), "away_score": round((total - margin) / 2)})
    return pd.DataFrame(rows)


def test_add_rest_marks_back_to_backs():
    g = pd.DataFrame({"id": ["a", "b", "c"], "home_id": ["1", "1", "2"], "away_id": ["2", "3", "1"],
                      "date": pd.to_datetime(["2026-12-01 00:00", "2026-12-02 00:30", "2026-12-05 01:00"], utc=True)})
    r = nm.add_rest(g).set_index("id")
    # 00:00 UTC es la noche anterior en la hora del este: los dos primeros son noches seguidas para el 1
    assert r.loc["b", "home_b2b"] == 1 and r.loc["b", "home_rest"] == 1
    assert np.isnan(r.loc["a", "home_rest"]) and r.loc["c", "away_rest"] == 3 and r.loc["c", "away_b2b"] == 0


def test_fit_recovers_strength_order_and_home_advantage():
    g = nm.add_rest(_synthetic())
    r = nm.fit(g, g["day"].max() + pd.Timedelta(days=1), 2027, nm.Params(half_life_days=1000))
    order = sorted(r.attack, key=r.net, reverse=True)
    assert order[0] == "1" and order[-1] == "6"
    assert r.net("1") - r.net("6") == pytest.approx(12, abs=3)
    assert r.home == pytest.approx(3, abs=1.5)
    p = nm.predict(r, "1", "6")
    assert p.p_home > 0.75 and p.margin == pytest.approx(p.home_points - p.away_points)
    assert p.p_cover(-p.margin) == pytest.approx(0.5) and p.p_over(p.total) == pytest.approx(0.5)
    neutral = nm.predict(r, "3", "4", neutral=True)
    assert abs(neutral.margin) < 2.5


def test_walk_forward_uses_only_earlier_days():
    g = nm.add_rest(_synthetic(n_days=60))
    base = nm.walk_forward(g, [2027]).set_index("id")
    last_day = g["day"].max()
    changed = g.copy()
    on_last = changed["day"] == last_day
    changed.loc[on_last, "home_score"] = 200  # resultados absurdos el último día
    after = nm.walk_forward(changed, [2027]).set_index("id")
    ids = g.loc[on_last, "id"]
    assert np.allclose(base.loc[ids, "pred_margin"], after.loc[ids, "pred_margin"])


def test_market_probability_and_evaluation():
    assert nm.market_p_home(1.5, 2.8) == pytest.approx(1 - nm.market_p_home(2.8, 1.5))
    assert nm.market_p_home(None, 2.0) is None and nm.market_p_home(1.0, 2.0) is None
    wf = pd.DataFrame({"home_score": [110, 100, 120], "away_score": [100, 105, 100],
                       "pred_margin": [4.0, -2.0, 8.0], "pred_total": [215.0, 200.0, 222.0], "p_home": [0.6, 0.45, 0.7],
                       "spread_home": [-5.5, 1.5, -6.5], "total": [212.5, 207.5, 220.5],
                       "ml_home": [1.5, 2.2, 1.4], "ml_away": [2.7, 1.7, 3.0], "total_open": [210.0, 206.0, 221.0]})
    e = nm.evaluate(wf)
    assert e["n"] == 3 and e["winner_model"] == 1.0
    # totales con la apertura: se separa 3+ en el 1 (más, salió 210 = push → no cuenta) y el 2 (menos, salió 205 → acierta)
    assert (e["total_open_hits"], e["total_open_bets"]) == (1, 1)
    assert e["margin_rmse_market"] == pytest.approx(np.sqrt(((10 - 5.5) ** 2 + (-5 + 1.5) ** 2 + (20 - 6.5) ** 2) / 3))


def test_total_pick_status_and_result():
    assert nm.total_pick(224.0, 222.5, 223.0) is None  # se separa menos de TOTAL_EDGE
    assert nm.total_pick(230.0, np.nan, 223.0) is None
    over = nm.total_pick(228.0, 222.5, 224.5)
    assert over.side == 1 and over.label == "Más" and over.text() == "Más de 222.5"
    assert over.edge == pytest.approx(5.5) and over.move == pytest.approx(2.0) and over.status == "a favor"
    assert (over.result(230), over.result(222.5), over.result(220)) == (1, 0, -1)
    under = nm.total_pick(210.0, 215.5, 216.5)
    assert under.side == -1 and under.move == pytest.approx(-1.0) and under.status == "en contra"
    assert under.result(210) == 1 and under.result(220) == -1
    assert nm.total_pick(210.0, 215.5, 215.5).status == "quieta"
    assert nm.total_pick(219.0, 215.5, 215.25).status == "quieta"  # menos de medio punto en contra
    assert nm.total_pick(219.0, 215.5, 215.0).status == "en contra"


def test_winner_pick_tiers():
    assert nm.winner_pick(None, 0.9) is None
    assert nm.winner_pick(0.7, 0.4) is None  # no coinciden en el favorito
    assert nm.winner_pick(0.6, 0.8) is None  # lo menos de los dos queda por debajo de 65%
    home = nm.winner_pick(0.9, 0.8)
    assert home.home and home.p == pytest.approx(0.8) and home.tier == "Intermedio"
    assert home.fair_odds == pytest.approx(1.25)
    away = nm.winner_pick(0.1, 0.12)
    assert not away.home and away.p == pytest.approx(0.88) and away.tier == "Fijo"
    assert nm.winner_pick(0.3, 0.32).tier == "Arriesgado"


def test_pick_history_and_summary():
    day = pd.Timestamp("2026-12-01")
    wf = pd.DataFrame({
        "id": ["1", "2", "3"], "date": pd.to_datetime(["2026-12-02T00:00Z"] * 3), "day": [day] * 3,
        "season": [2027] * 3, "completed": [True] * 3, "home_abbr": ["BOS", "LAL", "NY"],
        "away_abbr": ["UTAH", "GS", "MIA"], "home_score": [120, 100, 110], "away_score": [100, 105, 108],
        "pred_total": [226.0, 200.0, 218.0], "total_open": [221.0, 208.0, 218.5], "total": [223.0, 209.0, 218.5],
        "ml_home": [1.15, 2.0, 1.9], "ml_away": [6.0, 1.85, 1.95], "p_home": [0.9, 0.5, 0.5],
    })
    hist = nm.pick_history(wf)
    totals = hist[hist["kind"] == "Total"].set_index("id")
    # 1: más de 221 con la línea a favor, salió 220 → perdió; 2: menos de 208 con la línea en contra, salió 205 → ganó
    assert totals.loc["1", "status"] == "a favor" and totals.loc["1", "result"] == -1
    assert totals.loc["2", "status"] == "en contra" and totals.loc["2", "result"] == 1
    assert "3" not in totals.index
    win = hist[hist["kind"] != "Total"]
    assert list(win["id"]) == ["1"] and win["text"].iloc[0] == "Gana BOS" and win["result"].iloc[0] == 1
    s = nm.pick_summary(hist).set_index(["kind", "status"])
    assert s.loc[("Total", "a favor"), "hits"] == 0 and s.loc[("Total", "en contra"), "rate"] == 1.0
    tier = win["kind"].iloc[0]
    assert s.loc[(tier, ""), "roi"] == pytest.approx(0.15)
    assert nm.pick_summary(hist.iloc[0:0]).empty
