"""Pruebas sin red de los grupos de liga del prior jerárquico (match_model.team_leagues) cuando una liga del
índice no tiene partidos en la ventana de 12 meses (la división inferior de la que ESPN dejó de publicar datos:
pasó con la Primera B de Colombia y tumbaba la página de los partidos del día)."""

import numpy as np
import pandas as pd

from src import match_model as mm
from tests.test_modelo_prediccion import _fake_league


def test_team_leagues_with_a_league_missing_from_the_window():
    h, a = np.array([0, 1, 2]), np.array([1, 2, 0])
    comp = np.zeros(3, int)  # en la ventana solo hay partidos de la competición 0
    groups = mm.team_leagues(h, a, comp, n_teams=4, league_ids=np.array([0, 1]))
    assert groups.tolist() == [0, 0, 0, 2]  # el equipo 3 no jugó en ninguna liga: grupo aparte


def test_prediction_when_the_lower_division_is_older_than_the_window():
    league = _fake_league()
    m = league.matches.copy()
    oldest = m["datetime"].min()
    old = m[m["played"] & (m["datetime"] < oldest + pd.Timedelta(days=60))].copy()
    old["competition"] = "eng.2"
    old["id"] = old["id"] + "-b"
    data = mm.build_league_data("eng.1", "Liga de prueba", pd.concat([m, old], ignore_index=True), league.sources,
                                "xG", league.training_since)
    assert data.index.competitions == ["eng.1", "eng.2"] and len(data.index.league_ids) == 2
    model = mm.train_league(data)
    pending = data.matches[~data.matches["played"]].iloc[0]
    pred = mm.predict_match(model, pending["home"], pending["away"])
    assert np.isclose(pred.p_final.sum(), 1.0)
