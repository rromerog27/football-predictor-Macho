"""Pruebas sin red del comparador de cuotas (src/odds_compare.py)."""

import numpy as np
import pandas as pd
import pytest

from src import match_model as mm
from src import odds_compare as oc
from tests.test_market_anchor import _pending_fixture
from tests.test_modelo_prediccion import _fake_league


def test_shin_removes_the_margin_and_favours_the_favourite():
    odds = [1.25, 6.0, 11.0]  # ~7% de margen
    p = oc.shin_probs(odds)
    proportional = (1 / np.array(odds)) / (1 / np.array(odds)).sum()
    assert p.sum() == pytest.approx(1.0)
    assert p[0] > proportional[0] and p[2] < proportional[2]  # el margen pesa más en el tapado
    assert oc.shin_probs([2.0, 2.0]) == pytest.approx([0.5, 0.5])
    assert oc.shin_probs([2.1, 2.1]) == pytest.approx([0.5, 0.5])  # libro sin margen: solo normaliza


def test_fair_prices_from_a_matrix():
    m = mm.score_matrix(1.6, 1.1, -0.05)
    prices = {(p.group, p.label): p for p in oc.fair_prices(m, "Local FC", "Visita FC")}
    p1, px, p2 = mm.outcome_probs(m)
    assert prices[("Resultado", "Gana Local FC")].p_win == pytest.approx(p1)
    assert prices[("Doble oportunidad", "Local FC o empate (1X)")].p_win == pytest.approx(p1 + px)
    dnb = prices[("Empate no válido", "Local FC")]
    assert dnb.p_win == pytest.approx(p1) and dnb.p_push == pytest.approx(px) and dnb.p_lose == pytest.approx(p2)
    assert dnb.fair_odds == pytest.approx(1 + p2 / p1)  # con devolución, la cuota justa ignora el empate
    over = prices[("Total de goles", "Más de 2.5")].p_win
    assert over + prices[("Total de goles", "Menos de 2.5")].p_win == pytest.approx(1.0)


def test_evaluate_verdict_ev_and_stake():
    price = oc.FairPrice("Resultado", "Gana A", p_win=0.60, p_push=0.0)
    assert price.fair_odds == pytest.approx(1 / 0.60)
    assert price.min_odds == pytest.approx(1 / 0.58)
    good = oc.evaluate(price, 1.80)  # EV = 0.6·0.8 − 0.4 = +8%
    assert good.verdict == oc.VALUE and good.ev == pytest.approx(0.08)
    assert good.stake == pytest.approx(oc.KELLY_FRACTION * (0.8 * 0.58 - 0.42) / 0.8)
    fair = oc.evaluate(price, 1.65)  # EV −1%: entre la justa menos el 2% y la mínima
    assert fair.verdict == oc.FAIR and fair.stake == 0.0
    bad = oc.evaluate(price, 1.50)  # EV −10%
    assert bad.verdict == oc.NO_VALUE and bad.ev == pytest.approx(-0.10)
    assert oc.evaluate(price, 50.0).stake == oc.MAX_STAKE  # el tope por apuesta


@pytest.fixture(scope="module")
def trained():
    return mm.train_league(_fake_league())


def test_reference_uses_the_odds_with_shin(trained):
    fixture = _pending_fixture(trained, odds=[1.8, 3.6, 4.5], ou=[1.9, 1.9])
    pred = mm.predict_match(trained, fixture["home"], fixture["away"], fixture=fixture)
    matrix, from_odds = oc.reference_matrix(pred, fixture)
    assert from_odds
    np.testing.assert_allclose(mm.outcome_probs(matrix), oc.shin_probs([1.8, 3.6, 4.5]), atol=1e-6)


def test_reference_without_odds_is_the_model(trained):
    fixture = _pending_fixture(trained)
    pred = mm.predict_match(trained, fixture["home"], fixture["away"], fixture=fixture)
    matrix, from_odds = oc.reference_matrix(pred, fixture)
    assert not from_odds
    np.testing.assert_allclose(mm.outcome_probs(matrix), pred.p_final, atol=1e-6)
    assert oc.reference_matrix(pred, pd.Series(dtype=object))[1] is False
