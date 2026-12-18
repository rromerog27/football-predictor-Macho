"""Comparador de cuotas: si la cuota de tu casa de apuestas paga más de lo que vale la apuesta.

La probabilidad justa de cada mercado sale de las cuotas de referencia del partido (DraftKings vía ESPN) sin el
margen de la casa, con el método de Shin: la casa carga más margen en los resultados poco probables, y repartirlo en
proporción (el método multiplicativo) sobreestima a los tapados y subestima a los favoritos. Los demás mercados
(doble oportunidad, goles, ambos anotan...) salen de la matriz de marcadores del pronóstico, reescalada a ese 1X2.

El modelo propio no entra cuando hay cuotas: en partidos ya jugados el mercado acierta más (ver README) y apostar
donde el modelo ve "valor" perdió plata. Solo se usa en los partidos sin cuotas de referencia, avisándolo.

Una cuota "Con valor" paga al menos la cuota mínima: la justa con la probabilidad recortada `CUSHION` puntos, por
si la referencia también se equivoca. El monto sugerido es una fracción de Kelly con esa probabilidad recortada.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import brentq

from src import match_model as mm

CUSHION = 0.02  # puntos de probabilidad que se le restan a la referencia para exigir margen
FAIR_BAND = 0.02  # hasta 2% de pérdida esperada: "precio justo" (no gana, pero casi no pierde)
KELLY_FRACTION = 0.25  # un cuarto de Kelly: la probabilidad justa también tiene error
MAX_STAKE = 0.05  # tope por apuesta, como fracción del bank

VALUE, FAIR, NO_VALUE = "Con valor", "Precio justo", "Sin valor"


def shin_probs(odds) -> np.ndarray:
    """Probabilidades sin margen de un mercado completo (cuotas decimales de todos sus resultados) por el método de
    Shin. Un libro sin margen (suma de inversas ≤ 1) solo se normaliza."""
    pi = 1 / np.asarray(odds, dtype=float)
    book = float(pi.sum())
    if book <= 1:
        return pi / book

    def probs(z: float) -> np.ndarray:
        return (np.sqrt(z * z + 4 * (1 - z) * pi * pi / book) - z) / (2 * (1 - z))

    z = brentq(lambda z: probs(z).sum() - 1, 0.0, 0.999999)
    p = probs(z)
    return p / p.sum()


Mask = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class MarketDef:
    group: str
    label: str  # con {home} / {away}
    win: Mask  # marcadores (i goles local, j visitante) en los que la apuesta gana
    push: Mask | None = None  # en los que se devuelve el dinero


MARKETS: tuple[MarketDef, ...] = (
    MarketDef("Resultado", "Gana {home}", lambda i, j: i > j),
    MarketDef("Resultado", "Empate", lambda i, j: i == j),
    MarketDef("Resultado", "Gana {away}", lambda i, j: i < j),
    MarketDef("Doble oportunidad", "{home} o empate (1X)", lambda i, j: i >= j),
    MarketDef("Doble oportunidad", "Empate o {away} (X2)", lambda i, j: i <= j),
    MarketDef("Doble oportunidad", "{home} o {away} (12)", lambda i, j: i != j),
    MarketDef("Empate no válido", "{home}", lambda i, j: i > j, lambda i, j: i == j),
    MarketDef("Empate no válido", "{away}", lambda i, j: i < j, lambda i, j: i == j),
    MarketDef("Total de goles", "Más de 1.5", lambda i, j: i + j > 1),
    MarketDef("Total de goles", "Menos de 1.5", lambda i, j: i + j < 2),
    MarketDef("Total de goles", "Más de 2.5", lambda i, j: i + j > 2),
    MarketDef("Total de goles", "Menos de 2.5", lambda i, j: i + j < 3),
    MarketDef("Total de goles", "Más de 3.5", lambda i, j: i + j > 3),
    MarketDef("Total de goles", "Menos de 3.5", lambda i, j: i + j < 4),
    MarketDef("Ambos anotan", "Sí", lambda i, j: (i > 0) & (j > 0)),
    MarketDef("Ambos anotan", "No", lambda i, j: (i == 0) | (j == 0)),
    MarketDef("Goles de un equipo", "{home} anota", lambda i, j: i > 0),
    MarketDef("Goles de un equipo", "{home}: 2 o más goles", lambda i, j: i > 1),
    MarketDef("Goles de un equipo", "{away} anota", lambda i, j: j > 0),
    MarketDef("Goles de un equipo", "{away}: 2 o más goles", lambda i, j: j > 1),
)


@dataclass(frozen=True)
class FairPrice:
    group: str
    label: str
    p_win: float
    p_push: float

    @property
    def p_lose(self) -> float:
        return max(0.0, 1.0 - self.p_win - self.p_push)

    @property
    def fair_odds(self) -> float:
        """La cuota con valor esperado 0 (con devolución, la que equilibra lo que se gana y lo que se pierde)."""
        return 1 + self.p_lose / self.p_win if self.p_win > 0 else float("inf")

    @property
    def min_odds(self) -> float:
        """La cuota con valor esperado 0 aunque la probabilidad real sea `CUSHION` puntos menor."""
        pw = self.p_win - CUSHION
        return 1 + (self.p_lose + CUSHION) / pw if pw > 0 else float("inf")


def fair_prices(matrix: np.ndarray, home: str, away: str) -> list[FairPrice]:
    """Probabilidad (gana / se devuelve) de cada mercado de `MARKETS` según una matriz de marcadores."""
    m = np.asarray(matrix, dtype=float)
    m = m / m.sum()
    i, j = np.indices(m.shape)
    out = []
    for d in MARKETS:
        p_push = float(m[d.push(i, j)].sum()) if d.push else 0.0
        out.append(FairPrice(d.group, d.label.format(home=home, away=away), float(m[d.win(i, j)].sum()), p_push))
    return out


@dataclass(frozen=True)
class Evaluation:
    odds: float
    ev: float  # ganancia esperada por unidad apostada
    stake: float  # fracción del bank sugerida (0 si no conviene)
    verdict: str  # VALUE, FAIR o NO_VALUE


def evaluate(price: FairPrice, odds: float) -> Evaluation:
    """La cuota `odds` de tu casa contra el precio justo: valor esperado, veredicto y fracción de Kelly sugerida."""
    b = odds - 1
    ev = price.p_win * b - price.p_lose
    if odds >= price.min_odds:
        verdict = VALUE
    elif ev >= -FAIR_BAND:
        verdict = FAIR
    else:
        verdict = NO_VALUE
    stake = 0.0
    if verdict == VALUE and b > 0:
        pw, pl = price.p_win - CUSHION, price.p_lose + CUSHION
        stake = min(MAX_STAKE, max(0.0, (b * pw - pl) / b) * KELLY_FRACTION)
    return Evaluation(float(odds), float(ev), float(stake), verdict)


def reference_matrix(pred: mm.MatchPrediction, fixture) -> tuple[np.ndarray, bool]:
    """La matriz de marcadores de referencia y si sale de las cuotas de la casa (True) o del modelo propio (False).

    Con cuotas, el 1X2 es el de la casa sin margen por Shin y los goles los que implican sus cuotas (la matriz del
    pronóstico, reescalada a ese 1X2)."""
    matrix = pred.matrix if pred.matrix is not None else mm.reweight_matrix(
        mm.score_matrix(pred.lam_home, pred.lam_away, pred.trained.rho), pred.p_final)
    odds = np.array([fixture.get("odds_h"), fixture.get("odds_d"), fixture.get("odds_a")], dtype=float) \
        if fixture is not None else np.full(3, np.nan)
    if pred.anchored and np.isfinite(odds).all() and (odds > 1).all():
        return mm.reweight_matrix(matrix, shin_probs(odds)), True
    return matrix, False
