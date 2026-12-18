"""Modelo de equipos de la NBA: ataque y defensa por puntos, con localía y cansancio.

Cada partido aporta dos filas (los puntos de cada equipo):

    puntos = media + ataque[equipo] + defensa[rival] + localía/2 · (±1) + cansancio

`ataque` es cuántos puntos más que la media anota el equipo y `defensa` cuántos más que la
media permite. Se ajusta por mínimos cuadrados ponderados con penalización (ridge) hacia 0,
dándole más peso a lo reciente (vida media en días) y menos a temporadas anteriores (los
planteles cambian). El cansancio son dos coeficientes comunes: jugar la segunda noche
seguida (back-to-back) y que el rival la juegue.

De los puntos esperados salen la diferencia (local − visitante) y el total; con una
distribución normal de desviación `margin_sd` / `total_sd` (medidas en partidos fuera de la
muestra) salen la probabilidad de ganar, de cubrir un spread y del más/menos de un total.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.match_model import devig

US_TZ = "America/New_York"  # los días de la NBA se cuentan en hora del este (un partido a las 19:00 ET es 00:00 UTC)


# Elegidos en 2024-25 (1.321 partidos pronosticados día a día, con 2023-24 como historia): una grilla de
# vida media 30-120 días × peso de la temporada anterior 0.3-0.8 × ridge 1-10. Las diferencias entre
# combinaciones son chicas (error de la diferencia de puntos 14.20-14.25); las desviaciones son el error
# de esos pronósticos.
@dataclass(frozen=True)
class Params:
    half_life_days: float = 60.0      # peso 1/2 para un partido de hace tantos días
    prev_season_weight: float = 0.8   # factor extra por cada temporada hacia atrás
    ridge: float = 4.0                # penalización de ataque y defensa (en "partidos de peso 1")
    window_days: int = 540            # partidos más viejos no entran (pesan casi nada)
    margin_sd: float = 14.2           # desviación de la diferencia real alrededor de la esperada
    total_sd: float = 18.4            # ídem para el total


# Totales: cuando el modelo se separa 3 puntos o más de la línea de apertura de DraftKings, el lado que
# indica salió 54.0% en 2025-26 (494 partidos) y 52.8% en 2026-27 hasta el 17/12 (193). A cuota −110 hace
# falta 52.4% para no perder: diferencia chica, dentro de lo que da la suerte. Ver README.
TOTAL_EDGE = 3.0


@dataclass
class Ratings:
    """Ajuste a una fecha: media, ataque/defensa por equipo y coeficientes comunes."""
    as_of: pd.Timestamp
    mean: float
    home: float                       # ventaja de local en la diferencia de puntos
    b2b: float                        # puntos propios al jugar la segunda noche seguida
    opp_b2b: float                    # puntos propios cuando el rival juega su segunda noche seguida
    attack: dict[str, float]
    defense: dict[str, float]
    games: dict[str, int] = field(default_factory=dict)  # partidos de cada equipo en la ventana
    params: Params = field(default_factory=Params)

    def net(self, team: str) -> float:
        """Diferencia neta por partido contra un rival medio en campo neutral."""
        return self.attack.get(team, 0.0) - self.defense.get(team, 0.0)


@dataclass
class Prediction:
    home_points: float
    away_points: float
    margin: float                     # local − visitante
    total: float
    p_home: float                     # probabilidad de que gane el local (con prórroga: no hay empate)
    params: Params

    @property
    def p_away(self) -> float:
        return 1 - self.p_home

    def p_cover(self, spread_home: float) -> float:
        """Probabilidad de que el local cubra su spread (−4.5 = tiene que ganar por 5 o más). Con una
        línea entera, el empate exacto (push, se devuelve la apuesta) queda repartido entre los dos lados."""
        return float(norm.cdf((self.margin + spread_home) / self.params.margin_sd))

    def p_over(self, line: float) -> float:
        return float(1 - norm.cdf((line - self.total) / self.params.total_sd))


def us_day(ts: pd.Series) -> pd.Series:
    """Fecha del partido en la hora del este de EE. UU. (como en el calendario de la NBA)."""
    return ts.dt.tz_convert(US_TZ).dt.normalize().dt.tz_localize(None)


def add_rest(games: pd.DataFrame) -> pd.DataFrame:
    """Días desde el partido anterior de cada equipo (`home_rest`, `away_rest`; NaN en su primer
    partido de la tabla) y si es su segunda noche seguida (`home_b2b`, `away_b2b`). Se calculan con
    todos los partidos de la tabla, jugados y por jugar."""
    g = games.copy()
    g["day"] = us_day(g["date"])
    long = pd.concat([g[["id", "day", "home_id"]].rename(columns={"home_id": "team"}).assign(side="home"),
                      g[["id", "day", "away_id"]].rename(columns={"away_id": "team"}).assign(side="away")])
    long = long.sort_values(["team", "day", "id"])
    long["rest"] = long.groupby("team")["day"].diff().dt.days
    rest = long.pivot(index="id", columns="side", values="rest")
    g["home_rest"] = g["id"].map(rest["home"])
    g["away_rest"] = g["id"].map(rest["away"])
    g["home_b2b"] = (g["home_rest"] == 1).astype(float)
    g["away_b2b"] = (g["away_rest"] == 1).astype(float)
    return g


def _weights(history: pd.DataFrame, as_of: pd.Timestamp, season: int, params: Params) -> np.ndarray:
    age = (as_of - history["day"]).dt.days.to_numpy(dtype=float)
    w = 0.5 ** (age / params.half_life_days)
    w *= params.prev_season_weight ** np.clip(season - history["season"].to_numpy(), 0, None)
    return w


def fit(games: pd.DataFrame, as_of: pd.Timestamp, season: int, params: Params = Params()) -> Ratings:
    """Ajusta los ratings con los partidos jugados antes del día `as_of` (fecha del este, sin hora)
    de la tabla de `add_rest`. `season` es la temporada que se va a pronosticar."""
    done = games[games["completed"] & (games["day"] < as_of)
                 & (games["day"] >= as_of - pd.Timedelta(days=params.window_days))]
    teams = sorted(set(done["home_id"]) | set(done["away_id"]))
    if len(done) < 30 or len(teams) < 2:
        raise ValueError("Pocos partidos para ajustar el modelo.")
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(done), len(teams)
    w = _weights(done, as_of, season, params)
    neutral = done["neutral"].to_numpy(dtype=float)
    # columnas: media, localía, b2b propio, b2b del rival, ataque (k), defensa (k)
    X = np.zeros((2 * n, 4 + 2 * k))
    y = np.concatenate([done["home_score"].to_numpy(dtype=float), done["away_score"].to_numpy(dtype=float)])
    hi = done["home_id"].map(idx).to_numpy()
    ai = done["away_id"].map(idx).to_numpy()
    rows_h, rows_a = np.arange(n), n + np.arange(n)
    X[:, 0] = 1
    X[rows_h, 1] = 0.5 * (1 - neutral)
    X[rows_a, 1] = -0.5 * (1 - neutral)
    X[rows_h, 2] = done["home_b2b"].to_numpy()
    X[rows_a, 2] = done["away_b2b"].to_numpy()
    X[rows_h, 3] = done["away_b2b"].to_numpy()
    X[rows_a, 3] = done["home_b2b"].to_numpy()
    X[rows_h, 4 + hi] = 1
    X[rows_a, 4 + ai] = 1
    X[rows_h, 4 + k + ai] = 1
    X[rows_a, 4 + k + hi] = 1
    W = np.concatenate([w, w])
    XtW = X.T * W
    A = XtW @ X
    A[4:, 4:] += params.ridge * np.eye(2 * k)
    A[2:4, 2:4] += np.eye(2)  # cansancio: un partido de peso 1 hacia 0 (evita una matriz singular si casi no hay)
    beta = np.linalg.solve(A, XtW @ y)
    counts = pd.concat([done["home_id"], done["away_id"]]).value_counts().to_dict()
    return Ratings(as_of=as_of, mean=float(beta[0]), home=float(beta[1]), b2b=float(beta[2]), opp_b2b=float(beta[3]),
                   attack={t: float(beta[4 + i]) for t, i in idx.items()},
                   defense={t: float(beta[4 + k + i]) for t, i in idx.items()},
                   games={t: int(counts.get(t, 0)) for t in teams}, params=params)


def predict(r: Ratings, home: str, away: str, neutral: bool = False, home_b2b: bool = False,
            away_b2b: bool = False) -> Prediction:
    h = 0.0 if neutral else r.home / 2
    home_pts = r.mean + r.attack.get(home, 0.0) + r.defense.get(away, 0.0) + h + r.b2b * home_b2b + r.opp_b2b * away_b2b
    away_pts = r.mean + r.attack.get(away, 0.0) + r.defense.get(home, 0.0) - h + r.b2b * away_b2b + r.opp_b2b * home_b2b
    margin = home_pts - away_pts
    return Prediction(home_points=home_pts, away_points=away_pts, margin=margin, total=home_pts + away_pts,
                      p_home=float(norm.cdf(margin / r.params.margin_sd)), params=r.params)


def walk_forward(games: pd.DataFrame, seasons: list[int], params: Params = Params()) -> pd.DataFrame:
    """Pronóstico de cada partido jugado de esas temporadas con un ajuste hecho solo con los días
    anteriores (se reajusta una vez por día de partidos). Devuelve una fila por partido con
    `pred_margin`, `pred_total` y `p_home`; los partidos sin historia suficiente se saltan."""
    g = games if "day" in games else add_rest(games)
    target = g[g["completed"] & g["season"].isin(seasons)]
    out = []
    for day, block in target.groupby("day"):
        season = int(block["season"].iloc[0])
        try:
            r = fit(g, day, season, params)
        except ValueError:
            continue
        for row in block.itertuples():
            p = predict(r, row.home_id, row.away_id, bool(row.neutral), bool(row.home_b2b), bool(row.away_b2b))
            out.append({"id": row.id, "pred_home": p.home_points, "pred_away": p.away_points,
                        "pred_margin": p.margin, "pred_total": p.total, "p_home": p.p_home})
    preds = pd.DataFrame(out)
    return target.merge(preds, on="id")


def market_p_home(ml_home: float | None, ml_away: float | None) -> float | None:
    """Probabilidad de que gane el local según las cuotas de ganador, sin el margen de la casa
    (método de potencia, como en el fútbol). None si falta alguna cuota."""
    try:
        odds = np.array([float(ml_home), float(ml_away)])
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(odds)) or np.any(odds <= 1):
        return None
    return float(devig(odds)[0])


def _side_hits(edge: pd.Series, result: pd.Series) -> tuple[int, int]:
    """(aciertos, apuestas) de apostar al lado que indica `edge` (>0: local / más) contra `result`
    (>0: ganó ese lado); los empates exactos con la línea (push) no cuentan."""
    keep = result != 0
    return int(((edge[keep] > 0) == (result[keep] > 0)).sum()), int(keep.sum())


# ---------------------------------------------------------------------------
# Picks
# ---------------------------------------------------------------------------

# Un total se mueve de a medio punto. Medido en 2025-26 | 2026-27 (apostando a la línea de apertura, cuota −110),
# los totales con el modelo a 3+ puntos de la apertura según hacia dónde se movió la línea hasta el cierre:
#   hacia el modelo  165/265 (62.3%) | 64/105 (61.0%)
#   no se movió       26/59  (44.1%) |  8/20  (40.0%)
#   contra el modelo  76/170 (44.7%) | 30/68  (44.1%)
# El modelo solo ganó cuando el mercado terminó dándole la razón; a la línea de cierre no gana (~50%).
MOVE_MIN = 0.5


@dataclass(frozen=True)
class TotalPick:
    side: int                         # +1 más, −1 menos
    model: float                      # total del modelo
    line_open: float                  # línea de apertura de la casa
    line_now: float                   # línea actual (o de cierre, en un partido jugado)

    @property
    def edge(self) -> float:
        """Puntos que el modelo se separa de la apertura, hacia su lado (siempre ≥ TOTAL_EDGE)."""
        return (self.model - self.line_open) * self.side

    @property
    def move(self) -> float:
        """Cuánto se movió la línea desde la apertura hacia el lado del modelo (negativo: en contra)."""
        return (self.line_now - self.line_open) * self.side

    @property
    def status(self) -> str:
        """"a favor": la línea ya se movió hacia el modelo (es el pick); "quieta": todavía no; "en contra"."""
        if self.move >= MOVE_MIN:
            return "a favor"
        return "en contra" if self.move <= -MOVE_MIN else "quieta"

    @property
    def label(self) -> str:
        return "Más" if self.side > 0 else "Menos"

    def text(self, line: float | None = None) -> str:
        return f"{self.label} de {self.line_open if line is None else line:.1f}"

    def result(self, points: float) -> int:
        """+1 ganó, −1 perdió, 0 push, apostando a la línea de apertura."""
        return int(np.sign((points - self.line_open) * self.side))


def total_pick(pred_total: float, total_open: float, total_now: float) -> TotalPick | None:
    """Pick de total cuando el modelo se separa `TOTAL_EDGE` puntos o más de la apertura (None si no)."""
    vals = np.array([pred_total, total_open, total_now], dtype=float)
    if not np.all(np.isfinite(vals)) or abs(vals[0] - vals[1]) < TOTAL_EDGE:
        return None
    return TotalPick(side=1 if vals[0] > vals[1] else -1, model=float(vals[0]), line_open=float(vals[1]),
                     line_now=float(vals[2]))


# Ganador: favorito en el que coinciden la casa (sin margen) y el modelo, con la probabilidad más baja de las dos.
# En 2025-26 | 2026-27 los aciertos siguen a la probabilidad, pero a la cuota de cierre no dejan ganancia: sirven
# para armar parlays, no como apuesta de valor.
WINNER_TIERS = (("Fijo", 0.85), ("Intermedio", 0.75), ("Arriesgado", 0.65))
TIER_NAMES = tuple(name for name, _ in WINNER_TIERS)


@dataclass(frozen=True)
class WinnerPick:
    home: bool                        # el favorito es el local
    p: float                          # lo menos entre la casa y el modelo
    p_market: float
    p_model: float
    tier: str

    @property
    def fair_odds(self) -> float:
        return 1 / self.p


def winner_pick(p_market_home: float | None, p_model_home: float) -> WinnerPick | None:
    """Pick de ganador si la casa y el modelo ven al mismo favorito con 65% o más (None si no)."""
    if p_market_home is None or not np.isfinite(p_market_home) or not np.isfinite(p_model_home):
        return None
    if (p_market_home >= 0.5) != (p_model_home >= 0.5):
        return None
    home = p_market_home >= 0.5
    pm, pp = (p_market_home, p_model_home) if home else (1 - p_market_home, 1 - p_model_home)
    p = min(pm, pp)
    tier = next((name for name, low in WINNER_TIERS if p >= low), None)
    if tier is None:
        return None
    return WinnerPick(home=home, p=float(p), p_market=float(pm), p_model=float(pp), tier=tier)


def pick_history(wf: pd.DataFrame) -> pd.DataFrame:
    """Picks que habrían salido en los partidos jugados de `walk_forward` con cuotas: una fila por pick con
    `kind` ("Total" o el nivel del ganador), `text`, `status` (solo totales), `p` (solo ganador), `odds` (cuota de
    cierre del ganador) y `result` (+1 ganó, −1 perdió, 0 push). Los totales se cuentan a la línea de apertura y
    el estado sale de la línea de cierre."""
    rows = []
    w = wf[wf["completed"]]
    for g in w.itertuples():
        points = g.home_score + g.away_score
        pk = total_pick(g.pred_total, getattr(g, "total_open", np.nan), getattr(g, "total", np.nan))
        base = {"id": g.id, "date": g.date, "day": g.day, "season": g.season, "home_abbr": g.home_abbr,
                "away_abbr": g.away_abbr, "home_score": g.home_score, "away_score": g.away_score}
        if pk is not None:
            rows.append(base | {"kind": "Total", "text": pk.text(), "status": pk.status, "edge": pk.edge,
                                "p": np.nan, "odds": np.nan, "result": pk.result(points)})
        wp = winner_pick(market_p_home(getattr(g, "ml_home", None), getattr(g, "ml_away", None)), g.p_home)
        if wp is not None:
            home_won = g.home_score > g.away_score
            odds = g.ml_home if wp.home else g.ml_away
            rows.append(base | {"kind": wp.tier, "text": f"Gana {g.home_abbr if wp.home else g.away_abbr}",
                                "status": "", "edge": np.nan, "p": wp.p, "odds": float(odds),
                                "result": 1 if home_won == wp.home else -1})
    cols = ["id", "date", "day", "season", "home_abbr", "away_abbr", "home_score", "away_score", "kind", "text",
            "status", "edge", "p", "odds", "result"]
    return pd.DataFrame(rows, columns=cols)


def pick_summary(hist: pd.DataFrame) -> pd.DataFrame:
    """Récord por temporada y tipo de pick (totales separados por estado de la línea): `hits`, `n` (sin push),
    `rate`, `mean_p` (ganador) y `roi` (ganador a cuota de cierre; totales a −110)."""
    if hist.empty:
        return pd.DataFrame(columns=["season", "kind", "status", "hits", "n", "rate", "mean_p", "roi"])
    h = hist[hist["result"] != 0].copy()
    h["won"] = h["result"] > 0
    odds = np.where(h["kind"] == "Total", 1 + 100 / 110, h["odds"])
    h["profit"] = np.where(h["won"], odds - 1, -1.0)
    out = (h.groupby(["season", "kind", "status"], sort=False)
           .agg(hits=("won", "sum"), n=("won", "size"), mean_p=("p", "mean"), profit=("profit", "sum"))
           .reset_index())
    out["rate"] = out["hits"] / out["n"]
    out["roi"] = out["profit"] / out["n"]
    order = {k: i for i, k in enumerate(("Total", *TIER_NAMES))}
    status_order = {"a favor": 0, "quieta": 1, "en contra": 2, "": 3}
    out = out.sort_values(["season", "kind", "status"], key=lambda s: s.map(order) if s.name == "kind" else
                          (s.map(status_order) if s.name == "status" else s))
    return out[["season", "kind", "status", "hits", "n", "rate", "mean_p", "roi"]].reset_index(drop=True)


def evaluate(wf: pd.DataFrame) -> dict:
    """Modelo contra el cierre de la casa en partidos ya jugados con cuotas (salida de `walk_forward`
    con las columnas de cuotas): errores típicos, log loss del ganador y el récord de los totales con la
    línea de apertura cuando el modelo se separa `TOTAL_EDGE` puntos o más."""
    w = wf[wf["spread_home"].notna() & wf["total"].notna() & wf["ml_home"].notna() & wf["ml_away"].notna()].copy()
    if w.empty:
        return {"n": 0}
    margin = w["home_score"] - w["away_score"]
    total = w["home_score"] + w["away_score"]
    home_won = (margin > 0).to_numpy(dtype=float)
    p_mkt = np.array([market_p_home(a, b) for a, b in zip(w["ml_home"], w["ml_away"])], dtype=float)

    def logloss(p: np.ndarray) -> float:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(home_won * np.log(p) + (1 - home_won) * np.log(1 - p)).mean())

    def rmse(err: pd.Series) -> float:
        return float(np.sqrt((err ** 2).mean()))

    out = {
        "n": len(w),
        "margin_rmse_model": rmse(margin - w["pred_margin"]), "margin_rmse_market": rmse(margin + w["spread_home"]),
        "total_rmse_model": rmse(total - w["pred_total"]), "total_rmse_market": rmse(total - w["total"]),
        "logloss_model": logloss(w["p_home"].to_numpy()), "logloss_market": logloss(p_mkt),
        "winner_model": float(((w["p_home"] > 0.5) == (margin > 0)).mean()),
        "winner_market": float(((p_mkt > 0.5) == (margin > 0).to_numpy()).mean()),
    }
    if "base_margin" in w:  # pronósticos corregidos por las bajas: también el modelo de equipos solo
        out |= {"margin_rmse_base": rmse(margin - w["base_margin"]), "total_rmse_base": rmse(total - w["base_total"]),
                "logloss_base": logloss(w["base_p_home"].to_numpy()),
                "winner_base": float(((w["base_p_home"] > 0.5) == (margin > 0)).mean())}
    opened = w[w["total_open"].notna()]
    edge = opened["pred_total"] - opened["total_open"]
    big = edge.abs() >= TOTAL_EDGE
    hits, bets = _side_hits(edge[big], (opened["home_score"] + opened["away_score"] - opened["total_open"])[big])
    out["total_open_hits"], out["total_open_bets"] = hits, bets
    return out
