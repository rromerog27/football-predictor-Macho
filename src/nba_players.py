"""Bajas de jugadores para el modelo de equipos de la NBA.

Los ratings de equipo (`src/nba_model.py`) reflejan a cada equipo con los jugadores que tuvo
en los partidos de la ventana. Este módulo mide cuánto cambia eso en un partido según quién
juega:

1. **Valor de cada jugador**: su *game score* por minuto (puntos, tiros, rebotes,
   asistencias, robos, tapones, pérdidas y faltas de la planilla) sobre el de un jugador de
   reemplazo, encogido hacia 0 con pocos minutos (`shrink_minutes`) y con más peso a lo
   reciente (los mismos pesos que el modelo de equipos).
2. **Minutos esperados** si juega: su promedio de los partidos que jugó.
3. **Cambio del equipo** (`TeamDelta.gs`): suma de valor × (minutos esperados hoy − minutos
   que tuvo en promedio en los partidos del equipo de la ventana). Una estrella lesionada
   resta; uno que vuelve de una lesión larga o que llegó en un traspaso suma (el equipo se
   ajustó sin él), y el que se fue resta.

El cambio pasa a puntos con coeficientes ajustados sobre los errores del modelo de equipos en
2024-25. Medido después en 2025-26 y 2026-27 (ver README), baja el error de la diferencia de
puntos y del ganador; el del total casi no cambia. En la historia se usa quién jugó de verdad
(ESPN no guarda el reporte de lesionados de cada día); para hoy, el plantel y el reporte de
lesionados de ESPN, con una probabilidad de jugar para los que están en duda.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm

from src import nba_model as nm

GAME_SCORE = {"pts": 1.0, "fgm": 0.4, "fga": -0.7, "ftm": 0.4, "fta": -0.4, "oreb": 0.7, "dreb": 0.3, "stl": 1.0,
              "ast": 0.7, "blk": 0.7, "pf": -0.4, "tov": -1.0}


# Elegidos en 2024-25 (1.320 partidos): una grilla de minutos de encogimiento 100-800 × reemplazo 0.25-0.35 ×
# vida media de los minutos 7-40 días. Las diferencias fueron chicas (error de la diferencia 14.03-14.08, contra
# 14.20 sin bajas); los coeficientes y las desviaciones salen de esos mismos partidos.
@dataclass(frozen=True)
class PlayerParams:
    half_life_days: float = 60.0      # como el modelo de equipos
    prev_season_weight: float = 0.8
    window_days: int = 540
    role_half_life_days: float = 40.0  # minutos esperados si juega
    shrink_minutes: float = 300.0     # minutos de reemplazo que se suman al valor de cada jugador
    gs_replacement: float = 0.25      # game score por minuto de un jugador de reemplazo (percentil 10 en la NBA)
    margin_gs: float = 0.37           # puntos de diferencia por punto de game score de cambio
    total_gs: float = 0.09            # puntos de total por punto de game score de cambio (suma de los dos)
    margin_sd: float = 14.0           # error de la diferencia con las bajas (14.2 sin ellas)
    total_sd: float = 18.4
    bench_minutes: float = 10.0       # con menos minutos, la chance de jugar es la de sus últimos partidos
    recent_games: int = 10


DEFAULT = PlayerParams()


def prepare_box(box: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Planilla larga (`nba_source.box_frame`) + día y temporada de cada partido jugado (tabla de
    `nba_model.add_rest`), con el game score (`gs`) de cada jugador."""
    g = games[games["completed"]][["id", "day", "season", "home_id", "away_id"]]
    b = box.merge(g, on="id")
    b = b[(b["team_id"] == b["home_id"]) | (b["team_id"] == b["away_id"])].copy()
    b["gs"] = sum(w * b[k] for k, w in GAME_SCORE.items())
    return b.drop(columns=["home_id", "away_id"]).sort_values(["day", "id"]).reset_index(drop=True)


@dataclass
class PlayerState:
    """Valores y minutos de cada jugador con lo jugado antes de `as_of`."""
    as_of: pd.Timestamp
    value: pd.Series                  # jugador → game score por minuto sobre el reemplazo
    role: pd.Series                   # jugador → minutos esperados si juega
    base: pd.Series                   # (equipo, jugador) → minutos promedio en los partidos del equipo de la ventana
    recent: pd.Series                 # (equipo, jugador) → en qué parte de los últimos partidos del equipo jugó
    team_of: pd.Series                # jugador → equipo de su último partido
    names: pd.Series
    params: PlayerParams = field(default_factory=PlayerParams)


def _weights(day: pd.Series, season: pd.Series, as_of: pd.Timestamp, target_season: int, half_life: float,
             prev: float) -> np.ndarray:
    age = (as_of - day).dt.days.to_numpy(dtype=float)
    return 0.5 ** (age / half_life) * prev ** np.clip(target_season - season.to_numpy(), 0, None)


def player_state(b: pd.DataFrame, as_of: pd.Timestamp, season: int, params: PlayerParams = DEFAULT
                 ) -> PlayerState:
    """Estado de los jugadores con la planilla de `prepare_box` de los días anteriores a `as_of`."""
    win = b[(b["day"] < as_of) & (b["day"] >= as_of - pd.Timedelta(days=params.window_days))]
    minutes = win["min"].to_numpy()
    athlete = win["athlete_id"].to_numpy()
    w = _weights(win["day"], win["season"], as_of, season, params.half_life_days, params.prev_season_weight)
    sums = pd.DataFrame({"a": athlete, "wm": w * minutes,
                         "wgs": w * (win["gs"].to_numpy() - params.gs_replacement * minutes)}).groupby("a").sum()
    value = sums["wgs"] / (sums["wm"] + params.shrink_minutes)
    rw = _weights(win["day"], win["season"], as_of, season, params.role_half_life_days, 1.0) * (minutes > 0)
    rs = pd.DataFrame({"a": athlete, "w": rw, "wm": rw * minutes}).groupby("a").sum()
    role = (rs["wm"] / rs["w"].where(rs["w"] > 0)).fillna(0.0)
    # minutos promedio de cada jugador en los partidos de cada equipo (0 en los que no estuvo)
    team_games = win.drop_duplicates(["id", "team_id"])
    gw = _weights(team_games["day"], team_games["season"], as_of, season, params.half_life_days,
                  params.prev_season_weight)
    team_w = pd.Series(gw, index=team_games["team_id"].to_numpy()).groupby(level=0).sum()
    base = pd.DataFrame({"t": win["team_id"].to_numpy(), "a": athlete, "wm": w * minutes}).groupby(["t", "a"])["wm"].sum()
    base = base / team_w.reindex(base.index.get_level_values(0)).to_numpy()
    # en cuántos de los últimos partidos de cada equipo jugó cada uno
    last_ids = (team_games.sort_values(["day", "id"]).groupby("team_id").tail(params.recent_games)[["id", "team_id"]])
    n_last = last_ids.groupby("team_id").size()
    rec = win[win["min"] > 0].merge(last_ids, on=["id", "team_id"]).groupby(["team_id", "athlete_id"]).size()
    recent = rec / n_last.reindex(rec.index.get_level_values(0)).to_numpy()
    last = win.drop_duplicates("athlete_id", keep="last").set_index("athlete_id")
    return PlayerState(as_of=as_of, value=value, role=role, base=base, recent=recent, team_of=last["team_id"],
                       names=last["name"], params=params)


@dataclass
class PlayerImpact:
    athlete_id: str
    name: str
    plays: float                      # probabilidad de jugar
    points: float                     # puntos de diferencia que suma (+) o resta (−) frente al rating del equipo
    note: str = ""                    # estado del reporte de lesionados ("fuera", "duda"…) o "ya no está"


@dataclass
class TeamDelta:
    gs: float                         # cambio en game score (valor × minutos)
    players: list[PlayerImpact]       # de más negativo a más positivo

    def out(self, min_points: float = 0.5) -> list[PlayerImpact]:
        """Los que no juegan o están en duda y le restan al equipo al menos `min_points`."""
        return [p for p in self.players if p.plays < 1 and p.points <= -min_points]

    def back(self, min_points: float = 1.0) -> list[PlayerImpact]:
        """Los que juegan y suman: vuelven de una lesión larga o llegaron hace poco (el equipo se ajustó sin ellos)."""
        return [p for p in self.players if p.plays > 0 and p.points >= min_points]


def team_delta(state: PlayerState, team: str, plays: dict[str, float], notes: dict[str, str] | None = None
               ) -> TeamDelta:
    """Cambio del equipo según la probabilidad de jugar de cada uno (`plays`: jugador → 0..1). Los jugadores del
    equipo en la ventana que no están en `plays` cuentan como ausentes."""
    notes = notes or {}
    base = state.base.xs(team, level=0) if team in state.base.index.get_level_values(0) else pd.Series(dtype=float)
    total = 0.0
    impacts = []
    for a in dict.fromkeys([*base.index, *plays]):
        p = float(plays.get(a, 0.0))
        diff = p * float(state.role.get(a, 0.0)) - float(base.get(a, 0.0))
        gs = float(state.value.get(a, 0.0)) * diff
        total += gs
        impacts.append(PlayerImpact(a, str(state.names.get(a, a)), p, state.params.margin_gs * gs, notes.get(a, "")))
    impacts.sort(key=lambda x: x.points)
    return TeamDelta(gs=total, players=impacts)


def adjust(pred: nm.Prediction, home: TeamDelta, away: TeamDelta, params: PlayerParams = DEFAULT
           ) -> nm.Prediction:
    """Pronóstico del modelo de equipos corregido por las bajas de los dos equipos."""
    dm = params.margin_gs * (home.gs - away.gs)
    dt = params.total_gs * (home.gs + away.gs)
    return _shift(pred, dm, dt, params)


def _shift(pred: nm.Prediction, dm: float, dt: float, params: PlayerParams) -> nm.Prediction:
    margin = pred.margin + dm
    return nm.Prediction(home_points=pred.home_points + (dt + dm) / 2, away_points=pred.away_points + (dt - dm) / 2,
                      margin=margin, total=pred.total + dt, p_home=float(norm.cdf(margin / params.margin_sd)),
                      params=replace(pred.params, margin_sd=params.margin_sd, total_sd=params.total_sd))


def history_deltas(b: pd.DataFrame, games: pd.DataFrame, seasons: list[int], params: PlayerParams = DEFAULT
                   ) -> pd.DataFrame:
    """Cambio de cada equipo en cada partido jugado de esas temporadas con quién jugó de verdad y los valores de
    los días anteriores. Una fila por partido con planilla: `id`, `home_gs`, `away_gs`."""
    target = games[games["completed"] & games["season"].isin(seasons)]
    played = b[b["min"] > 0].groupby(["id", "team_id"])["athlete_id"].apply(list).to_dict()
    rows = []
    for day, block in target.groupby("day"):
        state = player_state(b, day, int(block["season"].iloc[0]), params)
        for g in block.itertuples():
            home, away = played.get((g.id, g.home_id)), played.get((g.id, g.away_id))
            if home is None or away is None:
                continue
            rows.append({"id": g.id, "home_gs": team_delta(state, g.home_id, dict.fromkeys(home, 1.0)).gs,
                         "away_gs": team_delta(state, g.away_id, dict.fromkeys(away, 1.0)).gs})
    return pd.DataFrame(rows, columns=["id", "home_gs", "away_gs"])


def with_deltas(wf: pd.DataFrame, deltas: pd.DataFrame, params: PlayerParams = DEFAULT) -> pd.DataFrame:
    """Salida de `nba_model.walk_forward` con los pronósticos corregidos por las bajas en `pred_margin`,
    `pred_total` y `p_home`; los del modelo de equipos solo quedan en `base_margin`, `base_total` y `base_p_home`.
    Los partidos sin planilla quedan como estaban."""
    out = wf.merge(deltas, on="id", how="left")
    out["base_margin"], out["base_total"], out["base_p_home"] = out["pred_margin"], out["pred_total"], out["p_home"]
    has = out["home_gs"].notna() & out["away_gs"].notna()
    dm = params.margin_gs * (out["home_gs"] - out["away_gs"])
    dt = params.total_gs * (out["home_gs"] + out["away_gs"])
    out.loc[has, "pred_margin"] = out.loc[has, "pred_margin"] + dm[has]
    out.loc[has, "pred_total"] = out.loc[has, "pred_total"] + dt[has]
    out.loc[has, "pred_home"] = out.loc[has, "pred_home"] + (dt[has] + dm[has]) / 2
    out.loc[has, "pred_away"] = out.loc[has, "pred_away"] + (dt[has] - dm[has]) / 2
    out.loc[has, "p_home"] = norm.cdf(out.loc[has, "pred_margin"] / params.margin_sd)
    return out.drop(columns=["home_gs", "away_gs"])


# ---------------------------------------------------------------------------
# Hoy: plantel y reporte de lesionados
# ---------------------------------------------------------------------------

_OUT_WORDS = ("won't play", "will not play", "ruled out", "won't suit up", "will miss", "is out ", "out for ",
              "sidelined", "won't return", "not playing")
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _other_game(comment: str, game_day: date) -> bool:
    """La nota nombra días de la semana y ninguno es el del partido: habla de otro partido ("ruled out for Friday's
    game" leída para el del domingo) y no dice nada de este."""
    named = {d for d in _WEEKDAYS if re.search(rf"\b{d}\b", comment)}
    return bool(named) and _WEEKDAYS[game_day.weekday()] not in named


def play_probability(status: str, comment: str, return_date: str | None, game_day: date) -> tuple[float, str]:
    """(probabilidad de jugar, estado en castellano) según el reporte de lesionados de ESPN: "Out" o
    "Day-To-Day" y la nota corta (en inglés), que dice si está en duda, difícil o probable. `game_day` es el día
    del partido en EE. UU.: una nota de "Day-To-Day" sobre otro día cuenta como duda."""
    c = f" {comment.lower()} "
    if status == "Out":
        try:
            back = return_date is not None and game_day >= date.fromisoformat(str(return_date)[:10])
        except ValueError:
            back = False
        return (0.5, "duda: vuelve según ESPN") if back else (0.0, "fuera")
    if _other_game(c, game_day):
        return 0.5, "duda: nota de otro partido"
    if "doubtful" in c:
        return 0.25, "difícil que juegue"
    if "questionable" in c or "game-time" in c:
        return 0.5, "duda"
    if "probable" in c or "expected to play" in c or "will play" in c or " available " in c or "cleared" in c:
        return 0.9, "probable"
    if any(w in c for w in _OUT_WORDS):
        return 0.0, "fuera"
    return 0.5, "duda"


def live_plays(state: PlayerState, team: str, roster: set[str] | None, injuries: pd.DataFrame, game_day: date
               ) -> tuple[dict[str, float], dict[str, str]]:
    """Probabilidad de jugar de cada jugador del equipo hoy, y su estado. `roster`: plantel actual (None si no se
    pudo bajar: se usan los que jugaron su último partido en el equipo); `injuries`: reporte de lesionados
    (`nba_source.fetch_injuries`). Los de pocos minutos juegan según sus últimos partidos."""
    p = state.params
    members = roster if roster is not None else {a for a, t in state.team_of.items() if t == team}
    inj = injuries[injuries["team_id"] == team].drop_duplicates("athlete_id").set_index("athlete_id")
    plays, notes = {}, {}
    for a in members:
        role = float(state.role.get(a, 0.0))
        if role <= 0:
            continue
        chance = 1.0 if role >= p.bench_minutes else float(state.recent.get((team, a), 0.0))
        if a in inj.index:
            r = inj.loc[a]
            prob, notes[a] = play_probability(r["status"], r["comment"], r["return_date"], game_day)
            chance *= prob
        plays[a] = chance
    if roster is not None:
        base = state.base.xs(team, level=0) if team in state.base.index.get_level_values(0) else pd.Series(dtype=float)
        for a in base.index:
            if a not in members:
                notes[a] = "ya no está en el equipo"
    return plays, notes
