"""NBA — partidos del día con las cuotas de DraftKings como base y el modelo de equipos al lado.

Datos de ESPN (`src/nba_source.py`) y modelo de ataque/defensa por puntos con localía y
cansancio (`src/nba_model.py`). Medido contra el cierre de DraftKings en 1.463 partidos de
2025-26 y 2026-27, el modelo se equivoca más que la casa (ver la vista Rendimiento y el
README): por eso la probabilidad que se muestra primero es la de la casa sin margen, y el
modelo va como segunda opinión. El modelo se corrige por las bajas de jugadores
(`src/nba_players.py`: planillas de ESPN, plantel y reporte de lesionados). La vista Picks junta
las reglas que se sostuvieron en los partidos jugados (`nm.total_pick`, `nm.winner_pick`) con
su récord.
"""

from __future__ import annotations

import html
from datetime import date, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import requests
import streamlit as st

from src import nba_model as nm
from src import nba_players as npl
from src import nba_source as ns

LOGO = "https://a.espncdn.com/i/teamlogos/nba/500/{}.png"  # por abreviatura de ESPN en minúscula
VIEWS = ["Partidos", "Picks", "Equipos", "Rendimiento"]
WEEKDAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre"]

PAGE_CSS = """
<style>
[data-testid="stAppViewContainer"] { background: var(--fc-bg); }
.nb-head { display: flex; flex-direction: column; gap: 2px; margin-bottom: 12px; }
.nb-title { font-size: 1.5rem; font-weight: 800; letter-spacing: -.01em; line-height: 1.15; color: var(--fc-text); }
.nb-sub { color: var(--fc-muted); font-size: .9rem; line-height: 1.45; max-width: 62ch; }
.nb-note { font-size: .82rem; color: var(--fc-muted); line-height: 1.5; margin: 0 0 1rem; max-width: 80ch; }
.nb-empty { border: 1px dashed var(--fc-border-strong); border-radius: var(--fc-radius); padding: 18px 20px;
  color: var(--fc-muted); font-size: .9rem; line-height: 1.5; background: var(--fc-surface); margin-bottom: 1rem; }
.st-key-nb_view button[aria-checked="true"] { background: var(--fc-brand) !important; border-color: var(--fc-brand) !important;
  color: var(--fc-on-brand) !important; }
.st-key-nb_view button[aria-checked="true"] p { color: var(--fc-on-brand) !important; font-weight: 700; }
.st-key-nb_controls { gap: 8px; }

/* Banda de la fecha: la misma que en Partidos del día (franjas del césped de la app). */
.nb-day { border-radius: var(--fc-radius); padding: 16px 20px 14px; margin: 6px 0 20px; color: #fff;
  background: repeating-linear-gradient(90deg, var(--fc-pitch-a) 0 48px, var(--fc-pitch-b) 48px 96px); }
.nb-day-date { font-size: clamp(2.1rem, 4.4vw, 3rem); font-weight: 800; font-stretch: 68%; line-height: 1; }
.nb-day-meta { font-size: .9rem; line-height: 1.45; margin-top: 8px; color: rgba(255, 255, 255, .88); max-width: 70ch; }

/* Partidos: una tarjeta por partido con la casa y el modelo en una tablita */
.nb-games { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 12px; margin-bottom: 8px; }
.nb-game { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  padding: 12px 14px; min-width: 0; }
.nb-top { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: .78rem; color: var(--fc-muted); }
.nb-top b { color: var(--fc-text); font-weight: 700; font-variant-numeric: tabular-nums; margin-right: 2px; }
.nb-teams { display: flex; flex-direction: column; gap: 6px; margin: 10px 0 12px; }
.nb-team { display: grid; grid-template-columns: 24px minmax(0, 1fr) auto; align-items: center; gap: 8px; min-width: 0; }
.nb-team .nm { font-size: .95rem; font-weight: 700; color: var(--fc-text); white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; font-stretch: 92%; }
.nb-team .nm small { font-weight: 500; color: var(--fc-faint); font-size: .78rem; margin-left: 6px; font-stretch: 100%; }
.nb-team .sc { font-size: 1.35rem; font-weight: 800; font-stretch: 75%; font-variant-numeric: tabular-nums; color: var(--fc-muted); }
.nb-team.win .sc { color: var(--fc-text); }
.nb-logo { width: 24px; height: 24px; object-fit: contain; position: relative; }
.nb-logo::before { content: attr(data-i); position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  border-radius: 50%; background: var(--fc-surface-2); border: 1px solid var(--fc-border); color: var(--fc-muted);
  font-size: .5rem; font-weight: 800; }
.nb-grid { display: grid; grid-template-columns: 58px repeat(3, minmax(0, 1fr)); gap: 0 8px; border-top: 1px solid var(--fc-border);
  padding-top: 8px; font-variant-numeric: tabular-nums; }
.nb-grid span { font-size: .75rem; font-weight: 600; color: var(--fc-faint); padding: 2px 0; }
.nb-grid b { font-size: 1.05rem; font-weight: 800; font-stretch: 85%; color: var(--fc-text); padding: 2px 0; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.nb-grid i { font-style: normal; font-size: .95rem; font-weight: 600; font-stretch: 85%; color: var(--fc-muted); padding: 2px 0;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.nb-foot { font-size: .78rem; color: var(--fc-muted); line-height: 1.45; margin-top: 8px; }
.nb-foot.lean { color: var(--fc-text); }
.nb-out { margin-top: 8px; font-size: .78rem; color: var(--fc-muted); line-height: 1.5; display: flex; flex-direction: column;
  gap: 2px; }
.nb-out .lbl { font-size: .72rem; font-weight: 600; color: var(--fc-faint); }
.nb-out div { display: flex; flex-wrap: wrap; gap: 0 10px; align-items: baseline; }
.nb-out b { color: var(--fc-text); font-weight: 700; min-width: 36px; }
.nb-out span { color: var(--fc-text); white-space: nowrap; font-variant-numeric: tabular-nums; }
.nb-out em { font-style: normal; color: var(--fc-muted); }
.nb-out span.up { color: var(--fc-green-ink); }
.nb-pill { display: inline-flex; align-items: center; font-size: .7rem; font-weight: 700; padding: 2px 8px; border-radius: 999px;
  background: var(--fc-surface-2); color: var(--fc-muted); border: 1px solid var(--fc-border); white-space: nowrap; }
.nb-pill.live { background: var(--fc-red-soft); color: var(--fc-red-ink); border-color: transparent; }
.nb-pill.tired { background: var(--fc-yellow-soft); color: var(--fc-yellow-ink); border-color: transparent; }

.nb-pill.ok { background: var(--fc-green-soft); color: var(--fc-green-ink); border-color: transparent; }
.nb-pill.miss { background: var(--fc-red-soft); color: var(--fc-red-ink); border-color: transparent; }
.nb-pill.pick { background: var(--fc-brand-soft); color: var(--fc-brand-ink); border-color: transparent; }

/* Picks */
.nb-sec { display: flex; align-items: baseline; justify-content: space-between; gap: 4px 12px; flex-wrap: wrap; margin: 20px 0 8px; }
.nb-sec h3 { font-size: 1.125rem; font-weight: 700; color: var(--fc-text); margin: 0; padding: 0; letter-spacing: -.005em; }
.nb-sec span { font-size: .82rem; color: var(--fc-muted); }
.nb-picks { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 12px; margin-bottom: 8px; }
.nb-pick { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius); padding: 12px 14px;
  min-width: 0; display: flex; flex-direction: column; }
.nb-pick-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.nb-pick-match { display: flex; align-items: center; gap: 6px; margin-top: 10px; font-size: .9rem; font-weight: 700;
  color: var(--fc-text); min-width: 0; white-space: nowrap; }
.nb-pick-match i { font-style: normal; color: var(--fc-faint); font-weight: 500; }
.nb-pick-what { font-size: 1.4rem; font-weight: 800; font-stretch: 80%; line-height: 1.15; color: var(--fc-text); margin: 6px 0 10px; }
.nb-pick-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; border-top: 1px solid var(--fc-border);
  padding-top: 8px; font-variant-numeric: tabular-nums; }
.nb-pick-grid.c3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.nb-pick-grid span { display: block; font-size: .72rem; font-weight: 600; color: var(--fc-faint); white-space: nowrap; }
.nb-pick-grid b { font-size: 1.15rem; font-weight: 800; font-stretch: 85%; color: var(--fc-text); }
.nb-pick .nb-foot { margin-top: auto; padding-top: 8px; }
.nb-list { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius); margin-bottom: 8px; }
.nb-row { display: grid; grid-template-columns: 92px minmax(0, 1fr) auto auto; gap: 12px; align-items: center; padding: 9px 14px;
  border-bottom: 1px solid var(--fc-border); font-size: .86rem; font-variant-numeric: tabular-nums; }
.nb-row:last-child { border-bottom: none; }
.nb-row .d { color: var(--fc-muted); font-size: .78rem; white-space: nowrap; }
.nb-row .m { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--fc-text); font-weight: 600; }
.nb-row .m small { font-weight: 500; color: var(--fc-muted); margin-left: 6px; font-size: .8rem; }
.nb-row .w { color: var(--fc-text); font-weight: 700; white-space: nowrap; }
.nb-summary { font-size: .88rem; color: var(--fc-text); margin: 4px 0 10px; }

/* Equipos y rendimiento */
.nb-table { width: 100%; border-collapse: collapse; background: var(--fc-surface); border: 1px solid var(--fc-border);
  border-radius: var(--fc-radius); overflow: hidden; font-variant-numeric: tabular-nums; font-size: .88rem; }
.nb-table th { text-align: right; font-size: .75rem; font-weight: 600; color: var(--fc-faint); padding: 9px 12px;
  background: var(--fc-surface-2); border-bottom: 1px solid var(--fc-border); }
.nb-table td { text-align: right; padding: 8px 12px; border-bottom: 1px solid var(--fc-border); color: var(--fc-text); }
.nb-table th, .nb-table td { border-left: none; border-right: none; }
.nb-table th:nth-child(-n+2), .nb-table td:nth-child(-n+2) { text-align: left; }
.nb-table.lead1 th:nth-child(2), .nb-table.lead1 td:nth-child(2) { text-align: right; }
.nb-table tr:last-child td { border-bottom: none; }
.nb-table .tm { display: flex; align-items: center; gap: 8px; font-weight: 700; white-space: nowrap; }
.nb-table .short { display: none; }
.nb-table td.net { font-weight: 800; }
.nb-kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 14px; }
.nb-kpi { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius); padding: 12px 14px; }
.nb-kpi-label { font-size: .78rem; color: var(--fc-muted); font-weight: 600; }
.nb-kpi-value { font-size: 2rem; font-weight: 800; font-stretch: 72%; line-height: 1.05; margin-top: 4px; color: var(--fc-text);
  font-variant-numeric: tabular-nums; }
.nb-kpi-sub { font-size: .76rem; color: var(--fc-muted); margin-top: 4px; line-height: 1.45; }
@media (max-width: 760px) {
  .nb-games { grid-template-columns: minmax(0, 1fr); }
  .nb-day { padding: 14px 16px 12px; margin-bottom: 16px; }
  .nb-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .nb-table { font-size: .8rem; }
  .nb-table th, .nb-table td { padding: 7px 8px; }
  .nb-hide-sm { display: none; }
  .nb-table .full { display: none; }
  .nb-table .short { display: inline; }
  .nb-picks { grid-template-columns: minmax(0, 1fr); }
  .nb-row { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: "d r" "m m" "w w"; gap: 2px 10px; }
  .nb-row .d { grid-area: d; } .nb-row .m { grid-area: m; } .nb-row .w { grid-area: w; } .nb-row .r { grid-area: r; }
}
</style>
"""
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

def _esc(text) -> str:
    return html.escape(str(text), quote=True)


def _browser_tz() -> str:
    try:
        tz = st.context.timezone
        ZoneInfo(tz)
        return tz
    except (AttributeError, TypeError, ValueError, ZoneInfoNotFoundError):
        return "America/Costa_Rica"


@st.cache_data(ttl=3600, show_spinner=False)
def _season_games(seasons: tuple[int, ...], today: date) -> pd.DataFrame:
    return ns.fetch_seasons(list(seasons), today=today)


@st.cache_data(ttl=600, show_spinner=False)
def _day_games(day: date) -> pd.DataFrame:
    """Partidos del día y del anterior (para saber quién juega la segunda noche seguida), con las
    cuotas al momento; a los ya jugados se les agregan las de cierre."""
    session = requests.Session()
    games = ns.to_frame(ns.fetch_day(session, day - timedelta(days=1)) + ns.fetch_day(session, day))
    return ns.with_past_odds(games, session) if not games.empty and games["completed"].any() else games


@st.cache_data(ttl=3600, show_spinner=False)
def _box(ids: tuple[str, ...]) -> pd.DataFrame:
    """Planilla de cada jugador de esos partidos jugados (la primera vez baja una ficha por partido)."""
    return ns.box_frame(ns.fetch_box_scores(list(ids)))


@st.cache_data(ttl=600, show_spinner=False)
def _availability(today: date) -> tuple[dict[str, set[str]] | None, pd.DataFrame | None, str]:
    """Planteles y reporte de lesionados de ESPN al momento; si el reporte no se pudo bajar, (None, None, motivo).
    Sin los 30 planteles, los de cada equipo salen de quién jugó su último partido ahí."""
    session = requests.Session()
    try:
        injuries = ns.fetch_injuries(session)
    except ns.NBASourceError as exc:
        return None, None, str(exc)
    rosters = ns.fetch_rosters(session)
    return (rosters if len(rosters) == len(ns.NBA_TEAM_IDS) else None), injuries, ""


@st.cache_data(ttl=600, show_spinner=False)
def _context(day: date, today: date) -> dict:
    """Partidos (temporada anterior y actual más los del día) con descanso, ratings ajustados con lo jugado antes
    de `day` y el pronóstico de cada partido del día corregido por las bajas: `table`, `ratings`, `error`, `preds`
    (id → Prediction), `deltas` (id → (TeamDelta local, TeamDelta visitante)) y `players_error`."""
    season = ns.season_of(day)
    table = _season_games((season - 1, season), today)
    day_games = _day_games(day)
    if not day_games.empty:
        table = pd.concat([table[~table["id"].isin(day_games["id"])], day_games], ignore_index=True)
    table = nm.add_rest(table.sort_values("date").reset_index(drop=True))
    out = {"table": table, "ratings": None, "error": "", "preds": {}, "deltas": {}, "players_error": ""}
    try:
        ratings = nm.fit(table, pd.Timestamp(day), season)
    except ValueError as exc:
        out["error"] = str(exc)
        return out
    out["ratings"] = ratings
    games = table[table["day"] == pd.Timestamp(day)]
    for row in games.itertuples():
        out["preds"][row.id] = nm.predict(ratings, row.home_id, row.away_id, bool(row.neutral), bool(row.home_b2b),
                                          bool(row.away_b2b))
    if games.empty:
        return out
    try:  # bajas: si algo falla, quedan los pronósticos del modelo de equipos
        done = table[table["completed"] & (table["day"] <= pd.Timestamp(day))]
        b = npl.prepare_box(_box(tuple(done["id"])), table)
        state = npl.player_state(b, pd.Timestamp(day), season)
        played = b[b["min"] > 0].groupby(["id", "team_id"])["athlete_id"].apply(list).to_dict()
        live = [row for row in games.itertuples() if not row.completed]
        rosters, injuries, avail_error = _availability(today) if live and day >= today else (None, None, "")
        for row in games.itertuples():
            pair = []
            for team in (row.home_id, row.away_id):
                if row.completed:
                    who = played.get((row.id, team))
                    if who is None:
                        break
                    pair.append(npl.team_delta(state, team, dict.fromkeys(who, 1.0)))
                elif injuries is not None:
                    plays, notes = npl.live_plays(state, team, (rosters or {}).get(team) if rosters else None,
                                                  injuries, day)
                    pair.append(npl.team_delta(state, team, plays, notes))
            if len(pair) == 2:
                out["deltas"][row.id] = tuple(pair)
                out["preds"][row.id] = npl.adjust(out["preds"][row.id], *pair)
        out["players_error"] = avail_error
    except ns.NBASourceError as exc:
        out["players_error"] = str(exc)
    return out


def _records(table: pd.DataFrame, day: date) -> dict[str, tuple[int, int]]:
    """Récord (ganados, perdidos) de temporada regular de cada equipo antes de `day`."""
    season = ns.season_of(day)
    done = table[table["completed"] & (table["season"] == season) & (table["type"] == "Regular")
                 & (table["day"] < pd.Timestamp(day))]
    home_win = done["home_score"] > done["away_score"]
    wins = pd.concat([done.loc[home_win, "home_id"], done.loc[~home_win, "away_id"]]).value_counts()
    losses = pd.concat([done.loc[~home_win, "home_id"], done.loc[home_win, "away_id"]]).value_counts()
    teams = set(wins.index) | set(losses.index)
    return {t: (int(wins.get(t, 0)), int(losses.get(t, 0))) for t in teams}


# ---------------------------------------------------------------------------
# Presentación
# ---------------------------------------------------------------------------

def _long_date(day: date) -> str:
    return f"{WEEKDAYS[day.weekday()].capitalize()} {day.day} de {MONTHS[day.month - 1]}"


def _logo(abbr: str) -> str:
    return (f"<img class='nb-logo' src='{LOGO.format(_esc(abbr.lower()))}' alt='' data-i='{_esc(abbr)}' "
            "loading='lazy'>")


def _line(abbr: str, spread: float) -> str:
    """Línea de spread desde el lado del favorito: "BOS −12.5" (o "Parejo" si es 0)."""
    if abs(spread) < 0.05:
        return "Parejo"
    return f"{_esc(abbr)} −{abs(spread):.1f}"


def _fav_line(row, margin: float) -> str:
    """Spread con el que el favorito queda parejo según una diferencia esperada local − visitante."""
    return _line(row.home_abbr if margin >= 0 else row.away_abbr, margin)


def _fav_pct(row, p_home: float) -> str:
    abbr, p = (row.home_abbr, p_home) if p_home >= 0.5 else (row.away_abbr, 1 - p_home)
    return f"{_esc(abbr)} {p:.0%}"


def _num(value) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return np.nan
    return x


def _game_html(row, pred: nm.Prediction | None, deltas: tuple | None, records: dict, tz: str) -> str:
    when = row.date.tz_convert(tz)
    if row.completed:
        status = "<span class='nb-pill'>Final</span>"
    elif "IN_PROGRESS" in row.status or "HALFTIME" in row.status or "END_PERIOD" in row.status:
        status = "<span class='nb-pill live'>En juego</span>"
    else:
        status = ""
    tired = "".join(f"<span class='nb-pill tired' title='Jugó anoche'>{_esc(abbr)}: 2.ª noche seguida</span>"
                    for abbr, b2b in ((row.home_abbr, row.home_b2b), (row.away_abbr, row.away_b2b)) if b2b)
    neutral = "<span class='nb-pill'>Cancha neutral</span>" if row.neutral else ""
    kind = "" if row.type == "Regular" else f"<span class='nb-pill'>{_esc(row.type)}</span>"

    def team(side: str, label: str) -> str:
        abbr, name, tid = getattr(row, f"{side}_abbr"), getattr(row, f"{side}_name"), getattr(row, f"{side}_id")
        w, l = records.get(tid, (0, 0))
        score = getattr(row, f"{side}_score")
        other = getattr(row, f"{'away' if side == 'home' else 'home'}_score")
        win = " win" if row.completed and score is not None and other is not None and score > other else ""
        sc = f"<span class='sc'>{score:.0f}</span>" if row.completed and score is not None and np.isfinite(score) else "<span></span>"
        return (f"<div class='nb-team{win}'>{_logo(abbr)}<span class='nm'>{_esc(name)}<small>{label} ({w}-{l})</small>"
                f"</span>{sc}</div>")

    teams = f"<div class='nb-teams'>{team('home', 'local')}{team('away', 'visitante')}</div>"

    p_mkt = nm.market_p_home(_num(row.ml_home), _num(row.ml_away))
    spread, total = _num(row.spread_home), _num(row.total)
    casa = ["—", "—", "—"]
    if p_mkt is not None:
        casa[0] = _fav_pct(row, p_mkt)
    if np.isfinite(spread):
        casa[1] = _line(row.home_abbr if spread <= 0 else row.away_abbr, spread)
    if np.isfinite(total):
        casa[2] = f"{total:.1f}"
    grid = ["<span></span><span>Ganador</span><span>Spread</span><span>Total</span>",
            "<span>Casa</span>" + "".join(f"<b>{c}</b>" for c in casa)]
    foot = ""
    if pred is not None:
        grid.append(f"<span>Modelo</span><i>{_fav_pct(row, pred.p_home)}</i><i>{_fav_line(row, pred.margin)}</i>"
                    f"<i>{pred.total:.1f}</i>")
        parts = []
        if np.isfinite(spread):
            p_cover = pred.p_cover(spread)
            fav_home = spread <= 0
            p_fav = p_cover if fav_home else 1 - p_cover
            parts.append(f"{_line(row.home_abbr if fav_home else row.away_abbr, spread)} cubre el {p_fav:.0%}")
        if np.isfinite(total):
            parts.append(f"más de {total:.1f}, el {pred.p_over(total):.0%}")
        if parts:
            foot = f"<div class='nb-foot'>Modelo con las líneas de la casa: {'; '.join(parts)}.</div>"
        opened = _num(row.total_open)
        if not row.completed and np.isfinite(opened) and abs(pred.total - opened) >= nm.TOTAL_EDGE:
            side = "más" if pred.total > opened else "menos"
            foot += (f"<div class='nb-foot lean'>El modelo se separa {abs(pred.total - opened):.1f} puntos de la línea de "
                     f"apertura ({opened:.1f}): se inclina por el {side}. En Picks, si la línea ya se movió a su favor.</div>")
    return (f"<div class='nb-game'><div class='nb-top'><b>{when:%H:%M}</b>{status}{kind}{neutral}{tired}</div>{teams}"
            f"<div class='nb-grid'>{''.join(grid)}</div>{_absences_html(row, deltas)}{foot}</div>")


def _short_name(name: str) -> str:
    """"Luka Doncic" → "Doncic" (los apellidos compuestos quedan: "Gilgeous-Alexander")."""
    parts = name.split()
    if len(parts) > 2 and parts[-1].rstrip(".") in ("Jr", "Sr", "II", "III", "IV"):
        return " ".join(parts[-2:])
    return parts[-1] if parts else name


def _signed(x: float) -> str:
    return f"{x:+.1f}".replace("-", "−")


def _absences_html(row, deltas: tuple | None) -> str:
    """Bajas de cada equipo que mueven el pronóstico (medio punto o más) y los que vuelven."""
    if deltas is None:
        return ""
    lines = []
    for abbr, d in ((row.home_abbr, deltas[0]), (row.away_abbr, deltas[1])):
        bits = []
        for p in d.out()[:4]:
            note = p.note or ("no juega" if row.completed else "juega poco")
            bits.append(f"<span title='{_esc(p.name)}: {_esc(note)}'>{_esc(_short_name(p.name))} "
                        f"<em>{_esc(note)}</em> {_signed(p.points)}</span>")
        for p in d.back()[:2]:
            bits.append(f"<span class='up' title='{_esc(p.name)}: el equipo se ajustó con pocos partidos suyos'>"
                        f"{_esc(_short_name(p.name))} <em>vuelve</em> {_signed(p.points)}</span>")
        if bits:
            lines.append(f"<div><b>{_esc(abbr)}</b>{''.join(bits)}</div>")
    if not lines:
        return ""
    title = "Quién jugó" if row.completed else "Bajas"
    return f"<div class='nb-out'><span class='lbl'>{title} (puntos de diferencia)</span>{''.join(lines)}</div>"


def _day_band(day: date, n: int, tz: str, extra: str = "") -> None:
    meta = f"{n} partido{'' if n == 1 else 's'}, hora de {tz.split('/')[-1].replace('_', ' ')}.{extra}"
    st.markdown(f"<div class='nb-day'><div class='nb-day-date'>{_long_date(day)}</div>"
                f"<div class='nb-day-meta'>{_esc(meta)}</div></div>", unsafe_allow_html=True)


def _shift(delta: int) -> None:
    st.session_state["nb_date"] = st.session_state["nb_date"] + timedelta(days=delta)


def _pick_day(tz: str) -> date:
    if "nb_date" not in st.session_state:
        st.session_state["nb_date"] = pd.Timestamp.now(tz=tz).date()
    with st.container(key="nb_controls", horizontal=True, vertical_alignment="center", gap="small"):
        st.button("", icon=":material/chevron_left:", key="nb_prev", on_click=_shift, args=(-1,), help="Día anterior")
        day = st.date_input("Fecha", key="nb_date", format="DD/MM/YYYY", label_visibility="collapsed", width=140)
        st.button("", icon=":material/chevron_right:", key="nb_next", on_click=_shift, args=(1,), help="Día siguiente")
    return day


def section_games(tz: str, today: date) -> None:
    day = _pick_day(tz)
    with st.spinner("Buscando los partidos y ajustando el modelo…"):
        try:
            ctx = _context(day, today)
        except ns.NBASourceError as exc:
            st.markdown(f"<div class='nb-empty'>No se pudieron bajar los partidos de ESPN ({_esc(exc)}). "
                        "Probá de nuevo en un rato.</div>", unsafe_allow_html=True)
            return
    table, error = ctx["table"], ctx["error"]
    games = table[table["day"] == pd.Timestamp(day)].sort_values(["date", "id"])
    games = games.reindex(columns=list(dict.fromkeys([*games.columns, *ns.ODDS_COLUMNS])))  # días sin ninguna cuota
    if games.empty:
        st.markdown(f"<div class='nb-empty'>No hay partidos de la NBA el {_long_date(day).lower()}. "
                    "Usá las flechas para ir a otro día.</div>", unsafe_allow_html=True)
        return
    with_odds = int(games["spread_home"].notna().sum()) if "spread_home" in games else 0
    _day_band(day, len(games), tz, "" if with_odds == len(games) else
              f" {len(games) - with_odds} sin cuotas de la casa todavía.")
    if error:
        st.warning(f"No se pudo ajustar el modelo: {error}")
    if ctx["players_error"]:
        st.warning(f"No se pudo bajar el reporte de lesionados ({ctx['players_error']}): el modelo va sin las bajas.")
    st.markdown("<div class='nb-note'><b>Casa</b>: cuotas de DraftKings vía ESPN, sin el margen de la casa. "
                "<b>Modelo</b>: ataque y defensa de cada equipo con más peso a lo reciente, más localía, cansancio y "
                "las <b>bajas</b> del reporte de lesionados de ESPN (cuánto le resta cada jugador que no juega o está en "
                "duda; se actualiza cada 10 minutos). En los partidos jugados, la casa le ganó al modelo (ver "
                "Rendimiento): tomá la casa como base y el modelo como segunda opinión.</div>", unsafe_allow_html=True)
    records = _records(table, day)
    cards = "".join(_game_html(row, ctx["preds"].get(row.id), ctx["deltas"].get(row.id), records, tz)
                    for row in games.itertuples())
    st.markdown(f"<div class='nb-games'>{cards}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Picks
# ---------------------------------------------------------------------------

STATUS_LABEL = {"a favor": "Línea a favor", "quieta": "Línea quieta", "en contra": "Línea en contra"}


def _sec(title: str, note: str = "") -> None:
    note_html = f"<span>{_esc(note)}</span>" if note else ""
    st.markdown(f"<div class='nb-sec'><h3>{_esc(title)}</h3>{note_html}</div>", unsafe_allow_html=True)


def _result_pill(result: int | None) -> str:
    if result is None:
        return ""
    if result > 0:
        return "<span class='nb-pill ok'>✓ Ganó</span>"
    return "<span class='nb-pill miss'>✗ Perdió</span>" if result < 0 else "<span class='nb-pill'>Push</span>"


def _live(row) -> bool:
    return not row.completed and any(w in row.status for w in ("IN_PROGRESS", "HALFTIME", "END_PERIOD"))


def _rates(summary: pd.DataFrame) -> dict[tuple[str, str], tuple[int, int, float, float]]:
    """Récord de todas las temporadas juntas por (tipo, estado): aciertos, picks, probabilidad media y ROI."""
    out = {}
    for (kind, status), g in summary.groupby(["kind", "status"], sort=False):
        n = int(g["n"].sum())
        if not n:
            continue
        mean_p = float((g["mean_p"] * g["n"]).sum() / n) if g["mean_p"].notna().all() else np.nan
        out[(kind, status)] = (int(g["hits"].sum()), n, mean_p, float((g["roi"] * g["n"]).sum() / n))
    return out


def _pct(rate: tuple | None) -> str:
    return f"{rate[0] / rate[1]:.0%}" if rate else "—"


def _match(row) -> str:
    mid = (f"<i>{row.home_score:.0f}–{row.away_score:.0f}</i>" if row.completed and np.isfinite(_num(row.home_score))
           else "<i>vs</i>")
    return (f"<div class='nb-pick-match'>{_logo(row.home_abbr)}{_esc(row.home_abbr)}{mid}{_logo(row.away_abbr)}"
            f"{_esc(row.away_abbr)}</div>")


def _short_day(day: pd.Timestamp) -> str:
    return f"{WEEKDAYS[day.weekday()][:3]} {day:%d/%m}"


def _day_picks(games: pd.DataFrame, preds: dict[str, nm.Prediction]) -> tuple[list, list]:
    """(totales, ganadores) del día: listas de (fila, pick)."""
    totals, winners = [], []
    for row in games.itertuples():
        pred = preds.get(row.id)
        if pred is None:
            continue
        tp = nm.total_pick(pred.total, _num(row.total_open), _num(row.total))
        if tp is not None:
            totals.append((row, tp))
        wp = nm.winner_pick(nm.market_p_home(_num(row.ml_home), _num(row.ml_away)), pred.p_home)
        if wp is not None:
            winners.append((row, wp))
    return totals, winners


def _total_card(row, tp: nm.TotalPick, rate: tuple | None, tz: str) -> str:
    points = _num(row.home_score) + _num(row.away_score)
    res = tp.result(points) if row.completed and np.isfinite(points) else None
    chip = _result_pill(res) or ("<span class='nb-pill live'>En juego</span>" if _live(row) else
                                 "<span class='nb-pill pick'>Línea a favor</span>")
    rate_title = (f"Picks así en partidos jugados de las dos temporadas: salieron {rate[0]} de {rate[1]} apostando a la "
                  "línea de apertura" if rate else "Sin historial")
    if row.completed:
        foot = f"Terminó con {points:.0f} puntos, contra la apertura de {tp.line_open:.1f}."
    else:
        better = "o menos" if tp.side > 0 else "o más"
        foot = (f"Tomalo solo si tu casa da {tp.line_open:.1f} {better} (la apertura), con cuota cerca de 1.90. "
                f"A {tp.line_now:.1f}, la línea de ahora, ya no hay ventaja.")
    return ("<div class='nb-pick'>"
            f"<div class='nb-pick-head'><span class='nb-top'><b>{row.date.tz_convert(tz):%H:%M}</b>Total</span>{chip}</div>"
            f"{_match(row)}<div class='nb-pick-what'>{_esc(tp.text())}</div>"
            "<div class='nb-pick-grid'>"
            f"<div><span>Apertura</span><b>{tp.line_open:.1f}</b></div>"
            f"<div><span>{'Cierre' if row.completed else 'Ahora'}</span><b>{tp.line_now:.1f}</b></div>"
            f"<div><span>Modelo</span><b>{tp.model:.1f}</b></div>"
            f"<div><span title='{_esc(rate_title)}'>Histórico</span><b>{_pct(rate)}</b></div>"
            f"</div><div class='nb-foot'>{foot}</div></div>")


def _winner_card(row, wp: nm.WinnerPick, rate: tuple | None, tz: str) -> str:
    side = "home" if wp.home else "away"
    odds = _num(getattr(row, f"ml_{side}"))
    res = None
    if row.completed and np.isfinite(_num(row.home_score)):
        res = 1 if (row.home_score > row.away_score) == wp.home else -1
    chip = _result_pill(res) or f"<span class='nb-pill pick'>{_esc(wp.tier)}</span>"
    rate_title = (f"Picks de este nivel en partidos jugados: salieron {rate[0]} de {rate[1]} (decían {rate[2]:.0%})"
                  if rate else "Sin historial")
    odds_html = f"{odds:.2f}" if np.isfinite(odds) else "—"
    return ("<div class='nb-pick'>"
            f"<div class='nb-pick-head'><span class='nb-top'><b>{row.date.tz_convert(tz):%H:%M}</b>Ganador</span>{chip}</div>"
            f"{_match(row)}<div class='nb-pick-what'>Gana {_esc(getattr(row, f'{side}_name'))}</div>"
            "<div class='nb-pick-grid c3'>"
            f"<div><span title='Lo menos entre la casa y el modelo'>Probabilidad</span><b>{wp.p:.0%}</b></div>"
            f"<div><span>Cuota justa</span><b>{wp.fair_odds:.2f}</b></div>"
            f"<div><span title='DraftKings'>Cuota casa</span><b>{odds_html}</b></div>"
            f"</div><div class='nb-foot'>Casa {wp.p_market:.0%} y modelo {wp.p_model:.0%}."
            + (f" <span title='{_esc(rate_title)}'>Los {wp.tier.lower()}s salieron {_pct(rate)}.</span>" if rate else "")
            + "</div></div>")


def _skipped_html(rows: list, tz: str) -> str:
    out = []
    for row, tp in rows:
        points = _num(row.home_score) + _num(row.away_score)
        res = tp.result(points) if row.completed and np.isfinite(points) else None
        status = f"<span class='nb-pill'>{STATUS_LABEL[tp.status]}</span>"
        out.append(f"<div class='nb-row'><span class='d'>{row.date.tz_convert(tz):%H:%M}</span>"
                   f"<span class='m'>{_esc(row.home_abbr)} vs {_esc(row.away_abbr)}<small>modelo {tp.model:.1f}</small></span>"
                   f"<span class='w'>{_esc(tp.text())} · {'cierre' if row.completed else 'ahora'} {tp.line_now:.1f}</span>"
                   f"<span class='r'>{_result_pill(res) or status}</span></div>")
    return f"<div class='nb-list'>{''.join(out)}</div>"


RECORD_ROWS = [(("Total", "a favor"), "Total, línea a favor (el pick)"), (("Total", "quieta"), "Total, línea quieta"),
               (("Total", "en contra"), "Total, línea en contra")] + \
              [((name, ""), f"Ganador, {name.lower()} ({low:.0%}+)") for name, low in nm.WINNER_TIERS]


def _record_table(summary: pd.DataFrame, rates: dict) -> str:
    seasons = sorted(summary["season"].unique())
    head = ("<tr><th>Pick</th>" + "".join(f"<th>{ns.season_label(s)}</th>" for s in seasons)
            + "<th>ROI</th></tr>")
    rows = []
    for key, label in RECORD_ROWS:
        if key not in rates:
            continue
        cells = []
        for s in seasons:
            g = summary[(summary["season"] == s) & (summary["kind"] == key[0]) & (summary["status"] == key[1])]
            cells.append(f"<td>{g['rate'].iloc[0]:.0%} <span class='nb-hide-sm'>({int(g['hits'].iloc[0])} de "
                         f"{int(g['n'].iloc[0])})</span></td>" if len(g) and g["n"].iloc[0] else "<td>—</td>")
        rows.append(f"<tr><td>{_esc(label)}</td>{''.join(cells)}<td>{rates[key][3]:+.0%}</td></tr>")
    return f"<table class='nb-table lead1'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"


def _recent_html(hist: pd.DataFrame) -> str:
    out = []
    for r in hist.itertuples():
        what = r.text if r.kind == "Total" else f"{r.text} · {r.kind.lower()} {r.p:.0%}"
        out.append(f"<div class='nb-row'><span class='d'>{_short_day(r.day)}</span>"
                   f"<span class='m'>{_esc(r.home_abbr)} {r.home_score:.0f}–{r.away_score:.0f} {_esc(r.away_abbr)}</span>"
                   f"<span class='w'>{_esc(what)}</span><span class='r'>{_result_pill(int(r.result))}</span></div>")
    return f"<div class='nb-list'>{''.join(out)}</div>"


def section_picks(tz: str, today: date) -> None:
    day = _pick_day(tz)
    with st.spinner("Buscando los partidos y ajustando el modelo…"):
        try:
            ctx = _context(day, today)
        except ns.NBASourceError as exc:
            st.markdown(f"<div class='nb-empty'>No se pudieron bajar los partidos de ESPN ({_esc(exc)}). "
                        "Probá de nuevo en un rato.</div>", unsafe_allow_html=True)
            return
    table, ratings, error = ctx["table"], ctx["ratings"], ctx["error"]
    games = table[table["day"] == pd.Timestamp(day)].sort_values(["date", "id"])
    games = games.reindex(columns=list(dict.fromkeys([*games.columns, *ns.ODDS_COLUMNS])))
    if games.empty:
        st.markdown(f"<div class='nb-empty'>No hay partidos de la NBA el {_long_date(day).lower()}. "
                    "Usá las flechas para ir a otro día.</div>", unsafe_allow_html=True)
        return
    if ratings is None:
        st.markdown(f"<div class='nb-empty'>No se pudo ajustar el modelo: {_esc(error)}</div>", unsafe_allow_html=True)
        return
    with st.spinner("Revisando cómo les fue a los picks en partidos ya jugados…"):
        try:
            hist = _pick_history(ns.season_of(today), today)
        except ns.NBASourceError:
            hist = nm.pick_history(pd.DataFrame(columns=["completed"]))
    summary = nm.pick_summary(hist)
    rates = _rates(summary)

    totals, winners = _day_picks(games, ctx["preds"])
    picks = [(row, tp) for row, tp in totals if tp.status == "a favor"]
    skipped = [(row, tp) for row, tp in totals if tp.status != "a favor"]
    no_odds = int(games["total"].isna().sum())
    extra = f" {len(picks)} pick{'' if len(picks) == 1 else 's'} de total y {len(winners)} de ganador."
    if no_odds:
        extra += f" {no_odds} sin cuotas de la casa todavía."
    _day_band(day, len(games), tz, extra)
    st.markdown("<div class='nb-note'><b>Total</b>: el modelo se separa 3 puntos o más de la línea de apertura de "
                "DraftKings <b>y la línea ya se movió hacia el modelo</b>. Sirve solo si tu casa todavía tiene la línea "
                "de apertura o una mejor: a la línea de ahora no hay ventaja. <b>Ganador</b>: favoritos en los que "
                "coinciden la casa y el modelo, para armar parlays. Nada de esto es una recomendación de apuesta."
                "</div>", unsafe_allow_html=True)

    fav = rates.get(("Total", "a favor"))
    _sec(f"Totales ({len(picks)})", f"En partidos jugados salieron {_pct(fav)} a la apertura" if fav else "")
    if picks:
        picks.sort(key=lambda x: (x[0].date, -x[1].edge))
        st.markdown(f"<div class='nb-picks'>{''.join(_total_card(r, tp, fav, tz) for r, tp in picks)}</div>",
                    unsafe_allow_html=True)
    elif no_odds == len(games):
        st.markdown("<div class='nb-empty'>Todavía no hay líneas de la casa para estos partidos. DraftKings suele "
                    "publicarlas el día anterior.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='nb-empty'>Ningún total cumple la regla en este día.</div>", unsafe_allow_html=True)

    if skipped:
        quiet, against = rates.get(("Total", "quieta")), rates.get(("Total", "en contra"))
        note = (f"Si la línea queda quieta salieron {_pct(quiet)}; en contra, {_pct(against)}" if quiet and against
                else "")
        _sec(f"Totales sin el mercado a favor ({len(skipped)})", note)
        st.markdown("<div class='nb-note'>El modelo se separa de la apertura, pero la línea no se movió hacia él. "
                    "No los juegues: el modelo solo ganó cuando el mercado terminó dándole la razón. Si más tarde la "
                    "línea se mueve hacia el modelo, pasan arriba.</div>", unsafe_allow_html=True)
        st.markdown(_skipped_html(sorted(skipped, key=lambda x: x[0].date), tz), unsafe_allow_html=True)

    tier_rates = [f"{name.lower()}s {_pct(rates.get((name, '')))}" for name in nm.TIER_NAMES if rates.get((name, ""))]
    _sec(f"Ganador ({len(winners)})", ("Salieron: " + ", ".join(tier_rates)) if tier_rates else "")
    if winners:
        winners.sort(key=lambda x: (-x[1].p, x[0].date))
        st.markdown("<div class='nb-picks'>" + "".join(_winner_card(r, wp, rates.get((wp.tier, "")), tz)
                                                       for r, wp in winners) + "</div>", unsafe_allow_html=True)
        st.markdown("<div class='nb-note'>Aciertan más o menos lo que dicen, pero a la cuota de la casa no dejan "
                    "ganancia (ver el ROI abajo): son para armar parlays, no para jugarlos solos.</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<div class='nb-empty'>Ningún favorito de 65% o más en el que coincidan la casa y el modelo.</div>",
                    unsafe_allow_html=True)

    if summary.empty:
        return
    _sec("Cómo les fue", "Partidos jugados; cada pick con el modelo de ese día")
    st.markdown(_record_table(summary, rates), unsafe_allow_html=True)
    st.markdown("<div class='nb-note' style='margin-top:10px'>Los totales se cuentan a la línea de apertura y a cuota "
                "−110 (1.91), y su estado sale de cómo se movió la línea hasta el cierre. Sacarle ese ROI pide conseguir "
                "la apertura cuando la línea ya se movió, o sea una casa más lenta que DraftKings: a la línea de cierre "
                "estos mismos picks quedan en 50%. Los ganadores, a la cuota de cierre de DraftKings.</div>",
                unsafe_allow_html=True)
    shown = hist[((hist["kind"] == "Total") & (hist["status"] == "a favor")) | hist["kind"].isin(nm.TIER_NAMES)]
    recent = shown[shown["day"] >= shown["day"].max() - pd.Timedelta(days=13)].sort_values(["date", "kind"],
                                                                                           ascending=[False, True])
    if not recent.empty:
        with st.expander(f"Picks de los últimos 14 días ({len(recent)})", icon=":material/history:"):
            tot = recent[(recent["kind"] == "Total") & (recent["result"] != 0)]
            win = recent[recent["kind"] != "Total"]
            st.markdown(f"<div class='nb-summary'>Totales: <b>{int((tot['result'] > 0).sum())} de {len(tot)}</b> · "
                        f"Ganador: <b>{int((win['result'] > 0).sum())} de {len(win)}</b></div>", unsafe_allow_html=True)
            st.markdown(_recent_html(recent), unsafe_allow_html=True)


def section_teams(tz: str, today: date) -> None:
    day = pd.Timestamp.now(tz=tz).date()
    ctx = _context(day, today)
    table, ratings, error = ctx["table"], ctx["ratings"], ctx["error"]
    if ratings is None:
        st.markdown(f"<div class='nb-empty'>No se pudo ajustar el modelo: {_esc(error)}</div>", unsafe_allow_html=True)
        return
    records = _records(table, day)
    names = {}
    for side in ("home", "away"):
        names.update(dict(zip(table[f"{side}_id"], zip(table[f"{side}_name"], table[f"{side}_abbr"]))))
    rows = []
    for tid in sorted(ratings.attack, key=ratings.net, reverse=True):
        name, abbr = names.get(tid, (tid, tid))
        w, l = records.get(tid, (0, 0))
        scores, allows = ratings.mean + ratings.attack[tid], ratings.mean + ratings.defense[tid]
        rows.append(f"<tr><td class='nb-hide-sm'>{len(rows) + 1}</td><td><div class='tm'>{_logo(abbr)}"
                    f"<span class='full'>{_esc(name)}</span><span class='short'>{_esc(abbr)}</span></div></td>"
                    f"<td>{w}-{l}</td><td>{scores:.1f}</td><td>{allows:.1f}</td>"
                    f"<td class='net'>{ratings.net(tid):+.1f}</td></tr>")
    st.markdown(f"<div class='nb-note'>Puntos por partido que el modelo espera de cada equipo contra un rival medio, en "
                f"cancha neutral y descansado, con lo jugado hasta el {_long_date(day).lower()}. La localía vale "
                f"{ratings.home:.1f} puntos de diferencia; jugar la segunda noche seguida, {ratings.b2b:+.1f} puntos "
                f"propios y {ratings.opp_b2b:+.1f} para el rival.</div>", unsafe_allow_html=True)
    st.markdown("<table class='nb-table'><thead><tr><th class='nb-hide-sm'>#</th><th>Equipo</th><th>Récord</th><th>Anota</th>"
                f"<th>Permite</th><th>Neto</th></tr></thead><tbody>{''.join(rows)}</tbody></table>",
                unsafe_allow_html=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _walk_forward(season: int, today: date) -> pd.DataFrame:
    """Pronósticos día a día de la temporada anterior y la actual (con la historia de la de antes), con las
    cuotas de DraftKings de cada partido jugado."""
    games = ns.fetch_seasons([season - 2, season - 1, season], today=today)
    box = _box(tuple(games.loc[games["completed"], "id"]))  # la misma ficha trae las cuotas de cierre
    recent = ns.with_past_odds(games[games["season"] >= season - 1])
    games = nm.add_rest(pd.concat([games[games["season"] < season - 1], recent], ignore_index=True)
                        .sort_values("date").reset_index(drop=True))
    wf = nm.walk_forward(games, [season - 1, season])
    b = npl.prepare_box(box, games)
    return npl.with_deltas(wf, npl.history_deltas(b, games, [season - 1, season]))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _evaluation(season: int, today: date) -> dict[int, dict]:
    """Modelo contra el cierre de DraftKings, por temporada y en total (clave 0)."""
    wf = _walk_forward(season, today)
    return {s: nm.evaluate(wf[wf["season"] == s]) for s in (season - 1, season)} | {0: nm.evaluate(wf)}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _pick_history(season: int, today: date) -> pd.DataFrame:
    return nm.pick_history(_walk_forward(season, today))


def _kpi(label: str, value: str, sub: str) -> str:
    return (f"<div class='nb-kpi'><div class='nb-kpi-label'>{label}</div><div class='nb-kpi-value'>{value}</div>"
            f"<div class='nb-kpi-sub'>{sub}</div></div>")


def section_performance(tz: str, today: date) -> None:
    season = ns.season_of(today)
    with st.spinner("Midiendo el modelo contra la casa (la primera vez baja la ficha de cada partido: un par de "
                    "minutos)…"):
        ev = _evaluation(season, today)
    total = ev[0]
    if not total.get("n"):
        st.markdown("<div class='nb-empty'>Todavía no hay partidos jugados con cuotas para medir el modelo.</div>",
                    unsafe_allow_html=True)
        return
    seasons = " y ".join(ns.season_label(s) for s in (season - 1, season) if ev[s].get("n"))
    n_games = f"{total['n']:,}".replace(",", ".")
    st.markdown(f"<div class='nb-note'>{n_games} partidos jugados de {seasons} con cuotas de cierre de DraftKings. "
                "Cada pronóstico del modelo se hizo solo con los partidos anteriores a ese día, y con las bajas de "
                "quién jugó de verdad (ESPN no guarda el reporte de lesionados de cada día: hoy el modelo usa el "
                "reporte, que puede cambiar hasta el inicio). Error típico: cuántos puntos se aleja la predicción "
                "del resultado real (menos es mejor).</div>", unsafe_allow_html=True)
    hits, bets = total["total_open_hits"], total["total_open_bets"]

    def without(key: str, fmt: str) -> str:
        return f"; sin las bajas, {format(total[key], fmt)}" if key in total else ""

    tiles = [
        _kpi("Diferencia de puntos", f"{total['margin_rmse_market']:.1f} / {total['margin_rmse_model']:.1f}",
             "Error típico de la casa (spread de cierre) / del modelo" + without("margin_rmse_base", ".1f")),
        _kpi("Total de puntos", f"{total['total_rmse_market']:.1f} / {total['total_rmse_model']:.1f}",
             "Error típico de la casa (total de cierre) / del modelo" + without("total_rmse_base", ".1f")),
        _kpi("Ganador", f"{total['winner_market']:.0%} / {total['winner_model']:.0%}",
             "Acertó el favorito de la casa / el del modelo" + without("winner_base", ".0%")),
        _kpi("Totales con la apertura", f"{hits / bets:.0%}" if bets else "—",
             f"{hits} de {bets} cuando el modelo se separa {nm.TOTAL_EDGE:.0f}+ puntos; a −110 hace falta 52.4%"),
    ]
    st.markdown(f"<div class='nb-kpis'>{''.join(tiles)}</div>", unsafe_allow_html=True)
    rows = []
    for s in (season - 1, season):
        e = ev[s]
        if not e.get("n"):
            continue
        tob = f"{e['total_open_hits']} de {e['total_open_bets']}" if e["total_open_bets"] else "—"
        rows.append(f"<tr><td>{ns.season_label(s)}</td><td>{e['n']}</td>"
                    f"<td>{e['margin_rmse_market']:.2f} / {e['margin_rmse_model']:.2f}</td>"
                    f"<td>{e['total_rmse_market']:.2f} / {e['total_rmse_model']:.2f}</td>"
                    f"<td class='nb-hide-sm'>{e['logloss_market']:.3f} / {e['logloss_model']:.3f}</td><td>{tob}</td></tr>")
    st.markdown("<table class='nb-table lead1'><thead><tr><th>Temporada</th><th>Partidos</th><th>Diferencia</th><th>Total</th>"
                "<th class='nb-hide-sm'>Log loss ganador</th><th>Totales apertura</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table>", unsafe_allow_html=True)
    st.markdown("<div class='nb-note' style='margin-top:12px'>En cada celda, primero la casa y después el modelo. "
                "Las bajas acercan el modelo a la casa en la diferencia y el ganador (en el total casi no cambian), "
                "pero la casa se sigue equivocando menos: el modelo solo agrega algo frente a la línea de <b>apertura</b> "
                "(se adelanta en parte a cómo se mueve), y en los totales esa ventaja es chica y puede ser suerte. "
                "Si tu casa abre las líneas antes que DraftKings, ahí es donde el modelo tiene más chances.</div>",
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Página
# ---------------------------------------------------------------------------

tz = _browser_tz()
today = pd.Timestamp.now(tz="America/New_York").date()
st.markdown("<div class='nb-head'><div class='nb-title'>NBA</div><div class='nb-sub'>Partidos del día con las cuotas "
            "de la casa sin margen, un modelo de equipos al lado (ataque, defensa, localía, cansancio y bajas) y picks "
            "medidos en partidos ya jugados.</div></div>",
            unsafe_allow_html=True)
view = st.segmented_control("Sección", VIEWS, default=VIEWS[0], key="nb_view", required=True,
                            label_visibility="collapsed")
if view == "Picks":
    section_picks(tz, today)
elif view == "Equipos":
    section_teams(tz, today)
elif view == "Rendimiento":
    section_performance(tz, today)
else:
    section_games(tz, today)
