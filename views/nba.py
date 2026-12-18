"""NBA — partidos del día con las cuotas de DraftKings como base y el modelo de equipos al lado.

Datos de ESPN (`src/nba_source.py`) y modelo de ataque/defensa por puntos con localía y
cansancio (`src/nba_model.py`). Medido contra el cierre de DraftKings en 1.463 partidos de
2025-26 y 2026-27, el modelo se equivoca más que la casa (ver la vista Rendimiento y el
README): por eso la probabilidad que se muestra primero es la de la casa sin margen, y el
modelo va como segunda opinión.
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
from src import nba_source as ns

LOGO = "https://a.espncdn.com/i/teamlogos/nba/500/{}.png"  # por abreviatura de ESPN en minúscula
VIEWS = ["Partidos", "Equipos", "Rendimiento"]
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
.nb-pill { display: inline-flex; align-items: center; font-size: .7rem; font-weight: 700; padding: 2px 8px; border-radius: 999px;
  background: var(--fc-surface-2); color: var(--fc-muted); border: 1px solid var(--fc-border); white-space: nowrap; }
.nb-pill.live { background: var(--fc-red-soft); color: var(--fc-red-ink); border-color: transparent; }
.nb-pill.tired { background: var(--fc-yellow-soft); color: var(--fc-yellow-ink); border-color: transparent; }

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


@st.cache_data(ttl=600, show_spinner=False)
def _context(day: date, today: date) -> tuple[pd.DataFrame, nm.Ratings | None, str]:
    """Tabla de partidos (temporada anterior y actual más los del día) con descanso, y ratings ajustados
    con lo jugado antes de `day`."""
    season = ns.season_of(day)
    table = _season_games((season - 1, season), today)
    day_games = _day_games(day)
    if not day_games.empty:
        table = pd.concat([table[~table["id"].isin(day_games["id"])], day_games], ignore_index=True)
    table = nm.add_rest(table.sort_values("date").reset_index(drop=True))
    try:
        ratings = nm.fit(table, pd.Timestamp(day), season)
    except ValueError as exc:
        return table, None, str(exc)
    return table, ratings, ""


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


def _game_html(row, ratings: nm.Ratings | None, records: dict, tz: str) -> str:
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
    if ratings is not None:
        pred = nm.predict(ratings, row.home_id, row.away_id, bool(row.neutral), bool(row.home_b2b), bool(row.away_b2b))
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
                     f"apertura ({opened:.1f}): se inclina por el {side}. Ver Rendimiento antes de apostarlo.</div>")
    return (f"<div class='nb-game'><div class='nb-top'><b>{when:%H:%M}</b>{status}{kind}{neutral}{tired}</div>{teams}"
            f"<div class='nb-grid'>{''.join(grid)}</div>{foot}</div>")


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
            table, ratings, error = _context(day, today)
        except ns.NBASourceError as exc:
            st.markdown(f"<div class='nb-empty'>No se pudieron bajar los partidos de ESPN ({_esc(exc)}). "
                        "Probá de nuevo en un rato.</div>", unsafe_allow_html=True)
            return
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
    st.markdown("<div class='nb-note'><b>Casa</b>: cuotas de DraftKings vía ESPN, sin el margen de la casa. "
                "<b>Modelo</b>: ataque y defensa de cada equipo con más peso a lo reciente, más localía y cansancio. "
                "En los partidos jugados, la casa le ganó al modelo (ver Rendimiento): tomá la casa como base y el "
                "modelo como segunda opinión.</div>", unsafe_allow_html=True)
    records = _records(table, day)
    cards = "".join(_game_html(row, ratings, records, tz) for row in games.itertuples())
    st.markdown(f"<div class='nb-games'>{cards}</div>", unsafe_allow_html=True)


def section_teams(tz: str, today: date) -> None:
    day = pd.Timestamp.now(tz=tz).date()
    table, ratings, error = _context(day, today)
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
def _evaluation(season: int, today: date) -> dict[int, dict]:
    """Pronósticos día a día de la temporada anterior y la actual (con la historia de la de antes) contra
    el cierre de DraftKings."""
    games = ns.fetch_seasons([season - 2, season - 1, season], today=today)
    recent = ns.with_past_odds(games[games["season"] >= season - 1])
    games = pd.concat([games[games["season"] < season - 1], recent], ignore_index=True)
    wf = nm.walk_forward(nm.add_rest(games.sort_values("date").reset_index(drop=True)), [season - 1, season])
    return {s: nm.evaluate(wf[wf["season"] == s]) for s in (season - 1, season)} | {0: nm.evaluate(wf)}


def _kpi(label: str, value: str, sub: str) -> str:
    return (f"<div class='nb-kpi'><div class='nb-kpi-label'>{label}</div><div class='nb-kpi-value'>{value}</div>"
            f"<div class='nb-kpi-sub'>{sub}</div></div>")


def section_performance(tz: str, today: date) -> None:
    season = ns.season_of(today)
    with st.spinner("Midiendo el modelo contra la casa (la primera vez baja las cuotas de cada partido)…"):
        ev = _evaluation(season, today)
    total = ev[0]
    if not total.get("n"):
        st.markdown("<div class='nb-empty'>Todavía no hay partidos jugados con cuotas para medir el modelo.</div>",
                    unsafe_allow_html=True)
        return
    seasons = " y ".join(ns.season_label(s) for s in (season - 1, season) if ev[s].get("n"))
    n_games = f"{total['n']:,}".replace(",", ".")
    st.markdown(f"<div class='nb-note'>{n_games} partidos jugados de {seasons} con cuotas de cierre de DraftKings. "
                "Cada pronóstico del modelo se hizo solo con los partidos anteriores a ese día. Error típico: cuántos "
                "puntos se aleja la predicción del resultado real (menos es mejor).</div>", unsafe_allow_html=True)
    hits, bets = total["total_open_hits"], total["total_open_bets"]
    tiles = [
        _kpi("Diferencia de puntos", f"{total['margin_rmse_market']:.1f} / {total['margin_rmse_model']:.1f}",
             "Error típico de la casa (spread de cierre) / del modelo"),
        _kpi("Total de puntos", f"{total['total_rmse_market']:.1f} / {total['total_rmse_model']:.1f}",
             "Error típico de la casa (total de cierre) / del modelo"),
        _kpi("Ganador", f"{total['winner_market']:.0%} / {total['winner_model']:.0%}",
             "Acertó el favorito de la casa / el del modelo"),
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
                "La casa se equivoca menos en todo: el modelo solo agrega algo frente a la línea de <b>apertura</b> "
                "(se adelanta en parte a cómo se mueve), y en los totales esa ventaja es chica y puede ser suerte. "
                "Si tu casa abre las líneas antes que DraftKings, ahí es donde el modelo tiene más chances.</div>",
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Página
# ---------------------------------------------------------------------------

tz = _browser_tz()
today = pd.Timestamp.now(tz="America/New_York").date()
st.markdown("<div class='nb-head'><div class='nb-title'>NBA</div><div class='nb-sub'>Partidos del día con las cuotas "
            "de la casa sin margen y un modelo de equipos al lado: ataque, defensa, localía y cansancio.</div></div>",
            unsafe_allow_html=True)
view = st.segmented_control("Sección", VIEWS, default=VIEWS[0], key="nb_view", required=True,
                            label_visibility="collapsed")
if view == "Equipos":
    section_teams(tz, today)
elif view == "Rendimiento":
    section_performance(tz, today)
else:
    section_games(tz, today)
