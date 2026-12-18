"""Fuente ESPN para la NBA: resultados, estadísticas de equipo y cuotas de DraftKings.

Usa el marcador público de ESPN
(`https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard`). Para la NBA,
`dates=AAAAMM&limit=1000` devuelve un mes completo (`dates=AAAA` corta en 1.000 partidos y
los rangos `AAAAMMDD-AAAAMMDD` dan error 400), así que una temporada son ~9 peticiones.
Cada partido trae el marcador, tiros de campo, triples, tiros libres, rebotes y
asistencias de cada equipo; los partidos por jugar traen las cuotas de DraftKings
(ganador, spread y total, de apertura y de cierre).

Las cuotas de los partidos ya jugados no están en el marcador: salen de la ficha de cada
partido (`summary?event=<id>`, bloque `pickcenter`), una petición por partido. ESPN las
guarda desde la temporada 2025-26 (en 2023-24 y 2024-25 no hay; medido en muestras de 30
partidos por temporada).

Las temporadas se nombran por el año en que terminan, como en ESPN: 2027 = 2026-27.
Caché en disco: los meses pasados no caducan; el mes en curso, a la hora.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.espn_source import HTTP_HEADERS, american_to_decimal
from src.utils import CONNECT_TIMEOUT_S, write_atomic

ESPN_NBA = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "nba_cache"
CACHE_VERSION = "v2"  # v2: sin partidos de las estrellas ni estadísticas de temporada
CURRENT_MONTH_TTL_S = 3600
SEASON_MONTHS = (10, 11, 12, 1, 2, 3, 4, 5, 6)  # de octubre a junio (finales)
# Tipos de temporada de ESPN: 1 pretemporada, 2 regular, 3 playoffs, 5 play-in. La pretemporada
# no entra (rotaciones de prueba y rivales de fuera de la NBA).
GAME_TYPES = {2: "Regular", 3: "Playoffs", 5: "Play-in"}
STAT_NAMES = {"fgm": "fieldGoalsMade", "fga": "fieldGoalsAttempted", "tpm": "threePointFieldGoalsMade",
              "tpa": "threePointFieldGoalsAttempted", "ftm": "freeThrowsMade", "fta": "freeThrowsAttempted",
              "reb": "rebounds", "ast": "assists"}
DROPPED_STATUS_WORDS = ("POSTPONED", "CANCELED", "CANCELLED", "SUSPENDED", "FORFEIT")
ODDS_COLUMNS = ("ml_home", "ml_away", "spread_home", "spread_home_odds", "spread_away_odds", "total", "over_odds",
                "under_odds", "spread_open", "total_open")
NBA_TEAM_IDS = {str(i) for i in range(1, 31)}  # los 30 equipos (los de las estrellas tienen otros ids)
_ODDS_LOCK = threading.Lock()


class NBASourceError(RuntimeError):
    """No se pudieron bajar los datos de ESPN."""


def season_of(day: date) -> int:
    """Temporada (año en que termina) a la que pertenece una fecha: de julio en adelante, la siguiente."""
    return day.year + 1 if day.month >= 7 else day.year


def season_label(season: int) -> str:
    return f"{season - 1}-{str(season)[-2:]}"


def _months(season: int) -> list[tuple[int, int]]:
    return [(season - 1 if m >= 7 else season, m) for m in SEASON_MONTHS]


def _get(session: requests.Session, resource: str, params: dict) -> dict:
    url = f"{ESPN_NBA}/{resource}"
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            resp = session.get(url, params=params, headers=HTTP_HEADERS, timeout=(CONNECT_TIMEOUT_S, 60))
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            time.sleep(2**attempt)
    raise NBASourceError(f"No se pudo descargar {url} {params}: {last_error}")


def _stat(competitor: dict, name: str) -> float | None:
    for s in competitor.get("statistics") or []:
        if s.get("name") == name:
            try:
                return float(s.get("displayValue"))
            except (TypeError, ValueError):
                return None
    return None


def _num(text) -> float:
    """"+4.5", "o212.5", "-117" → 4.5, 212.5, -117 (NaN si no hay número)."""
    if text is None:
        return np.nan
    try:
        return float(str(text).strip().lstrip("ou").replace("+", ""))
    except ValueError:
        return np.nan


def _side(node: dict | None) -> tuple[float, float]:
    """(línea, cuota decimal) de cierre de un lado de un mercado ({open, close}); si no hay cierre, la apertura."""
    node = node or {}
    for when in ("close", "open"):
        part = node.get(when) or {}
        if part.get("odds") is not None or part.get("line") is not None:
            return _num(part.get("line")), american_to_decimal(part.get("odds"))
    return np.nan, np.nan


def parse_odds(o: dict | None) -> dict | None:
    """Bloque de cuotas de ESPN (marcador o `pickcenter`) → dict plano con las de cierre de DraftKings:
    `ml_home`/`ml_away` (decimales), `spread_home` (línea del local: −4.5 = da 4.5 puntos) con sus cuotas y
    `total` con las de más/menos, más las líneas de apertura `spread_open`/`total_open`. None si no hay."""
    if not o:
        return None
    ml, ps, tot = o.get("moneyline") or {}, o.get("pointSpread") or {}, o.get("total") or {}
    spread_home, spread_home_odds = _side(ps.get("home"))
    _, spread_away_odds = _side(ps.get("away"))
    total_over, over_odds = _side(tot.get("over"))
    _, under_odds = _side(tot.get("under"))
    out = {
        "ml_home": _side(ml.get("home"))[1],
        "ml_away": _side(ml.get("away"))[1],
        "spread_home": spread_home,
        "spread_home_odds": spread_home_odds,
        "spread_away_odds": spread_away_odds,
        "total": total_over if np.isfinite(total_over) else _num(o.get("overUnder")),
        "over_odds": over_odds,
        "under_odds": under_odds,
        "spread_open": _num(((ps.get("home") or {}).get("open") or {}).get("line")),
        "total_open": _num(((tot.get("over") or {}).get("open") or {}).get("line")),
    }
    if not np.isfinite(out["ml_home"]):  # formato viejo: moneyLine americano en homeTeamOdds
        out["ml_home"] = american_to_decimal((o.get("homeTeamOdds") or {}).get("moneyLine"))
        out["ml_away"] = american_to_decimal((o.get("awayTeamOdds") or {}).get("moneyLine"))
    if not np.isfinite(out["spread_home"]) and o.get("spread") is not None:
        # `spread` viene en positivo; el signo lo da quién es el favorito
        fav_home = bool((o.get("homeTeamOdds") or {}).get("favorite"))
        out["spread_home"] = -abs(float(o["spread"])) if fav_home else abs(float(o["spread"]))
    if not any(np.isfinite(out[k]) for k in ("ml_home", "spread_home", "total")):
        return None
    return {k: (None if not np.isfinite(v) else float(v)) for k, v in out.items()}


def trim_event(event: dict) -> dict | None:
    """Evento de ESPN → dict compacto (None si se descarta: pretemporada, suspendido, sin dos equipos)."""
    season = event.get("season") or {}
    if season.get("type") not in GAME_TYPES:
        return None
    status = (event.get("status") or {}).get("type") or {}
    name = status.get("name", "")
    if any(word in name for word in DROPPED_STATUS_WORDS):
        return None
    comp = (event.get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    if "home" not in sides or "away" not in sides:
        return None
    if not all(str((sides[s].get("team") or {}).get("id")) in NBA_TEAM_IDS for s in ("home", "away")):
        return None  # partidos de las estrellas (equipos de conferencia o de los Rising Stars)
    done = bool(status.get("completed"))

    def side(c: dict) -> dict:
        team = c.get("team") or {}
        score = c.get("score")
        # antes del partido, las estadísticas del marcador son las de la temporada: solo se guardan las del partido
        return {"id": str(team.get("id")), "name": team.get("displayName") or team.get("name"),
                "abbr": team.get("abbreviation") or "",
                "score": float(score) if score not in (None, "") and done else None,
                **{k: (_stat(c, v) if done else None) for k, v in STAT_NAMES.items()}}

    odds_list = [o for o in comp.get("odds") or [] if o]
    return {"id": str(event.get("id")), "date": event.get("date"), "status": name,
            "completed": done, "season": season.get("year"),
            "type": GAME_TYPES[season["type"]], "neutral": bool(comp.get("neutralSite")),
            "home": side(sides["home"]), "away": side(sides["away"]),
            "odds": parse_odds(odds_list[0]) if odds_list else None}


def fetch_month(session: requests.Session, year: int, month: int, today: date | None = None,
                refresh: bool = False) -> list[dict]:
    """Partidos de un mes (los meses pasados se guardan sin caducidad; el actual, una hora)."""
    today = today or date.today()
    if (year, month) > (today.year, today.month):
        return []  # meses futuros: el calendario de un día por venir sale de `fetch_day`
    cache_file = CACHE_DIR / f"nba_{year}{month:02d}.{CACHE_VERSION}.json"
    past = (year, month) < (today.year, today.month)
    if not refresh and cache_file.exists():
        if past or time.time() - cache_file.stat().st_mtime < CURRENT_MONTH_TTL_S:
            return json.loads(cache_file.read_text(encoding="utf-8"))
    raw = _get(session, "scoreboard", {"dates": f"{year}{month:02d}", "limit": 1000}).get("events", [])
    events = [t for e in raw if (t := trim_event(e)) is not None]
    write_atomic(cache_file, json.dumps(events))
    return events


def fetch_day(session: requests.Session, day: date) -> list[dict]:
    """Partidos de un día (fecha de ESPN, hora de EE. UU.), sin caché: trae las cuotas al momento."""
    raw = _get(session, "scoreboard", {"dates": day.strftime("%Y%m%d")}).get("events", [])
    return [t for e in raw if (t := trim_event(e)) is not None]


def to_frame(events: list[dict]) -> pd.DataFrame:
    """Lista de partidos → una fila por partido con columnas home_* / away_* y las cuotas."""
    rows = []
    for e in events:
        row = {k: e[k] for k in ("id", "date", "status", "completed", "season", "type", "neutral")}
        for s in ("home", "away"):
            for k, v in e[s].items():
                row[f"{s}_{k}"] = v
        for k, v in (e.get("odds") or {}).items():
            row[k] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.drop_duplicates("id").sort_values(["date", "id"]).reset_index(drop=True)


def fetch_seasons(seasons: list[int], today: date | None = None, session: requests.Session | None = None,
                  refresh_current: bool = False) -> pd.DataFrame:
    """Todos los partidos (regular, play-in y playoffs) de esas temporadas, jugados y por jugar del mes en curso."""
    session = session or requests.Session()
    today = today or date.today()
    months = [ym for s in seasons for ym in _months(s)]
    with ThreadPoolExecutor(4) as ex:
        chunks = list(ex.map(lambda ym: fetch_month(session, *ym, today=today,
                                                    refresh=refresh_current and ym == (today.year, today.month)),
                             months))
    return to_frame([e for chunk in chunks for e in chunk])


def _summary_odds(data: dict) -> dict | None:
    picks = [p for p in data.get("pickcenter") or [] if p]
    draftkings = [p for p in picks if (p.get("provider") or {}).get("name") == "DraftKings"]
    return parse_odds((draftkings or picks or [None])[0])


# Línea de cada jugador en la ficha del partido (`boxscore.players`). Los que no jugaron quedan con 0 minutos.
PLAYER_FIELDS = ("athlete_id", "name", "starter", "min", "pts", "fgm", "fga", "ftm", "fta", "oreb", "dreb", "ast",
                 "stl", "blk", "tov", "pf", "pm")
_BOX_KEYS = {"min": "MIN", "pts": "PTS", "oreb": "OREB", "dreb": "DREB", "ast": "AST", "stl": "STL", "blk": "BLK",
             "tov": "TO", "pf": "PF", "pm": "+/-"}


def _made_att(text) -> tuple[float, float]:
    """"8-17" → (8, 17)."""
    try:
        made, att = str(text).split("-", 1)
        return float(made), float(att)
    except (TypeError, ValueError):
        return 0.0, 0.0


def parse_players(data: dict) -> dict[str, list[list]]:
    """Ficha de un partido → {id de equipo: [[campos de PLAYER_FIELDS], ...]}; vacío si no hay boxscore."""
    out = {}
    for team in (data.get("boxscore") or {}).get("players") or []:
        tid = str((team.get("team") or {}).get("id"))
        stats = (team.get("statistics") or [{}])[0]
        idx = {k: i for i, k in enumerate(stats.get("names") or stats.get("labels") or [])}
        rows = []
        for a in stats.get("athletes") or []:
            ath = a.get("athlete") or {}
            vals = a.get("stats") or []
            line = {k: 0.0 for k in PLAYER_FIELDS[3:]}
            if vals and not a.get("didNotPlay"):
                cell = {key: vals[i] for key, i in idx.items() if i < len(vals)}
                for field, key in _BOX_KEYS.items():
                    v = _num(cell.get(key))
                    line[field] = 0.0 if np.isnan(v) else v
                line["fgm"], line["fga"] = _made_att(cell.get("FG"))
                line["ftm"], line["fta"] = _made_att(cell.get("FT"))
            rows.append([str(ath.get("id")), ath.get("displayName") or "", int(bool(a.get("starter")))]
                        + [line[k] for k in PLAYER_FIELDS[3:]])
        if rows:
            out[tid] = rows
    return out


_CACHE_FILES = {"odds": "odds_nba.json", "players": "players_nba.json"}


def _fetch_details(event_ids: list[str], want: str, session: requests.Session | None = None, workers: int = 8,
                   progress=None) -> dict[str, dict | None]:
    """Datos de la ficha de partidos ya jugados (`want`: "odds" o "players"), una petición por partido. Cada
    ficha que se baja llena las dos cachés (sin caducidad: los partidos jugados no cambian); los que fallan se
    reintentan la próxima vez. `progress(hechos, total)` se llama cada tanto."""
    session = session or requests.Session()
    with _ODDS_LOCK:
        caches = {}
        for name, file in _CACHE_FILES.items():
            path = CACHE_DIR / file
            caches[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        missing = [e for e in dict.fromkeys(event_ids) if e not in caches[want]]

        def job(event_id: str):
            try:
                data = _get(session, "summary", {"event": event_id})
            except NBASourceError:
                return event_id, None
            return event_id, {"odds": _summary_odds(data), "players": parse_players(data)}

        chunk = 400
        for start in range(0, len(missing), chunk):
            with ThreadPoolExecutor(workers) as ex:
                for event_id, parts in ex.map(job, missing[start:start + chunk]):
                    if parts is not None:
                        for name, cache in caches.items():
                            cache[event_id] = parts[name]
            for name, file in _CACHE_FILES.items():
                write_atomic(CACHE_DIR / file, json.dumps(caches[name]))
            if progress:
                progress(min(start + chunk, len(missing)), len(missing))
    return {e: caches[want].get(e) for e in event_ids}


def fetch_past_odds(event_ids: list[str], session: requests.Session | None = None, workers: int = 8
                    ) -> dict[str, dict | None]:
    """Cuotas de cierre de partidos ya jugados, desde la ficha de cada uno."""
    return _fetch_details(event_ids, "odds", session, workers)


def fetch_box_scores(event_ids: list[str], session: requests.Session | None = None, workers: int = 8,
                     progress=None) -> dict[str, dict]:
    """Línea de cada jugador de partidos ya jugados: {partido: {equipo: [[PLAYER_FIELDS], ...]}}."""
    return {k: v for k, v in _fetch_details(event_ids, "players", session, workers, progress).items() if v}


def box_frame(box: dict[str, dict]) -> pd.DataFrame:
    """Salida de `fetch_box_scores` → una fila por jugador y partido (`id`, `team_id` y PLAYER_FIELDS)."""
    rows = [(event_id, team_id, *line) for event_id, teams in box.items() for team_id, lines in teams.items()
            for line in lines]
    df = pd.DataFrame(rows, columns=["id", "team_id", *PLAYER_FIELDS])
    return df.astype({k: float for k in PLAYER_FIELDS[3:]})


def fetch_rosters(session: requests.Session | None = None, workers: int = 6) -> dict[str, set[str]]:
    """Plantel actual de cada equipo (ids de ESPN de los jugadores), una petición por equipo. Los equipos que
    fallan quedan afuera del resultado."""
    session = session or requests.Session()

    def job(team_id: str):
        try:
            data = _get(session, f"teams/{team_id}/roster", {})
        except NBASourceError:
            return team_id, None
        return team_id, {str(a.get("id")) for a in data.get("athletes") or [] if a.get("id")}

    with ThreadPoolExecutor(workers) as ex:
        return {t: r for t, r in ex.map(job, sorted(NBA_TEAM_IDS, key=int)) if r}


def fetch_injuries(session: requests.Session | None = None) -> pd.DataFrame:
    """Reporte de lesionados de ESPN al momento: una fila por jugador con `team_id`, `athlete_id`, `name`,
    `status` ("Out" o "Day-To-Day"), `comment` (la nota corta, en inglés), `return_date` y `updated`."""
    session = session or requests.Session()
    rows = []
    for team in _get(session, "injuries", {}).get("injuries") or []:
        for inj in team.get("injuries") or []:
            ath = inj.get("athlete") or {}
            links = " ".join(link.get("href") or "" for link in ath.get("links") or [])
            athlete_id = links.split("/id/", 1)[1].split("/", 1)[0] if "/id/" in links else None
            if not athlete_id:
                continue
            rows.append({"team_id": str(team.get("id")), "athlete_id": athlete_id, "name": ath.get("displayName") or "",
                         "status": inj.get("status") or "", "comment": inj.get("shortComment") or "",
                         "return_date": (inj.get("details") or {}).get("returnDate"), "updated": inj.get("date")})
    return pd.DataFrame(rows, columns=["team_id", "athlete_id", "name", "status", "comment", "return_date", "updated"])


def with_past_odds(games: pd.DataFrame, session: requests.Session | None = None) -> pd.DataFrame:
    """Agrega las cuotas de cierre a los partidos jugados que no las traen (las del marcador quedan)."""
    done = games[games["completed"]]
    odds = {k: v for k, v in fetch_past_odds(done["id"].tolist(), session).items() if v}
    if not odds:
        return games
    past = pd.DataFrame.from_dict(odds, orient="index")
    out = games.set_index("id")
    for col in past.columns:
        values = past[col].astype(float)
        out[col] = out[col].astype(float).fillna(values) if col in out.columns else values
    return out.reset_index()
