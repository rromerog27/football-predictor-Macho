"""Partidos del día — predicciones automáticas para ~33 ligas y copas.

Página registrada en `app.py` (página de inicio). Lista los partidos de la
fecha elegida (en la zona horaria del navegador) de las competiciones
elegidas y muestra para cada uno la predicción del modelo de Poisson
(Dixon-Coles) de `src/match_model.py`, con las
probabilidades del mercado cuando ESPN publica cuotas. La sección "Analizar
un partido" corre el mismo modelo para cualquier cruce de una competición.

Cada competición se entrena una sola vez y queda en caché unas horas (la
primera visita tarda unos segundos por competición con partidos ese día);
predecir un partido es instantáneo. Este archivo solo presenta los datos: el
modelo vive en `src/match_model.py` y las fuentes en `src/competitions.py`.
"""

from __future__ import annotations

import html
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import requests
import streamlit as st

from src import backtest
from src import competitions as comps
from src import espn_source
from src import football_data_source as fd
from src import lineups
from src import match_model as mm
from src import corners_cards as cc
from src import market_picks as mp
from src import markets
from src import odds_compare as oc
from src import performance as perf
from src import value_history as vh
from src.utils import get_logger

logger = get_logger(__name__)

MODEL_TTL_S = 3 * 3600  # igual que la caché del año/temporada en curso: el modelo ve los resultados nuevos
DAY_TTL_S = 10 * 60
LINEUP_TTL_S = 5 * 60  # las alineaciones salen ~1 h antes del inicio: se vuelven a mirar cada 5 minutos
# Diferencia modelo − mercado que se señala: la media es ~5 puntos por resultado; 10 o más
# aparece en ~1 de cada 10 partidos (medido en una jornada de 39 partidos con cuotas).
VALUE_THRESHOLD = 0.10
TIMEZONES = [
    "Europe/Madrid", "Europe/London", "America/Mexico_City", "America/Bogota", "America/Lima",
    "America/Santiago", "America/Argentina/Buenos_Aires", "America/New_York", "UTC",
]
ORDERED_CODES = [c.code for region in comps.REGIONS for c in comps.COMPETITIONS if c.region == region]
ESPN_LOGO = "https://a.espncdn.com/i/teamlogos/soccer/500/{}.png"  # escudo por id de equipo de ESPN
WEEKDAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
WEEKDAYS_SHORT = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
MONTHS_SHORT = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre"]
HIGHLIGHTS = ["Más claros", "Más parejos", "Vs mercado", "XI confirmados"]
SORTS = ["Hora", "Liga", "Más claros"]
VIEWS = ["Partidos", "Picks", "Mercados", "Comparar", "Analizar", "Rendimiento"]
PICK_VIEWS = ["Resultado", "Otros mercados", "Parlays"]
COMPARE_PARAM = "partido"  # ?vista=comparar&partido=<clave>: abre Comparar con ese partido elegido
# La regla de los picks en el backtest de 29 competiciones (8.846 partidos con cuotas de cierre, octubre de 2026):
# (picks, proporción que ganó, ROI a cuota de cierre). Ver README.
PICKS_BACKTEST = (753, 0.737, 0.008)
N_HIGHLIGHTS = 4

PAGE_CSS = """
<style>
[data-testid="stAppViewContainer"] { background: var(--fc-bg); }
/* Barra 1X2: escala divergente local (azul) ↔ visitante (naranja) con empate neutro. Validados con el
   validador de paleta (CVD ΔE ≥ 24, contraste ≥ 3:1) en claro (#2a78d6/#eb6834 sobre blanco) y en oscuro
   (#3b82e8/#e8693a sobre la superficie oscura); el gris es el punto medio de cada modo. */
:root { --pd-home: #2a78d6; --pd-draw: #CBD5E1; --pd-away: #eb6834; --pd-ref: #8A93A0; }
:root[data-fc-theme="dark"] { --pd-home: #3b82e8; --pd-draw: #475569; --pd-away: #e8693a; --pd-ref: #97A2B3; }
@media (prefers-color-scheme: dark) {
  :root:not([data-fc-theme]) { --pd-home: #3b82e8; --pd-draw: #475569; --pd-away: #e8693a; --pd-ref: #97A2B3; }
}
/* --pd-ref: gris de contexto (el mercado en la calibración), separado del azul del modelo (validador: ΔE normal
   16.4 en claro y 17.1 en oscuro, contraste ≥ 3:1); además lleva marcadores huecos y etiqueta propia. */

/* -- Cabecera: el nombre de la página es discreto; lo grande es la fecha (banda .pd-day) -- */
.pd-head { display: flex; flex-direction: column; gap: 2px; margin-bottom: 12px; }
.pd-title { font-size: 1.5rem; font-weight: 800; letter-spacing: -.01em; line-height: 1.15; color: var(--fc-text); }
.pd-sub { color: var(--fc-muted); font-size: .9rem; line-height: 1.45; max-width: 62ch; }
/* Etiquetas en minúscula normal, pequeñas y quietas: las cifras son lo que se lee primero. */
.pd-label { font-size: .75rem; font-weight: 600; color: var(--fc-faint); }
.pd-note { font-size: .8rem; color: var(--fc-muted); line-height: 1.5; margin-bottom: 1rem; }
.pd-empty { border: 1px dashed var(--fc-border-strong); border-radius: var(--fc-radius); padding: 18px 20px;
  color: var(--fc-muted); font-size: .9rem; line-height: 1.5; background: var(--fc-surface); margin-bottom: 1rem; }
.pd-summary { font-size: .84rem; color: var(--fc-muted); margin: 2px 0 14px; }
.pd-summary b { color: var(--fc-text); font-weight: 700; }
.pd-section { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin: 18px 0 8px; }
.pd-section h3 { font-size: 1.125rem; font-weight: 700; color: var(--fc-text); margin: 0; padding: 0; letter-spacing: -.005em; }

/* -- Banda de la fecha: césped cortado en franjas, el día en letra angosta y gruesa como en un marcador.
   Es el único elemento llamativo de la página; el resto queda plano y quieto. -- */
.pd-day { border-radius: var(--fc-radius); padding: 16px 20px 14px; margin: 6px 0 20px; color: #fff;
  background: repeating-linear-gradient(90deg, var(--fc-pitch-a) 0 48px, var(--fc-pitch-b) 48px 96px); }
.pd-day-date { font-size: clamp(2.1rem, 4.4vw, 3rem); font-weight: 800; font-stretch: 68%; line-height: 1;
  letter-spacing: -.005em; }
.pd-day-meta { font-size: .9rem; line-height: 1.45; margin-top: 8px; color: rgba(255, 255, 255, .88); max-width: 70ch; }

/* -- Secciones de la página: la elegida va llena de verde, para distinguirla de los filtros de abajo -- */
.st-key-pd_view button[aria-checked="true"] { background: var(--fc-brand) !important; border-color: var(--fc-brand) !important;
  color: var(--fc-on-brand) !important; }
.st-key-pd_view button[aria-checked="true"] p { color: var(--fc-on-brand) !important; font-weight: 700; }

/* -- Controles: fecha (‹ ›), buscador y ligas en una fila que se reparte en el móvil -- */
.st-key-pd_controls { gap: 8px; }
.st-key-pd_controls [data-testid="stDateInput"] { min-width: 150px; }

/* -- Escudos (ESPN); si la imagen no carga, se ven las iniciales (::before de la imagen rota) -- */
.pd-crest { width: 22px; height: 22px; flex: none; object-fit: contain; position: relative; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center; }
.pd-crest::before { content: attr(data-i); position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; border-radius: 50%; background: var(--fc-surface-2); border: 1px solid var(--fc-border);
  color: var(--fc-muted); font-size: .55rem; font-weight: 800; letter-spacing: -.02em; }
span.pd-crest { background: var(--fc-surface-2); border: 1px solid var(--fc-border); color: var(--fc-muted);
  font-size: .55rem; font-weight: 800; }

/* -- Barra 1X2: segmentos separados por 2px de superficie, extremos redondeados a 4px -- */
.pd-bar { display: flex; gap: 2px; height: 8px; }
.pd-bar i { display: block; height: 100%; min-width: 3px; }
.pd-bar i:first-child { border-radius: 4px 0 0 4px; }
.pd-bar i:last-child { border-radius: 0 4px 4px 0; }
.pd-legend { display: flex; justify-content: space-between; gap: 6px; font-size: .78rem; color: var(--fc-muted);
  font-variant-numeric: tabular-nums; margin-top: 6px; }
.pd-legend span { display: inline-flex; align-items: center; gap: 5px; white-space: nowrap; }
.pd-legend b { color: var(--fc-text); font-weight: 700; }
.pd-sw { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }

/* -- Píldoras -- */
.pd-pill { display: inline-flex; align-items: center; gap: 4px; font-size: .68rem; font-weight: 700; letter-spacing: .02em;
  padding: 3px 9px; border-radius: 999px; white-space: nowrap; max-width: 100%; overflow: hidden; text-overflow: ellipsis;
  background: var(--fc-surface-2); color: var(--fc-muted); border: 1px solid var(--fc-border); }
.pd-pill.ok { background: var(--fc-green-soft); color: var(--fc-green-ink); border-color: color-mix(in srgb, var(--fc-green) 25%, transparent); }
.pd-pill.miss { background: var(--fc-red-soft); color: var(--fc-red-ink); border-color: color-mix(in srgb, var(--fc-red) 25%, transparent); }
.pd-pill.pick { background: var(--fc-blue-soft); color: var(--fc-blue-ink); border-color: color-mix(in srgb, var(--fc-blue) 25%, transparent); }
.pd-pill.val { background: var(--fc-yellow-soft); color: var(--fc-yellow-ink);
  border-color: color-mix(in srgb, var(--fc-yellow) 30%, transparent); }
.pd-pill.live { background: var(--fc-red-soft); color: var(--fc-red-ink); border-color: transparent; }
.pd-pill.val.bad { background: var(--fc-red-soft); color: var(--fc-red-ink);
  border-color: color-mix(in srgb, var(--fc-red) 25%, transparent); }
.pd-pill.val.good { background: var(--fc-green-soft); color: var(--fc-green-ink);
  border-color: color-mix(in srgb, var(--fc-green) 25%, transparent); }
/* -- Historial del valor: cómo salió apostar este tipo de valor en la liga -- */
.pd-vh { font-size: .74rem; color: var(--fc-muted); margin: 4px 0 0; line-height: 1.35; }
.pd-vh.bad { color: var(--fc-red-ink); }
.pd-vh.good { color: var(--fc-green-ink); }
.pd-mkt .pd-vh { flex-basis: 100%; margin-top: 2px; }

/* -- Destacados -- */
.pd-hl { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 6px; }
.pd-hl-card { display: block; text-decoration: none !important; background: var(--fc-surface); border: 1px solid var(--fc-border);
  border-radius: var(--fc-radius); padding: 12px 14px; color: var(--fc-text) !important;
  transition: border-color var(--fc-ease); min-width: 0; }
.pd-hl-card:hover { border-color: var(--fc-border-strong); }
.pd-hl-card:focus-visible { outline: 2px solid var(--fc-brand); outline-offset: 2px; }
.pd-hl-top { font-size: .78rem; color: var(--fc-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pd-hl-top b { color: var(--fc-text); font-weight: 700; font-variant-numeric: tabular-nums; margin-right: 6px; }
.pd-hl-teams { display: flex; flex-direction: column; gap: 4px; margin: 8px 0 10px; }
.pd-hl-team { display: flex; align-items: center; gap: 8px; font-size: .88rem; font-weight: 700; min-width: 0; }
.pd-hl-team span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-stretch: 92%; }
.pd-hl-main { display: flex; align-items: baseline; gap: 8px; margin-bottom: 8px; min-width: 0; }
.pd-hl-main b { font-size: 2.1rem; font-weight: 800; font-stretch: 72%; line-height: 1; font-variant-numeric: tabular-nums;
  white-space: nowrap; }
.pd-hl-main span { font-size: .78rem; color: var(--fc-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pd-hl-foot { font-size: .72rem; color: var(--fc-muted); margin-top: 6px; font-variant-numeric: tabular-nums; }

/* -- Rendimiento y picks: tarjetas de cifras -- */
.pd-kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 6px; }
.pd-kpi { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  box-shadow: var(--fc-shadow); padding: 12px 14px; min-width: 0; }
.pd-kpi-label { font-size: .76rem; color: var(--fc-muted); font-weight: 600; }
.pd-kpi-value { font-size: 2.1rem; font-weight: 800; font-stretch: 72%; color: var(--fc-text); line-height: 1.05;
  margin-top: 4px; font-variant-numeric: tabular-nums; }
.pd-kpi-sub { font-size: .74rem; color: var(--fc-muted); margin-top: 4px; line-height: 1.45; }

/* -- Calibración: el modelo (azul) contra el mercado (gris) y la diagonal perfecta -- */
.pd-card { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  box-shadow: var(--fc-shadow); padding: 14px 16px; }
.pd-cal-legend { display: flex; gap: 6px 16px; flex-wrap: wrap; font-size: .76rem; color: var(--fc-muted); margin-bottom: 4px; }
.pd-cal-legend span { display: inline-flex; align-items: center; gap: 6px; }
.pd-key { width: 18px; height: 2px; border-radius: 1px; display: inline-block; }
.pd-cal-svg { width: 100%; height: auto; display: block; }
.pd-mini { width: 100%; border-collapse: collapse; font-size: .8rem; font-variant-numeric: tabular-nums; }
.pd-mini th { text-align: right; font-size: .75rem; font-weight: 600; color: var(--fc-faint); padding: 0 0 6px;
  border-bottom: 1px solid var(--fc-border); }
.pd-mini th:first-child, .pd-mini td:first-child { text-align: left; }
.pd-mini td { text-align: right; padding: 6px 0; border-bottom: 1px solid var(--fc-border); color: var(--fc-text); }
.pd-mini td small { color: var(--fc-muted); font-size: .72rem; }
.pd-mini tr:last-child td { border-bottom: none; }

/* -- Picks: favorito claro del modelo con cuota, mercado y valor -- */
.pd-picks { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; margin-bottom: 6px; }
.pd-pick-card { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  box-shadow: var(--fc-shadow); padding: 12px 14px; min-width: 0; }
.pd-pick-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.pd-pick-what { font-size: 1.35rem; font-weight: 800; font-stretch: 82%; line-height: 1.15; color: var(--fc-text);
  margin: 4px 0 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pd-pick-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; border-top: 1px solid var(--fc-border);
  padding-top: 10px; }
.pd-pick-grid span { display: block; font-size: .75rem; font-weight: 600; color: var(--fc-faint); }
.pd-pick-grid b { font-size: 1.2rem; font-weight: 800; font-stretch: 85%; color: var(--fc-text); font-variant-numeric: tabular-nums; }

/* -- Mercados: goles, córners y tarjetas con probabilidad y cuota justa -- */
.pd-mk-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 6px; }
.pd-mk-card { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  box-shadow: var(--fc-shadow); padding: 12px 14px; min-width: 0; }
.pd-mk-title { font-size: 1rem; font-weight: 700; color: var(--fc-text); }
.pd-mk-sub { font-size: .74rem; color: var(--fc-muted); margin: 2px 0 4px; line-height: 1.4; }
.pd-mk-label { font-size: .8rem; font-weight: 700; color: var(--fc-muted); margin: 12px 0 2px; }
.pd-mk { width: 100%; border-collapse: collapse; font-size: .8rem; font-variant-numeric: tabular-nums; table-layout: fixed;
  border: none; margin: 0; }
.pd-mk th, .pd-mk td, .pd-mini th, .pd-mini td { border-left: none; border-right: none; }
.pd-mk th { border-top: none; border-bottom: none; }
.pd-mk th { font-size: .72rem; font-weight: 600; color: var(--fc-faint); text-align: right; padding: 2px 0 4px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pd-mk th:first-child, .pd-mk td:first-child { text-align: left; }
.pd-mk td { text-align: right; padding: 5px 0; border-top: 1px solid var(--fc-border); color: var(--fc-text);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pd-mk td:first-child { color: var(--fc-muted); }
.pd-mk td small { color: var(--fc-faint); font-size: .68rem; margin-left: 4px; }
.pd-mk.stack td small { display: block; margin: 1px 0 0; line-height: 1.1; }
.pd-mk td.hot { font-weight: 800; }
.pd-mk td.hot span { background: var(--fc-blue-soft); color: var(--fc-blue-ink); border-radius: 4px; padding: 1px 4px; }
.pd-mk-empty { font-size: .8rem; color: var(--fc-muted); line-height: 1.5; margin-top: 6px; }
.pd-mk-hl { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 6px; }
.pd-mk-hl .pd-mk-card { padding: 10px 0 4px; }
.pd-mk-hl .pd-mk-title { padding: 0 14px 6px; }
.pd-mk-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px 10px; align-items: center;
  padding: 7px 14px; border-top: 1px solid var(--fc-border); }
.pd-mk-row .what { font-size: .84rem; font-weight: 700; color: var(--fc-text); min-width: 0; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.pd-mk-row .match { grid-column: 1; font-size: .72rem; color: var(--fc-muted); min-width: 0; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.pd-mk-row .p { grid-row: 1 / span 2; grid-column: 2; text-align: right; font-weight: 800; font-size: .95rem;
  font-variant-numeric: tabular-nums; color: var(--fc-text); }
.pd-mk-row .p small { display: block; font-size: .68rem; font-weight: 600; color: var(--fc-faint); }

/* -- Parlays: patas con hora, partido y probabilidad; pie con el total -- */
.pd-parlays { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 6px; }
.pd-parlay { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  box-shadow: var(--fc-shadow); min-width: 0; display: flex; flex-direction: column; }
.pd-parlay-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; padding: 12px 14px 8px; }
.pd-parlay-head b { font-size: 1rem; font-weight: 800; color: var(--fc-text); }
.pd-parlay-head span { font-size: .72rem; color: var(--fc-muted); }
.pd-parlay-leg { display: grid; grid-template-columns: 44px minmax(0, 1fr) auto; gap: 2px 10px; align-items: center;
  padding: 8px 14px; border-top: 1px solid var(--fc-border); }
.pd-parlay-leg .t { font-size: .72rem; color: var(--fc-muted); font-variant-numeric: tabular-nums; grid-row: 1 / span 2; }
.pd-parlay-leg .what { font-size: .84rem; font-weight: 700; color: var(--fc-text); min-width: 0; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.pd-parlay-leg .match { grid-column: 2; font-size: .72rem; color: var(--fc-muted); min-width: 0; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.pd-parlay-leg .p { grid-column: 3; grid-row: 1 / span 2; font-weight: 800; font-size: .92rem; color: var(--fc-text);
  font-variant-numeric: tabular-nums; text-align: right; }
.pd-parlay-foot { margin-top: auto; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px;
  border-top: 1px solid var(--fc-border); padding: 10px 14px 12px; background: var(--fc-surface-2);
  border-radius: 0 0 var(--fc-radius) var(--fc-radius); }
.pd-parlay-foot span { display: block; font-size: .75rem; font-weight: 600; color: var(--fc-faint); }
.pd-parlay-foot b { font-size: 1.2rem; font-weight: 800; font-stretch: 85%; color: var(--fc-text); font-variant-numeric: tabular-nums; }

/* -- Analizar: escudos grandes, cara a cara, últimos partidos e historial entre ellos -- */
.pd-crest.lg { width: 32px; height: 32px; }
.pd-crest.lg::before, span.pd-crest.lg { font-size: .7rem; }
.pd-team-name.crested { display: flex; align-items: center; gap: 10px; }
.pd-team.away .pd-team-name.crested { flex-direction: row-reverse; }
.pd-cmp-head, .pd-cmp-row { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr) minmax(0, 1fr);
  align-items: center; gap: 10px; }
.pd-cmp-head { padding-bottom: 10px; border-bottom: 1px solid var(--fc-border); font-size: .84rem; font-weight: 800;
  color: var(--fc-text); }
.pd-cmp-head > span { display: flex; align-items: center; gap: 8px; min-width: 0; }
.pd-cmp-head > span:last-child { flex-direction: row-reverse; text-align: right; }
.pd-cmp-head b { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pd-cmp-row { padding: 7px 0; border-bottom: 1px solid var(--fc-border); font-variant-numeric: tabular-nums; }
.pd-cmp-row:last-child { border-bottom: none; }
.pd-cmp-l { text-align: center; font-size: .74rem; color: var(--fc-muted); line-height: 1.3; }
.pd-cmp-v { font-size: .92rem; color: var(--fc-muted); }
.pd-cmp-v:last-child { text-align: right; }
.pd-cmp-v.best { color: var(--fc-text); font-weight: 800; }
.pd-rec-title { display: flex; align-items: center; gap: 8px; padding: 10px 14px; border-bottom: 1px solid var(--fc-border);
  font-size: .86rem; font-weight: 800; color: var(--fc-text); }
.pd-rec-title small { font-weight: 500; color: var(--fc-muted); }
.pd-rec-row { display: grid; grid-template-columns: 68px 22px minmax(0, 1fr) 62px 72px; gap: 8px; align-items: center;
  padding: 7px 14px; border-bottom: 1px solid var(--fc-border); font-size: .82rem; color: var(--fc-text); }
.pd-rec-row:last-child { border-bottom: none; }
.pd-rec-row.head { font-size: .72rem; font-weight: 600; color: var(--fc-faint);
  padding-top: 6px; padding-bottom: 6px; background: var(--fc-surface-2); white-space: nowrap; }
.pd-rec-venue { font-size: .7rem; font-weight: 700; color: var(--fc-muted); text-align: center; }
.pd-rec-opp { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pd-rec-res { display: flex; align-items: center; gap: 6px; font-weight: 700; font-variant-numeric: tabular-nums; }
.pd-rec-xg { text-align: right; color: var(--fc-muted); font-variant-numeric: tabular-nums; }

/* -- Historial: últimos partidos con el pronóstico y si acertó -- */
.pd-hist { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  box-shadow: var(--fc-shadow); overflow: hidden; }
.pd-hist-row { display: grid; grid-template-columns: 84px minmax(0, 1fr) minmax(130px, auto) 74px; gap: 12px;
  align-items: center; padding: 9px 16px; border-bottom: 1px solid var(--fc-border); font-size: .86rem; }
.pd-hist-row:last-child { border-bottom: none; }
.pd-hist-date { color: var(--fc-muted); font-size: .78rem; white-space: nowrap; }
.pd-hist-match { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--fc-text); }
.pd-hist-match .sc { font-weight: 800; font-variant-numeric: tabular-nums; margin: 0 6px; }
.pd-hist-pick { justify-self: end; }
.pd-hist-res { justify-self: end; }

/* -- Tabla de partidos: cada fila se despliega con el análisis -- */
.pd-table { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  box-shadow: var(--fc-shadow); overflow: hidden; }
.pd-cols, .pd-row > summary { display: grid; align-items: center; gap: 14px;
  grid-template-columns: 86px minmax(0, 1.5fr) minmax(170px, 1fr) 52px minmax(120px, .8fr) 18px; padding: 10px 16px; }
.pd-cols { font-size: .75rem; font-weight: 600; color: var(--fc-faint);
  border-bottom: 1px solid var(--fc-border); padding-top: 9px; padding-bottom: 9px; background: var(--fc-surface-2); }
.pd-cols .pd-c-probs { display: grid; grid-template-columns: repeat(3, 1fr); text-align: center; }
.pd-group { padding: 8px 16px; font-size: .85rem; font-weight: 700; color: var(--fc-text); background: var(--fc-surface-2);
  border-bottom: 1px solid var(--fc-border); }
.pd-row { border-bottom: 1px solid var(--fc-border); }
.pd-row:last-child { border-bottom: 0; }
.pd-row > summary { cursor: pointer; list-style: none; transition: background-color var(--fc-ease); }
.pd-row > summary::-webkit-details-marker { display: none; }
.pd-row > summary:hover { background: color-mix(in srgb, var(--fc-brand) 4%, transparent); }
.pd-row > summary:focus-visible { outline: 2px solid var(--fc-brand); outline-offset: -2px; }
.pd-row[open] > summary { background: color-mix(in srgb, var(--fc-brand) 7%, transparent); }
.pd-row:target > summary { box-shadow: inset 3px 0 0 var(--fc-brand); }
.pd-r-time { font-variant-numeric: tabular-nums; line-height: 1.25; min-width: 0; }
.pd-r-time b { display: block; font-size: .9rem; color: var(--fc-text); font-weight: 700; }
.pd-r-time span { display: block; font-size: .66rem; color: var(--fc-faint); white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.pd-r-teams { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.pd-r-team { display: flex; align-items: center; gap: 8px; min-width: 0; font-size: .9rem; color: var(--fc-text); }
.pd-r-team span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-stretch: 92%; }
.pd-r-team em { font-style: normal; font-weight: 800; margin-left: auto; font-variant-numeric: tabular-nums; }
.pd-r-team.win span { font-weight: 700; }
.pd-r-probs { min-width: 0; }
.pd-r-nums { display: grid; grid-template-columns: repeat(3, 1fr); text-align: center; font-size: .86rem;
  font-variant-numeric: tabular-nums; color: var(--fc-muted); margin-bottom: 5px; }
.pd-r-nums b { color: var(--fc-text); font-weight: 800; }
.pd-r-over { font-size: .86rem; font-variant-numeric: tabular-nums; color: var(--fc-text); text-align: right; }
.pd-r-pick { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 4px; min-width: 0; }
.pd-r-pick .pd-pill { display: inline-block; }
.pd-chev { color: var(--fc-faint); font-size: .8rem; transition: transform var(--fc-ease); text-align: right; }
.pd-row[open] .pd-chev { transform: rotate(90deg); }
.pd-r-body { padding: 4px 16px 16px; border-top: 1px dashed var(--fc-border); }
.pd-r-body .pd-detail { max-width: 760px; }
.pd-r-market { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; font-size: .78rem; color: var(--fc-muted);
  margin: 10px 0 2px; font-variant-numeric: tabular-nums; }
.pd-r-market b { color: var(--fc-text); }

/* -- Tarjeta (sección "Analizar un partido") -- */
[class*="st-key-pd_card_"] { background: var(--fc-surface); border: 1px solid var(--fc-border); border-radius: var(--fc-radius);
  box-shadow: var(--fc-shadow); padding: 14px 16px 4px; gap: 4px; }
.st-key-pd_manual_form, .st-key-pd_perf_form { background: var(--fc-surface); border: 1px solid var(--fc-border);
  border-radius: var(--fc-radius); box-shadow: var(--fc-shadow); padding: 14px 16px 6px; }
.pd-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }
.pd-time { font-size: .8rem; font-weight: 700; color: var(--fc-text); font-variant-numeric: tabular-nums; }
.pd-teams { display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr); align-items: center; gap: 8px;
  margin-bottom: 12px; }
.pd-team { min-width: 0; }
.pd-team.away { text-align: right; }
.pd-team-name { font-size: 1rem; font-weight: 700; color: var(--fc-text); line-height: 1.2; overflow-wrap: anywhere; }
.pd-team-xg { font-size: .74rem; color: var(--fc-muted); margin-top: 2px; font-variant-numeric: tabular-nums; }
.pd-score { font-size: 1.75rem; font-weight: 800; font-stretch: 72%; color: var(--fc-text); font-variant-numeric: tabular-nums;
  white-space: nowrap; }
.pd-vs { font-size: .8rem; font-weight: 600; color: var(--fc-faint); }
.pd-markets { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin: 12px 0; }
.pd-market { background: var(--fc-surface-2); border-radius: var(--fc-radius-sm); padding: 7px 9px; min-width: 0; }
.pd-market span { display: block; font-size: .72rem; font-weight: 600; color: var(--fc-muted); white-space: nowrap; }
.pd-market b { display: block; font-size: .98rem; color: var(--fc-text); font-variant-numeric: tabular-nums; }
.pd-mkt { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; font-size: .76rem; color: var(--fc-muted);
  font-variant-numeric: tabular-nums; margin: -2px 0 12px; }
.pd-mkt b { color: var(--fc-text); font-weight: 700; }
.pd-mkt .pd-label { margin-right: 2px; }
.pd-mkt .pd-pill.val { margin-left: auto; }
.pd-warn { font-size: .74rem; color: var(--fc-yellow-ink); margin: -4px 0 10px; }
.pd-info { font-size: .74rem; color: var(--fc-muted); margin: -4px 0 10px; }

/* -- Análisis (dentro de la fila o junto a la tarjeta) -- */
.pd-detail { font-size: .82rem; color: var(--fc-muted); line-height: 1.5; }
.pd-detail table { width: 100%; border-collapse: collapse; margin: 8px 0 10px; font-variant-numeric: tabular-nums; }
.pd-detail th { text-align: left; font-weight: 600; color: var(--fc-faint); font-size: .75rem;
  padding: 4px 4px 4px 0; border-bottom: 1px solid var(--fc-border); }
.pd-detail td { padding: 5px 4px 5px 0; border-bottom: 1px solid var(--fc-border); color: var(--fc-text); }
.pd-detail th:not(:first-child), .pd-detail td:not(:first-child) { text-align: right; }
.pd-ts { padding: 6px 0 8px; border-bottom: 1px solid var(--fc-border); margin-bottom: 8px; }
.pd-ts-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.pd-ts-head b { color: var(--fc-text); font-weight: 700; }
.pd-ts-meta { display: flex; flex-wrap: wrap; gap: 2px 12px; margin-top: 4px; font-size: .78rem; font-variant-numeric: tabular-nums; }
.pd-ts-meta span { white-space: nowrap; }
.pd-form { display: inline-flex; gap: 3px; }
.pd-form i { font-style: normal; font-size: .66rem; font-weight: 800; width: 17px; height: 17px; border-radius: 4px;
  display: inline-flex; align-items: center; justify-content: center; }
.pd-form .G { background: var(--fc-green-soft); color: var(--fc-green-ink); }
.pd-form .E { background: var(--fc-surface-2); color: var(--fc-muted); }
.pd-form .P { background: var(--fc-red-soft); color: var(--fc-red-ink); }
.pd-detail a { color: var(--fc-brand); font-weight: 600; text-decoration: none; }
.pd-detail a:hover { text-decoration: underline; }
/* -- Acceso directo al comparador desde un partido -- */
.pd-act { display: inline-flex; align-items: center; margin-top: 12px; padding: 8px 14px; border-radius: var(--fc-radius-sm);
  font-size: .85rem; font-weight: 700; color: var(--fc-brand-ink) !important; background: transparent;
  border: 1px solid var(--fc-brand); text-decoration: none !important; transition: background-color var(--fc-ease); }
.pd-act:hover { background: var(--fc-brand-soft); }
.pd-act:focus-visible { outline: 2px solid var(--fc-brand); outline-offset: 2px; }

/* -- Móvil: cada fila en dos líneas (hora · equipos · pronóstico / barra · over) y destacados deslizables -- */
@media (max-width: 760px) {
  .pd-day { padding: 14px 16px 12px; margin-bottom: 16px; }
  .pd-day-meta { font-size: .85rem; }
  .pd-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .pd-kpi-value { font-size: 1.45rem; }
  .pd-hist-row { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: "date res" "match match" "pick pick";
    gap: 4px 10px; padding: 10px 14px; }
  .pd-hist-row > .pd-hist-match { grid-area: match; } .pd-hist-row > .pd-hist-res { grid-area: res; }
  .pd-hist-row > .pd-hist-date { grid-area: date; }
  .pd-hist-row > .pd-hist-pick { grid-area: pick; justify-self: start; max-width: 100%; }
  .pd-rec-row { grid-template-columns: 58px 14px minmax(0, 1fr) 56px 54px; gap: 6px; padding: 7px 12px; font-size: .8rem; }
  .pd-rec-row .pd-hist-date { font-size: .72rem; }
  .st-key-pd_view button { padding-left: 9px; padding-right: 9px; }
  .st-key-pd_view button p { font-size: .8rem; }
  /* pestañas en una sola fila que se desliza de lado, en lugar de partirse en dos */
  .st-key-pd_view, .st-key-pd_hl, .st-key-pd_pick_kind, .st-key-pd_sort { width: 100% !important; max-width: 100%; }
  .st-key-pd_view [role="radiogroup"], .st-key-pd_hl [role="radiogroup"], .st-key-pd_pick_kind [role="radiogroup"],
  .st-key-pd_sort [role="radiogroup"] { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none;
    -webkit-overflow-scrolling: touch; padding-bottom: 2px; }
  .st-key-pd_view [role="radiogroup"]::-webkit-scrollbar, .st-key-pd_hl [role="radiogroup"]::-webkit-scrollbar,
  .st-key-pd_pick_kind [role="radiogroup"]::-webkit-scrollbar, .st-key-pd_sort [role="radiogroup"]::-webkit-scrollbar {
    display: none; }
  .st-key-pd_view button, .st-key-pd_hl button, .st-key-pd_pick_kind button, .st-key-pd_sort button {
    flex: 0 0 auto; white-space: nowrap; }
  .pd-mk-grid, .pd-mk-hl, .pd-parlays { grid-template-columns: minmax(0, 1fr); }
  .pd-cols { display: none; }
  .pd-row > summary { grid-template-columns: 48px minmax(0, 1fr) 96px; grid-template-areas:
      "time teams pick" "probs probs over"; gap: 8px 10px; padding: 10px 12px; }
  .pd-r-time { grid-area: time; } .pd-r-teams { grid-area: teams; } .pd-r-pick { grid-area: pick; }
  .pd-r-probs { grid-area: probs; } .pd-r-over { grid-area: over; align-self: end; font-size: .78rem; }
  .pd-r-over::before { content: "+2.5 "; color: var(--fc-faint); font-size: .7rem; }
  .pd-chev { display: none; }
  .pd-r-body { padding: 4px 12px 14px; }
  .pd-hl { grid-auto-flow: column; grid-template-columns: none; grid-auto-columns: 78%; overflow-x: auto;
    scroll-snap-type: x mandatory; padding-bottom: 6px; }
  .pd-hl-card { scroll-snap-align: start; }
  .pd-section .pd-note { display: none; }
  .st-key-pd_query { flex: 1 1 150px !important; width: auto !important; min-width: 0; }
}
</style>
"""
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Datos (con caché)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=DAY_TTL_S, show_spinner=False)
def _day_listing(codes: tuple[str, ...], start: pd.Timestamp, end: pd.Timestamp
                 ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Partidos de cada competición en [start, end) según ESPN, descargados en paralelo."""
    def job(code: str):
        try:
            return code, comps.day_fixtures(comps.BY_CODE[code], start, end, requests.Session()), None
        except mm.PredictionError as exc:
            return code, None, str(exc)

    with ThreadPoolExecutor(comps.MAX_WORKERS) as pool:
        results = list(pool.map(job, codes))
    return ({c: f for c, f, _ in results if f is not None and len(f)},
            {c: e for c, _, e in results if e})


@st.cache_data(ttl=DAY_TTL_S, show_spinner=False)
def _next_kickoff(codes: tuple[str, ...], after: pd.Timestamp) -> pd.Timestamp | None:
    def job(code: str):
        try:
            return comps.next_kickoff(comps.BY_CODE[code], after, requests.Session())
        except mm.PredictionError:
            return None

    with ThreadPoolExecutor(comps.MAX_WORKERS) as pool:
        times = [t for t in pool.map(job, codes) if t is not None]
    return min(times) if times else None


@st.cache_resource(ttl=MODEL_TTL_S, show_spinner=False, max_entries=40)
def _competition_model(code: str) -> mm.LeagueModel:
    """Descarga los datos de la competición (con córners y tarjetas) y ajusta el modelo de goles, con la fuerza
    de cada equipo relativa a su liga (lo caro: una vez cada pocas horas)."""
    return mm.train_league(comps.load_competition(comps.BY_CODE[code]))


@st.cache_resource(ttl=MODEL_TTL_S, show_spinner=False, max_entries=40)
def _backtest(code: str) -> backtest.BacktestResult:
    return backtest.run(_competition_model(code))


@st.cache_resource(ttl=MODEL_TTL_S, show_spinner=False, max_entries=40)
def _value_history(code: str) -> vh.ValueHistory | None:
    """Cómo salió apostar cada tipo de valor del modelo en la competición (None sin cuotas suficientes)."""
    try:
        return vh.build(_backtest(code).matched)
    except Exception:  # noqa: BLE001 — sin backtest (pocas cuotas, red caída): sin historial
        return None


@st.cache_resource(ttl=MODEL_TTL_S, show_spinner=False, max_entries=40)
def _over_under_history(code: str) -> vh.ValueHistory | None:
    """`_value_history` con el más/menos 2.5 completado con las cuotas previas de ESPN (ver
    backtest.with_espn_over_under): solo se pide cuando el modelo se separa de la casa en ese mercado."""
    try:
        return vh.build(backtest.with_espn_over_under(_backtest(code).matched, code))
    except Exception:  # noqa: BLE001 — sin backtest o sin cuotas: sin historial
        return None


@st.cache_resource(ttl=MODEL_TTL_S, show_spinner=False, max_entries=40)
def _count_models(code: str) -> dict[str, cc.CountModel]:
    """Modelos de córners y tarjetas de la competición (los que tienen datos de ESPN)."""
    return cc.fit_all(_competition_model(code).data)


@st.cache_data(ttl=LINEUP_TTL_S, show_spinner=False)
def _lineups(code: str, event_id: str, home_id: str, away_id: str, kickoff: pd.Timestamp) -> lineups.LineupInfo | None:
    """Alineaciones del partido (None si ESPN aún no las publica o la consulta falla)."""
    fixture = pd.Series({"datetime": kickoff, "espn_id": f"espn:{event_id}", "espn_home_id": home_id,
                         "espn_away_id": away_id})
    return lineups.fixture_lineups(code, comps.BY_CODE[code].is_cup, fixture)


def _row_lineups(code: str, row: pd.Series) -> lineups.LineupInfo | None:
    refs = lineups.espn_refs(row)
    if refs is None or comps.BY_CODE[code].is_cup or not lineups.in_window(row["datetime"]):
        return None
    return _lineups(code, *refs, row["datetime"])


def _model_or_error(code: str) -> mm.LeagueModel | None:
    name = comps.BY_CODE[code].name
    with st.spinner(f"Preparando el modelo de {name} (la primera vez tarda unos segundos)…"):
        try:
            return _competition_model(code)
        except mm.PredictionError as exc:
            st.warning(f"{name}: {exc}")
        except Exception as exc:  # noqa: BLE001 — una competición caída no debe tumbar la página
            st.warning(f"{name}: no se pudo preparar el modelo ({exc}).")
    return None


def _browser_timezone() -> str | None:
    """Zona horaria del navegador, si Python la conoce (Chrome usa nombres antiguos como
    "America/Buenos_Aires", que sin el paquete tzdata no existen en algunos sistemas)."""
    try:
        tz = st.context.timezone
        ZoneInfo(tz)
        return tz
    except (AttributeError, TypeError, ValueError, ZoneInfoNotFoundError):
        return None


def _day_bounds_utc(day: date, tz: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(day).tz_localize(tz).tz_convert("UTC").tz_localize(None)
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize(tz).tz_convert("UTC").tz_localize(None)
    return start, end


def _local(ts: pd.Timestamp, tz: str) -> pd.Timestamp:
    return ts.tz_localize("UTC").tz_convert(tz)


# ---------------------------------------------------------------------------
# Presentación
# ---------------------------------------------------------------------------


def _pct(p: float) -> str:
    return f"{p * 100:.0f}%"


def _esc(text: str) -> str:
    return html.escape(str(text))


def _form_html(rows: pd.DataFrame) -> str:
    letters = mm.form_string(rows).split()
    return "<span class='pd-form'>" + "".join(f"<i class='{c}'>{c}</i>" for c in letters) + "</span>"


def _pick_pill(pred: mm.MatchPrediction) -> str:
    """Pronóstico (resultado más probable) y, si el partido ya se jugó, si acertó."""
    best = int(pred.p_final.argmax())
    pick = ("1 · " + pred.home, "X · Empate", "2 · " + pred.away)[best]
    if pred.final_score is None:
        if pred.p_final[best] < 0.45:
            return "<span class='pd-pill' title='Ningún resultado supera el 45%'>Parejo</span>"
        return f"<span class='pd-pill pick' title='Resultado más probable'>{_esc(pick)}</span>"
    hg, ag = pred.final_score
    actual = 0 if hg > ag else (1 if hg == ag else 2)
    if actual == best:
        return f"<span class='pd-pill ok' title='Pronóstico: {_esc(pick)}'>✓ Acertó</span>"
    return f"<span class='pd-pill miss' title='Pronóstico: {_esc(pick)}'>✗ Falló</span>"


def _bar_html(pred: mm.MatchPrediction) -> str:
    names = (pred.home, "Empate", pred.away)
    colors = ("var(--pd-home)", "var(--pd-draw)", "var(--pd-away)")
    label = ", ".join(f"{n} {p * 100:.1f}%" for n, p in zip(names, pred.p_final))
    segments = "".join(
        f"<i style='flex:{p:.4f};background:{c}' title='{_esc(n)}: {p * 100:.1f}%'></i>"
        for n, p, c in zip(names, pred.p_final, colors)
    )
    legend = "".join(
        f"<span><i class='pd-sw' style='background:{c}'></i>{k} <b>{_pct(p)}</b></span>"
        for k, p, c in zip(("1", "X", "2"), pred.p_final, colors)
    )
    return (f"<div class='pd-bar' role='img' aria-label='Probabilidades 1X2: {_esc(label)}'>{segments}</div>"
            f"<div class='pd-legend'>{legend}</div>")


def _market_html(pred: mm.MatchPrediction) -> str:
    """Probabilidades del mercado y, si el modelo da VALUE_THRESHOLD o más a algún resultado, cuál."""
    if not pred.market:
        return ""
    pm = pred.market["p_1x2"]
    diff = pred.own - pm
    best = int(diff.argmax())
    chip = note = ""
    if diff[best] >= VALUE_THRESHOLD:
        key = ("1", "X", "2")[best]
        rec = _value_record(pred, best, float(diff[best]))
        chip = (f"<span class='pd-pill val{_vh_class(rec)}' title='El modelo da {diff[best] * 100:.1f} puntos más que "
                f"el mercado a este resultado. No es una recomendación de apuesta.'>{key} +{diff[best] * 100:.0f} vs "
                "mercado</span>")
        note = _vh_note(rec)
    probs = "".join(f"<span>{k} <b>{_pct(p)}</b></span>" for k, p in zip(("1", "X", "2"), pm))
    return (f"<div class='pd-mkt' title='Cuotas de DraftKings vía ESPN, sin el margen de la casa "
            f"({pred.market['margin'] * 100:.1f}%)'><span class='pd-label'>Mercado</span>{probs}{chip}{note}</div>")


def _rotation_text(team) -> str:
    if team.rotation is None:
        return "sin historial suficiente"
    k = len(team.missing)
    return "once habitual" if k == 0 else f"{k} habitual{'es' if k > 1 else ''} fuera"


def _lineup_html(pred: mm.MatchPrediction) -> str:
    """Aviso de alineaciones confirmadas: rotación de cada equipo y cuánto movió el 1X2."""
    lu = pred.lineups
    if lu is None:
        return ""
    delta = (pred.own - pred.p_before_lineups) * 100
    moved = "sin cambio"
    if abs(delta[0]) >= 0.5 or abs(delta[2]) >= 0.5:
        moved = f"local {delta[0]:+.0f} pts · visitante {delta[2]:+.0f} pts"
    title = (f"{_esc(pred.home)}: {_esc(', '.join(lu.home.missing) or 'once habitual')} — "
             f"{_esc(pred.away)}: {_esc(', '.join(lu.away.missing) or 'once habitual')}")
    return (f"<div class='pd-info' title='Habituales que no son titulares. {title}'>👥 XI confirmados: "
            f"{_esc(pred.home)} {_rotation_text(lu.home)}, {_esc(pred.away)} {_rotation_text(lu.away)} "
            f"→ {moved}</div>")


def _card_summary_html(pred: mm.MatchPrediction, tz: str, show_date: bool = False,
                       crest_ids: tuple[str | None, str | None] | None = None) -> str:
    if pred.kickoff is None:
        when = f"Datos al {_local(pred.cutoff, tz):%d/%m}"
    else:
        when = _local(pred.kickoff, tz).strftime("%d/%m %H:%M" if show_date else "%H:%M")
    when = f"{when} · {comps.BY_CODE[pred.competition].name}" + (" · neutral" if pred.neutral else "")
    middle = (f"<div class='pd-score'>{pred.final_score[0]} - {pred.final_score[1]}</div>"
              if pred.final_score else "<div class='pd-vs'>vs</div>")
    i, j, p = pred.top_scores[0]

    def team_name(name: str, side: int) -> str:
        if crest_ids is None:
            return f"<div class='pd-team-name'>{_esc(name)}</div>"
        crest = _crest(crest_ids[side], name).replace("class='pd-crest'", "class='pd-crest lg'")
        return f"<div class='pd-team-name crested'>{crest}<span>{_esc(name)}</span></div>"

    warn = ""
    if pred.low_data:
        few = min(pred.home_snap["n_window"], pred.away_snap["n_window"])
        warn = (f"<div class='pd-warn' title='Partidos de los últimos 12 meses en los datos descargados'>"
                f"⚠ Pocos datos de algún equipo ({few} partidos): tómalo con cautela.</div>")
    if pred.newcomers:
        warn += (f"<div class='pd-info' title='Menos de {mm.NEWCOMER_MATCHES} partidos en la competición en 12 meses: "
                 f"su fuerza sale sobre todo de su liga anterior, con la calibración de ascendidos'>"
                 f"↑ Recién llegado: {_esc(', '.join(pred.newcomers))}</div>")
    return (
        f"<div class='pd-top'><span class='pd-time'>{_esc(when)}</span>{_pick_pill(pred)}</div>"
        "<div class='pd-teams'>"
        f"<div class='pd-team'>{team_name(pred.home, 0)}"
        f"<div class='pd-team-xg' title='Goles esperados por el modelo'>λ {pred.lam_home:.2f}</div></div>"
        f"{middle}"
        f"<div class='pd-team away'>{team_name(pred.away, 1)}"
        f"<div class='pd-team-xg' title='Goles esperados por el modelo'>λ {pred.lam_away:.2f}</div></div>"
        "</div>"
        f"{_bar_html(pred)}"
        "<div class='pd-markets'>"
        f"<div class='pd-market'><span>Over 2.5</span><b>{_pct(pred.over25)}</b></div>"
        f"<div class='pd-market'><span>Ambos anotan</span><b>{_pct(pred.btts)}</b></div>"
        f"<div class='pd-market' title='Marcador exacto más probable ({p * 100:.1f}%)'>"
        f"<span>Marcador</span><b>{i}-{j}</b></div>"
        "</div>"
        f"{_market_html(pred)}{_lineup_html(pred)}{warn}"
    )


def _model_table_html(pred: mm.MatchPrediction) -> str:
    """Modelo, Poisson sin calibrar (si cambia), con alineaciones y mercado: 1X2 de cada uno."""
    def row(name: str, probs) -> str:
        return f"<tr><td>{name}</td>" + "".join(f"<td>{p * 100:.1f}%</td>" for p in probs) + "</tr>"

    market_row = row("Casa · pronóstico" if pred.anchored else "Mercado", pred.market["p_1x2"]) if pred.market else ""
    lineup_row = row("Con alineaciones", pred.own) if pred.lineups is not None else ""
    calibrated = max(abs(pred.p_model - pred.p_poisson)) >= 0.005
    poisson_row = row("Poisson sin calibrar", pred.p_poisson) if calibrated else ""
    return ("<table><tr><th>Modelo</th><th>1</th><th>X</th><th>2</th></tr>"
            f"{row('Modelo', pred.p_model)}{poisson_row}{lineup_row}{market_row}</table>")


def _model_footer_html(pred: mm.MatchPrediction) -> str:
    """Alineaciones, marcadores más probables, Over/Under, ambos anotan y enlace al partido."""
    scores = " · ".join(f"{i}-{j} ({p * 100:.1f}%)" for i, j, p in pred.top_scores)
    over_market = (f" · mercado {pred.market['over25'] * 100:.1f}%"
                   if pred.market and pred.market["over25"] is not None else "")
    url = comps.match_url(pred.match_id)
    link = f"<div style='margin-top:6px'><a href='{url}' target='_blank' rel='noopener'>Ver partido ↗</a></div>" if url else ""
    lineup_note = ""
    if pred.lineups is not None:
        parts = [f"{_esc(name)}: {_esc(', '.join(team.missing)) if team.missing else _rotation_text(team)}"
                 for name, team in ((pred.home, pred.lineups.home), (pred.away, pred.lineups.away))]
        lineup_note = f"<div><b>Habituales que no son titulares:</b> {' · '.join(parts)}</div>"
    return (f"{lineup_note}<div><b>Marcadores más probables:</b> {scores}</div>"
            f"<div><b>Over 2.5:</b> modelo {pred.over25 * 100:.1f}%"
            f"{over_market} · <b>Ambos anotan:</b> {pred.btts * 100:.1f}%</div>{link}")


def _detail_html(pred: mm.MatchPrediction) -> str:
    h, a = pred.home_snap, pred.away_snap
    att_h, def_h = pred.attack_defense("home")
    att_a, def_a = pred.attack_defense("away")
    signal = pred.signal_short

    def team_block(name: str, snap: dict, att: float, dfn: float, venue: str) -> str:
        recent = snap["recent_rows"]
        odds = recent[recent["mkt_real"]] if "mkt_real" in recent else recent.iloc[0:0]
        market = (f"<span title='Goles esperados a favor / en contra según las cuotas de cierre de "
                  f"{len(odds)} de sus últimos {len(recent)} partidos'>Mercado {odds['mf'].mean():.2f} / "
                  f"{odds['ma'].mean():.2f}</span>" if len(odds) else "")
        return (f"<div class='pd-ts'><div class='pd-ts-head'><b>{_esc(name)}</b>{_form_html(snap['form_rows'])}</div>"
                f"<div class='pd-ts-meta'><span title='Puntos en los últimos 5 partidos {venue}'>"
                f"{int(snap['venue_rows']['pts'].sum())} pts {venue}</span>"
                f"<span title='{signal} a favor / en contra, media de los últimos {len(recent)} partidos'>"
                f"{signal} {recent['sf'].mean():.2f} / {recent['sa'].mean():.2f}</span>{market}"
                f"<span title='Ataque / defensa ajustados por rival (1.00 = media)'>"
                f"Atq {att:.2f} · Def {dfn:.2f}</span>"
                f"<span title='Días desde su último partido en los datos descargados'>"
                f"{snap['rest_days']:.0f} d de descanso</span>"
                "</div></div>")

    return (
        "<div class='pd-detail'>"
        f"{_model_table_html(pred)}"
        f"{team_block(pred.home, h, att_h, def_h, 'en casa')}"
        f"{team_block(pred.away, a, att_a, def_a, 'fuera')}"
        f"{_model_footer_html(pred)}"
        "</div>"
    )


def _match_card(pred: mm.MatchPrediction, tz: str, key: str, show_date: bool = False,
                with_detail: bool = True, crest_ids: tuple[str | None, str | None] | None = None) -> None:
    with st.container(key=f"pd_card_{key}"):
        st.markdown(_card_summary_html(pred, tz, show_date, crest_ids), unsafe_allow_html=True)
        if with_detail:
            with st.expander("Ver análisis"):
                st.markdown(_detail_html(pred), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Panel del día: escudos, destacados y tabla
# ---------------------------------------------------------------------------


@dataclass
class DayItem:
    """Un partido del día con su predicción (o el motivo por el que no la hay)."""
    key: str
    code: str
    row: pd.Series
    pred: mm.MatchPrediction | None
    error: str | None
    home_id: str | None
    away_id: str | None


def _initials(name: str) -> str:
    words = [w for w in re.split(r"[\s\-.()]+", str(name)) if w and w[0].isalnum()]
    return ("".join(w[0] for w in words[:2]) or str(name)[:2]).upper()


def _crest(team_id: str | None, name: str) -> str:
    """Escudo de ESPN; si no hay id o la imagen no carga, las iniciales del equipo."""
    initials = _esc(_initials(name))
    if team_id:
        return f"<img class='pd-crest' src='{ESPN_LOGO.format(team_id)}' alt='' data-i='{initials}' loading='lazy'>"
    return f"<span class='pd-crest'>{initials}</span>"


def _team_ids(row: pd.Series) -> tuple[str | None, str | None]:
    def text(key: str) -> str | None:
        value = row.get(key)
        return value if isinstance(value, str) and value else None

    return text("espn_home_id") or text("home_id"), text("espn_away_id") or text("away_id")


def _bar(p) -> str:
    names = ("Local", "Empate", "Visitante")
    colors = ("var(--pd-home)", "var(--pd-draw)", "var(--pd-away)")
    return ("<div class='pd-bar' role='img' aria-label='1X2: " + ", ".join(f"{n} {x * 100:.0f}%" for n, x in zip(names, p))
            + "'>" + "".join(f"<i style='flex:{x:.4f};background:{c}' title='{n}: {x * 100:.1f}%'></i>"
                             for n, x, c in zip(names, p, colors)) + "</div>")


def _value_record(pred: mm.MatchPrediction, k: int, edge: float) -> vh.Record | None:
    """Cómo salió en la liga apostar el resultado `k` cuando el modelo le daba `edge` puntos más que la casa."""
    history = _value_history(pred.competition)
    return history.for_outcome(k, edge) if history is not None else None


def _vh_class(rec: vh.Record | None) -> str:
    return {"en contra": " bad", "a favor": " good"}.get(rec.verdict, "") if rec is not None else ""


def _vh_note(rec: vh.Record | None) -> str:
    """Una línea con el historial: en rojo si perdía plata, en verde si ganaba (con la advertencia de muestra)."""
    if rec is None:
        return ("<div class='pd-vh'>Sin historial suficiente en esta liga para saber si este tipo de valor "
                "gana plata.</div>")
    icon = {"en contra": "⚠ ", "a favor": "✓ "}.get(rec.verdict, "")
    luck = " Con estos pocos partidos puede ser suerte." if rec.verdict == "a favor" else ""
    return f"<div class='pd-vh{_vh_class(rec)}'>{icon}{_esc(rec.text)}.{luck}</div>"


def _value_edge(pred: mm.MatchPrediction) -> tuple[int, float] | None:
    """(resultado, puntos) donde el modelo más supera al mercado, si hay cuotas."""
    if not pred.market:
        return None
    diff = pred.own - pred.market["p_1x2"]
    best = int(diff.argmax())
    return best, float(diff[best])


def _flags_html(pred: mm.MatchPrediction) -> str:
    out = ""
    edge = _value_edge(pred)
    if edge and edge[1] >= VALUE_THRESHOLD:
        rec = _value_record(pred, *edge)
        history = rec.text + "." if rec is not None else "Sin historial suficiente en esta liga."
        mark = "⚠ " if rec is not None and rec.verdict == "en contra" else ""
        out += (f"<span class='pd-pill val{_vh_class(rec)}' title='El modelo da {edge[1] * 100:.1f} puntos más que el "
                f"mercado a este resultado. {_esc(history)} No es una recomendación de apuesta.'>"
                f"{mark}+{edge[1] * 100:.0f} al {('1', 'X', '2')[edge[0]]}</span>")
    if pred.lineups is not None:
        out += "<span class='pd-pill' title='Alineaciones confirmadas: el 1X2 tiene en cuenta las rotaciones'>XI</span>"
    return out


def _outcome_label(pred: mm.MatchPrediction, k: int) -> str:
    return (f"gana {pred.home}", "empate", f"gana {pred.away}")[k]


def _status(item: DayItem, tz: str, now: pd.Timestamp) -> tuple[str, str]:
    """(texto principal, clase) de la columna de hora: hora local, "En juego" o "Final"."""
    kickoff = item.row["datetime"]
    if item.pred is not None and item.pred.final_score is not None:
        return "Final", ""
    if kickoff <= now <= kickoff + pd.Timedelta(hours=2, minutes=15):
        return "En juego", "live"
    return f"{_local(kickoff, tz):%H:%M}", ""


def _compare_link(item: DayItem, tz: str) -> str:
    """Enlace a la pestaña Comparar con este partido elegido (la página lo lee de la URL: ver COMPARE_PARAM)."""
    day = _local(item.row["datetime"], tz).date().isoformat()
    href = f"?fecha={day}&vista=comparar&{COMPARE_PARAM}={html.escape(item.key, quote=True)}"
    return f"<a class='pd-act' href='{href}' target='_self'>Comparar con tu casa</a>"


def _row_html(item: DayItem, tz: str, now: pd.Timestamp, show_league: bool) -> str:
    row, pred = item.row, item.pred
    league = comps.BY_CODE[item.code].name
    status, cls = _status(item, tz, now)
    main = "<span class='pd-pill live'>En juego</span>" if cls == "live" else _esc(status)
    sub = _esc(league) if show_league else (f"{_local(row['datetime'], tz):%H:%M}" if status == "Final" else "")
    time_html = f"<div class='pd-r-time'><b>{main}</b><span title='{_esc(league)}'>{sub}</span></div>"
    score = pred.final_score if pred is not None else None
    teams = []
    for k, (name, team_id) in enumerate(((row["home"], item.home_id), (row["away"], item.away_id))):
        goals = f"<em>{score[k]}</em>" if score else ""
        win = " win" if score and score[k] > score[1 - k] else ""
        teams.append(f"<div class='pd-r-team{win}'>{_crest(team_id, name)}<span>{_esc(name)}</span>{goals}</div>")
    teams_html = f"<div class='pd-r-teams'>{''.join(teams)}</div>"
    if pred is None:  # en copas, muchos amateurs: la fila dice solo "Sin pronóstico" y el motivo va en el título
        short = item.error.split(":")[0] if item.error.startswith("Sin pronóstico:") else item.error
        return (f"<details class='pd-row' id='m-{item.key}'><summary>{time_html}{teams_html}"
                f"<div class='pd-r-probs pd-note' title='{_esc(item.error)}'>{_esc(short)}</div>"
                "<div></div><div></div><div></div></summary></details>")
    best = int(pred.p_final.argmax())
    nums = "".join(f"<b>{x * 100:.0f}</b>" if k == best else f"<span>{x * 100:.0f}</span>"
                   for k, x in enumerate(pred.p_final))
    body = (f"{_market_html(pred)}{_lineup_html(pred)}{_detail_html(pred)}{_compare_link(item, tz)}")
    return (
        f"<details class='pd-row' id='m-{item.key}'><summary>"
        f"{time_html}{teams_html}"
        f"<div class='pd-r-probs'><div class='pd-r-nums'>{nums}</div>{_bar(pred.p_final)}</div>"
        f"<div class='pd-r-over' title='Probabilidad de más de 2.5 goles'>{_pct(pred.over25)}</div>"
        f"<div class='pd-r-pick'>{_pick_pill(pred)}{_flags_html(pred)}</div>"
        "<div class='pd-chev' aria-hidden='true'>›</div>"
        f"</summary><div class='pd-r-body'>{body}</div></details>"
    )


def _table_html(items: list[DayItem], tz: str, now: pd.Timestamp, sort: str) -> str:
    head = ("<div class='pd-cols'><span>Hora</span><span>Partido</span>"
            "<span class='pd-c-probs'><span>1</span><span>X</span><span>2</span></span>"
            "<span style='text-align:right'>+2.5</span><span style='text-align:right'>Pronóstico</span><span></span></div>")
    rows = []
    if sort == "Liga":
        last = None
        for it in sorted(items, key=lambda it: (ORDERED_CODES.index(it.code), it.row["datetime"])):
            if it.code != last:
                rows.append(f"<div class='pd-group'>{_esc(comps.BY_CODE[it.code].name)}</div>")
                last = it.code
            rows.append(_row_html(it, tz, now, show_league=False))
    else:
        if sort == "Más claros":
            items = sorted(items, key=lambda it: -(it.pred.p_final.max() if it.pred is not None else 0))
        rows = [_row_html(it, tz, now, show_league=True) for it in items]
    return f"<div class='pd-table'>{head}{''.join(rows)}</div>"


def _highlight_items(items: list[DayItem], kind: str) -> list[tuple[DayItem, str, str, str]]:
    """Hasta N_HIGHLIGHTS partidos destacados: (partido, cifra, texto, pie)."""
    preds = [it for it in items if it.pred is not None]
    pending = [it for it in preds if it.pred.final_score is None] or preds
    out = []
    if kind == "Más claros":
        for it in sorted(pending, key=lambda it: -it.pred.p_final.max())[:N_HIGHLIGHTS]:
            k = int(it.pred.p_final.argmax())
            out.append((it, _pct(it.pred.p_final[k]), _outcome_label(it.pred, k), ""))
    elif kind == "Más parejos":
        for it in sorted(pending, key=lambda it: it.pred.p_final.max())[:N_HIGHLIGHTS]:
            p = it.pred.p_final
            out.append((it, _pct(p.max()), "como máximo",
                        " · ".join(f"{s} {_pct(x)}" for s, x in zip(("1", "X", "2"), p))))
    elif kind == "Vs mercado":
        edges = [(it, _value_edge(it.pred)) for it in pending if it.pred.market]
        for it, (k, d) in sorted(edges, key=lambda x: -x[1][1])[:N_HIGHLIGHTS]:
            pm = it.pred.market["p_1x2"][k]
            rec = _value_record(it.pred, k, d) if d >= vh.EDGE_BANDS[0][0] else None
            history = ""
            if rec is not None:
                history = f" · {'⚠ ' if rec.verdict == 'en contra' else ''}en esta liga {rec.short}"
            out.append((it, f"+{d * 100:.0f}", f"pts al {('1', 'X', '2')[k]} ({_outcome_label(it.pred, k)})",
                        f"Modelo {_pct(it.pred.own[k])} · mercado {_pct(pm)}{history}"))
    elif kind == "XI confirmados":
        with_xi = [it for it in preds if it.pred.lineups is not None]
        for it in sorted(with_xi, key=lambda it: -abs(it.pred.lineups.shift))[:N_HIGHLIGHTS]:
            lu, p0, p1 = it.pred.lineups, it.pred.p_before_lineups, it.pred.own
            k = int(abs(p1 - p0).argmax())
            out.append((it, f"{(p1[k] - p0[k]) * 100:+.0f}", f"pts al {('1', 'X', '2')[k]} por las alineaciones",
                        f"{it.pred.home}: {_rotation_text(lu.home)} · {it.pred.away}: {_rotation_text(lu.away)}"))
    return out


def _highlights_html(entries: list[tuple[DayItem, str, str, str]], tz: str) -> str:
    cards = []
    for it, main, text, foot in entries:
        when = _local(it.row["datetime"], tz)
        teams = "".join(f"<div class='pd-hl-team'>{_crest(tid, name)}<span>{_esc(name)}</span></div>"
                        for name, tid in ((it.row["home"], it.home_id), (it.row["away"], it.away_id)))
        foot_html = f"<div class='pd-hl-foot'>{_esc(foot)}</div>" if foot else ""
        cards.append(
            f"<a class='pd-hl-card' href='#m-{it.key}' title='Ver el partido en la tabla'>"
            f"<div class='pd-hl-top'><b>{when:%H:%M}</b>{_esc(comps.BY_CODE[it.code].name)}</div>"
            f"<div class='pd-hl-teams'>{teams}</div>"
            f"<div class='pd-hl-main'><b>{_esc(main)}</b><span>{_esc(text)}</span></div>"
            f"{_bar(it.pred.p_final)}{foot_html}</a>")
    return f"<div class='pd-hl'>{''.join(cards)}</div>"


def _matches_query(row: pd.Series, query: str) -> bool:
    """Cada palabra buscada empieza alguna palabra del local o del visitante: "man u" encuentra
    "Manchester United" y "real" no encuentra "Montréal"."""
    tokens = mm.normalize(query).split()
    for side in ("home", "away"):
        words = mm.normalize(str(row[side])).split()
        if all(any(w.startswith(t) for w in words) for t in tokens):
            return True
    return not tokens


def _long_date(day: date) -> str:
    return f"{WEEKDAYS[day.weekday()].capitalize()} {day.day} de {MONTHS[day.month - 1]}"


def _safe_key(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(text))


def _validation_table(models: dict[str, mm.LeagueModel]) -> pd.DataFrame:
    rows = []
    for code, m in models.items():
        t = m.trained
        rows.append({
            "Competición": comps.BY_CODE[code].name,
            "Señal": m.data.signal_name,
            "Peso señal": f"{t.signal_weight:.0%}",
            "Peso mercado": f"{t.market_weight:.0%}",
            "ρ (Dixon-Coles)": round(t.rho, 3),
            "Log loss referencia": round(t.ll_baseline, 3),
            "Log loss modelo": round(t.ll_model, 3),
            "Mejora": round(t.ll_baseline - t.ll_model, 3),
            "Partidos": t.n_val,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Secciones
# ---------------------------------------------------------------------------


def _date_from_url() -> date | None:
    """Fecha inicial desde `?fecha=AAAA-MM-DD` (enlaces a un día concreto)."""
    try:
        return pd.Timestamp(st.query_params["fecha"]).date()
    except (KeyError, ValueError):
        return None


def _jump_to(day: date) -> None:
    st.session_state["pd_date"] = day


def _shift_day(delta: int) -> None:
    st.session_state["pd_date"] = st.session_state["pd_date"] + timedelta(days=delta)


def _section_title(title: str, note: str = "") -> None:
    note_html = f"<span class='pd-note' style='margin:0'>{_esc(note)}</span>" if note else ""
    st.markdown(f"<div class='pd-section'><h3>{_esc(title)}</h3>{note_html}</div>", unsafe_allow_html=True)


@dataclass
class DayContext:
    """Partidos del día elegido (con su predicción) y los controles que los eligieron."""
    day: date
    items: list[DayItem]
    models: dict[str, mm.LeagueModel]
    query: str
    now: pd.Timestamp


def _day_context(tz: str) -> DayContext | None:
    """Controles (fecha, buscador, ligas) y partidos del día con su predicción; None si no hay qué mostrar
    (ya se avisó por qué). Lo comparten las vistas Partidos y Picks."""
    if "pd_date" not in st.session_state:  # los botones ‹ › y "próxima fecha" la cambian vía session_state
        st.session_state["pd_date"] = _date_from_url() or pd.Timestamp.now(tz=tz).date()
    for region in comps.REGIONS:  # selección por defecto (vía session_state, sin `default` en el widget)
        st.session_state.setdefault(f"pd_codes_{region}", [c for c in comps.DEFAULT_CODES
                                                          if comps.BY_CODE[c].region == region])
    chosen = sum(len(st.session_state[f"pd_codes_{r}"]) for r in comps.REGIONS)
    with st.container(key="pd_controls", horizontal=True, vertical_alignment="center", gap="small", wrap=True):
        st.button("", icon=":material/chevron_left:", key="pd_prev", on_click=_shift_day, args=(-1,),
                  help="Día anterior")
        day = st.date_input("Fecha", key="pd_date", format="DD/MM/YYYY", label_visibility="collapsed", width=140)
        st.button("", icon=":material/chevron_right:", key="pd_next", on_click=_shift_day, args=(1,),
                  help="Día siguiente")
        query = st.text_input("Buscar equipo", key="pd_query", placeholder="Buscar equipo", icon=":material/search:",
                              label_visibility="collapsed", width=230)
        with st.popover(f"Ligas y copas ({chosen})", icon=":material/tune:", key="pd_leagues"):
            for region in comps.REGIONS:
                st.pills(region, [c.code for c in comps.COMPETITIONS if c.region == region],
                         format_func=lambda c: comps.BY_CODE[c].name, selection_mode="multi",
                         key=f"pd_codes_{region}")
    codes = [c for r in comps.REGIONS for c in st.session_state[f"pd_codes_{r}"]]
    if not codes:
        st.markdown("<div class='pd-empty'>Elige al menos una liga o copa.</div>", unsafe_allow_html=True)
        return None

    start, end = _day_bounds_utc(day, tz)
    selected = tuple(c for c in ORDERED_CODES if c in codes)
    with st.spinner("Buscando los partidos del día…"):
        fixtures, errors = _day_listing(selected, start, end)
    for code, err in errors.items():
        st.warning(f"{comps.BY_CODE[code].name}: {err}")

    if not fixtures:
        st.markdown(f"<div class='pd-empty'>No hay partidos el {_long_date(day).lower()} en las competiciones "
                    "elegidas.</div>", unsafe_allow_html=True)
        nxt = _next_kickoff(selected, end)
        if nxt is not None:
            nxt_day = _local(nxt, tz).date()
            st.button(f"Ir a la próxima fecha con partidos: {_long_date(nxt_day).lower()}", on_click=_jump_to,
                      args=(nxt_day,), icon=":material/event:")
        return None

    models: dict[str, mm.LeagueModel] = {}
    progress = st.progress(0.0, text="Preparando modelos…") if len(fixtures) > 1 else None
    for n, code in enumerate(fixtures, start=1):
        if progress:
            progress.progress(n / len(fixtures), text=f"Modelo de {comps.BY_CODE[code].name} ({n}/{len(fixtures)})…")
        model = _model_or_error(code)
        if model is not None:
            models[code] = model
    if progress:
        progress.empty()
    if not models:
        return None

    day_rows = []
    for code, model in models.items():
        rows = comps.fixture_rows_for_model(comps.BY_CODE[code], model.data, fixtures[code])
        day_rows.append(rows.assign(_code=code))
    day_matches = pd.concat(day_rows, ignore_index=True)
    day_matches["_order"] = day_matches["_code"].map(ORDERED_CODES.index)
    day_matches = day_matches.sort_values(["datetime", "_order", "home"])

    items = []
    for fixture in day_matches.to_dict("records"):
        row = pd.Series(fixture)
        code = row["_code"]
        pred, error = None, None
        try:
            pred = mm.predict_match(models[code], row["home"], row["away"], fixture=row,
                                    lineups=_row_lineups(code, row))
        except mm.PredictionError as exc:
            error = str(exc)
        except Exception:  # un fallo inesperado deja ese partido sin pronóstico, no tumba la página del día
            logger.exception("Pronóstico fallido: %s %s - %s", code, row["home"], row["away"])
            error = "Sin pronóstico: falló el cálculo de este partido (error interno, quedó registrado)."
        items.append(DayItem(_safe_key(row["id"]), code, row, pred, error, *_team_ids(row)))
    return DayContext(day, items, models, query, mm.utc_now())


def _day_summary(ctx: DayContext, tz: str, *extra: str) -> None:
    """Banda de la fecha: el día en grande y, debajo, cuántos partidos hay; cada `extra` es una frase más."""
    items = ctx.items
    n_leagues = len({it.code for it in items})
    meta = (f"{len(items)} partido{'' if len(items) == 1 else 's'} en {n_leagues} "
            f"{'liga' if n_leagues == 1 else 'ligas y copas'}, hora de {tz.split('/')[-1].replace('_', ' ')}")
    meta = ". ".join(phrase[:1].upper() + phrase[1:] for phrase in (meta, *extra) if phrase) + "."
    st.markdown(f"<div class='pd-day'><div class='pd-day-date'>{_long_date(ctx.day)}</div>"
                f"<div class='pd-day-meta'>{_esc(meta)}</div></div>", unsafe_allow_html=True)


def section_today(tz: str) -> None:
    ctx = _day_context(tz)
    if ctx is None:
        return
    items, models, query, now = ctx.items, ctx.models, ctx.query, ctx.now
    shown = [it for it in items if _matches_query(it.row, query)]
    _day_summary(ctx, tz)

    if query:
        if not shown:
            st.markdown(f"<div class='pd-empty'>Ningún partido de este día coincide con «{_esc(query)}».</div>",
                        unsafe_allow_html=True)
            return
    else:
        kinds = [k for k in HIGHLIGHTS
                 if (k != "Vs mercado" or any(it.pred is not None and it.pred.market for it in items))
                 and (k != "XI confirmados" or any(it.pred is not None and it.pred.lineups for it in items))]
        _section_title("Destacados")
        kind = st.segmented_control("Destacados", kinds, default=kinds[0], key="pd_hl", required=True,
                                    label_visibility="collapsed")
        entries = _highlight_items(items, kind or kinds[0])
        if entries:
            st.markdown(_highlights_html(entries, tz), unsafe_allow_html=True)

    _section_title(f"Partidos ({len(shown)})" if query else "Todos los partidos",
                   "Toca un partido para ver el análisis")
    sort = st.segmented_control("Ordenar por", SORTS, default=SORTS[0], key="pd_sort", required=True,
                                label_visibility="collapsed")
    st.markdown(_table_html(shown, tz, now, sort or SORTS[0]), unsafe_allow_html=True)

    with st.expander("Cómo funciona y limitaciones"):
        st.markdown(
            "- **Pronóstico:** cuando la casa ya publicó cuotas, el 1X2 y los mercados de goles salen de ellas (1X2 "
            "sin margen y los goles esperados que implican el 1X2 y el más/menos 2.5): en 9.349 partidos ya jugados "
            "predicen mejor que el modelo (log loss 0.988 contra 1.004) y ninguna mezcla de los dos mejora a la casa "
            "sola. El modelo propio queda en el detalle de cada partido y es el que busca **valor** frente a la casa "
            "(con su historial en la liga) y el que pronostica los partidos sin cuotas.\n"
            "- **Datos:** xG partido a partido de [Understat](https://understat.com) en Premier League, LaLiga, "
            "Bundesliga, Serie A, Ligue 1 y la liga rusa. En el resto, resultados y tiros de ESPN con un **xG "
            "aproximado** (0.23 por tiro a puerta + 0.065 por tiro fuera, calibrado con el xG de Understat); en "
            "Uruguay y Paraguay, sin tiros publicados, solo goles.\n"
            "- **Copas internacionales:** se modelan junto con las ligas de sus participantes, para que la fuerza "
            "de equipos de países distintos sea comparable.\n"
            "- **Copas nacionales:** junto con las ligas de su país que tiene ESPN (divisiones inferiores "
            "incluidas). Los equipos de categorías que el modelo no sigue (amateurs, casi sin partidos en 12 "
            "meses) salen sin pronóstico: con ellos el modelo fallaba mucho más que el mercado. Como ESPN no "
            "marca la cancha neutral en copas, se deduce del estadio (finales, semifinales, Copa Argentina).\n"
            "- **Poisson (Dixon-Coles):** fuerza de ataque/defensa ajustada por rival (12 meses ponderados por "
            "antigüedad, mezcla de señal y goles con pesos elegidos con datos) → goles esperados λ, con el total "
            "acercado a la media de la competición → matriz de marcadores con la corrección de Dixon-Coles. "
            "Con un favorito claro (más del 55%), su probabilidad se estira: Poisson es prudente de más con "
            "ellos (cuando decía 74%, ganaban el 80%).\n"
            "- **Señal de mercado:** donde hay cuotas de cierre de partidos anteriores (football-data.co.uk en "
            "21 ligas y sus divisiones inferiores; ESPN, desde finales de 2025, en copas y ligas sudamericanas), "
            "se despejan los goles esperados que implican y entran como tercera señal de fuerza: recogen lo que "
            "el mercado sabía (fichajes, lesiones, alineaciones). Nunca se usan las cuotas del propio partido.\n"
            "- **Alineaciones:** desde ~1 h antes del inicio, cuando ESPN publica los titulares, se mide cuánto "
            "rota cada equipo (sus 11 habituales de los 10 partidos anteriores que no salen de titulares, "
            "pesados por sus titularidades) y se ajusta el 1X2; en validación cruzada sobre 5.871 partidos de "
            "17 ligas mejora el log loss en 0.002. Solo en ligas.\n"
            "- **Recién ascendidos:** su historial de la división inferior (ESPN) entra en el cálculo de fuerzas, "
            "con una calibración de su nivel estimada con ascensos anteriores.\n"

            "- **Mercado del partido:** probabilidades de las cuotas de DraftKings (vía ESPN) sin el margen de la "
            "casa. La etiqueta amarilla marca el resultado al que el modelo da 10 o más puntos más que el mercado; "
            "**no es una recomendación de apuesta**: el mercado suele ser más preciso que cualquier modelo público.\n"
            "- **No incluye** lesiones ni sanciones hasta que se conocen los titulares; el descanso solo cuenta "
            "los partidos de las competiciones descargadas.\n"
            "- En partidos ya jugados, la predicción usa solo los datos anteriores al inicio y parámetros "
            "ajustados con partidos más viejos: el \"acertó/falló\" es limpio, aunque un solo día dice poco.\n"
            "- Cada modelo se reentrena cada 3 horas con los resultados nuevos."
        )
        st.markdown("**Validación de los modelos de hoy** (log loss 1X2 en el 30% más reciente del histórico; "
                    "menor es mejor; la referencia es predecir siempre las frecuencias de 1/X/2):")
        st.dataframe(_validation_table(models), hide_index=True, width="stretch")


def _pick_what(k: int, home: str, away: str) -> str:
    return (f"Gana {home}", "Empate", f"Gana {away}")[k]


def _result_chip(item: DayItem, k: int) -> str:
    """Si el partido ya terminó, si el resultado `k` salió; si está en juego, eso; si no, nada."""
    score = item.pred.final_score if item.pred is not None else None
    if score is not None:
        result = 0 if score[0] > score[1] else (1 if score[0] == score[1] else 2)
        chip = ("<span class='pd-pill ok'>Ganó</span>" if result == k else "<span class='pd-pill miss'>Perdió</span>")
        return f"{chip} <span class='pd-hl-top'>{score[0]}-{score[1]}</span>"
    return ""


def _picks_html(picks: list[tuple[DayItem, perf.Pick]], tz: str, now: pd.Timestamp) -> str:
    cards = []
    for it, pk in picks:
        status, cls = _status(it, tz, now)
        when = status if cls or status == "Final" else f"{_local(it.row['datetime'], tz):%H:%M}"
        teams = "".join(f"<div class='pd-hl-team'>{_crest(tid, name)}<span>{_esc(name)}</span></div>"
                        for name, tid in ((it.row["home"], it.home_id), (it.row["away"], it.away_id)))
        cards.append(
            "<div class='pd-pick-card'>"
            f"<div class='pd-pick-head'><span class='pd-hl-top'><b>{_esc(when)}</b>{_esc(comps.BY_CODE[it.code].name)}</span>"
            f"{_result_chip(it, pk.outcome)}</div>"
            f"<div class='pd-hl-teams'>{teams}</div>"
            f"<div class='pd-pick-what'>{_esc(_pick_what(pk.outcome, it.row['home'], it.row['away']))}</div>"
            "<div class='pd-pick-grid'>"
            f"<div><span>Modelo</span><b>{pk.p_model:.0%}</b></div>"
            f"<div><span>Mercado</span><b>{pk.p_market:.0%}</b></div>"
            f"<div><span>Cuota</span><b>{pk.odds:.2f}</b></div>"
            f"<div><span title='Ganancia esperada por unidad si el modelo tuviera razón'>Valor</span>"
            f"<b>{pk.value:+.0%}</b></div>"
            f"</div>{_favorites_note(it.code)}{_compare_link(it, tz)}</div>")
    return f"<div class='pd-picks'>{''.join(cards)}</div>"


def _favorites_note(code: str) -> str:
    """Cómo salió la regla de los picks de resultado en la liga (partidos ya jugados, cuota de cierre)."""
    history = _value_history(code)
    return _vh_note(history.favorites) if history is not None else _vh_note(None)


def _avoid_html(avoid: list[tuple[DayItem, int]], tz: str) -> str:
    rows = []
    for it, k in avoid:
        pred = it.pred
        pm = pred.market["p_1x2"][k]
        rows.append(
            f"<div class='pd-hist-row'><span class='pd-hist-date'>{_local(it.row['datetime'], tz):%H:%M} · "
            f"{_esc(comps.BY_CODE[it.code].name)}</span>"
            f"<span class='pd-hist-match'>{_esc(it.row['home'])} – {_esc(it.row['away'])}</span>"
            f"<span class='pd-hist-pick'><span class='pd-pill'>{_esc(_pick_what(k, pred.home, pred.away))}: mercado "
            f"{pm:.0%} · modelo {pred.own[k]:.0%}</span></span>"
            f"<span class='pd-hist-res'><span class='pd-pill miss'>Evitar</span></span></div>")
    return f"<div class='pd-hist'>{''.join(rows)}</div>"


def _record_html(record: pd.DataFrame, tz: str) -> str:
    rows = []
    for r in record.itertuples():
        score = f"{int(r.hg)}-{int(r.ag)}" if pd.notna(r.hg) and pd.notna(r.ag) else "–"
        pick = (f"<span class='pd-pill pick'>{_esc(_pick_what(int(r.outcome), r.home, r.away))} · "
                f"{r.p_model:.0%} · cuota {r.odds:.2f}</span>")
        res = (f"<span class='pd-pill ok'>+{r.profit:.2f}</span>" if r.won
               else "<span class='pd-pill miss'>−1</span>")
        rows.append(f"<div class='pd-hist-row'><span class='pd-hist-date'>{_short_date(r.datetime, tz)}</span>"
                    f"<span class='pd-hist-match'>{_esc(r.home)}<span class='sc'>{score}</span>{_esc(r.away)}</span>"
                    f"<span class='pd-hist-pick'>{pick}</span><span class='pd-hist-res'>{res}</span></div>")
    return f"<div class='pd-hist'>{''.join(rows)}</div>"


def section_picks(tz: str) -> None:
    kind = st.segmented_control("Tipo de pick", PICK_VIEWS, default="Resultado", key="pd_pick_kind", required=True,
                                label_visibility="collapsed")
    if kind == "Resultado":
        n_bt, won_bt, roi_bt = PICKS_BACKTEST
        note = (f"<b>Pick:</b> favorito del modelo con {perf.FAVORITE_MIN:.0%} o más, sin que el mercado le dé más. "
                f"<b>No es una recomendación de apuesta:</b> en el backtest ({n_bt} picks) ganaron el {won_bt:.0%}, "
                f"pero a cuota de cierre quedaron en empate (ROI {roi_bt:+.1%}). Revisá las alineaciones ~1 h antes.")
    elif kind == "Otros mercados":
        note = ("<b>Picks de goles, córners y tarjetas</b> en tres niveles: <b>fijos</b> (90% o más), "
                "<b>intermedios</b> (80–90%) y <b>arriesgados</b> (65–80%, con 15 puntos sobre lo normal). Solo entran "
                "los que se ven al menos 10 puntos por encima de un partido medio de la competición, uno por partido, "
                "familia y nivel. En goles, cuando hay cuotas, cada pick vale lo menos entre la casa y el modelo "
                "propio: sale solo si los dos lo ven (así aciertan más que con cualquiera de los dos solo). Córners y "
                "tarjetas salen del modelo propio: se dejan afuera en los partidos en que se separa de la casa en "
                "quién es favorito. <b>No es una recomendación de apuesta.</b>")
    else:
        note = ("<b>Parlays del día</b> armados con los picks de goles, córners y tarjetas: una pata por partido, las más "
                "probables de cada nivel. La probabilidad del parlay es el producto de las patas. Abajo, cuántas veces "
                "habría salido cada parlay en los días de validación. <b>No es una recomendación de apuesta.</b>")
    st.markdown(f"<div class='pd-note'>{note}</div>", unsafe_allow_html=True)
    ctx = _day_context(tz)
    if ctx is None:
        return
    if kind == "Otros mercados":
        _picks_markets(ctx, tz)
    elif kind == "Parlays":
        _picks_parlays(ctx, tz)
    else:
        _picks_result(ctx, tz)


def _picks_result(ctx: DayContext, tz: str) -> None:
    items = [it for it in ctx.items if _matches_query(it.row, ctx.query)]
    picks, avoid, no_odds = [], [], 0
    for it in items:
        pred = it.pred
        if pred is None:
            continue
        if not pred.market:
            no_odds += 1
            continue
        odds = np.array([pd.to_numeric(it.row.get(c), errors="coerce") for c in ("odds_h", "odds_d", "odds_a")], float)
        pm = np.asarray(pred.market["p_1x2"], float)
        pk = perf.find_pick(pred.own, pm, odds)
        if pk is not None:
            picks.append((it, pk))
        k = perf.find_avoid(pred.own, pm)
        if k is not None:
            avoid.append((it, k))
    _day_summary(ctx, tz, f"{no_odds} partido{'s' if no_odds != 1 else ''} sin cuotas" if no_odds else "")

    _section_title(f"Picks ({len(picks)})", "Ordenados por valor según el modelo")
    if picks:
        picks.sort(key=lambda x: -x[1].value)
        st.markdown(_picks_html(picks, tz, ctx.now), unsafe_allow_html=True)
    else:
        st.markdown("<div class='pd-empty'>Ningún partido cumple la regla en este día: no hay un favorito claro del "
                    "modelo que el mercado no vea igual o más claro.</div>", unsafe_allow_html=True)
    if avoid:
        _section_title(f"Para evitar ({len(avoid)})", "El mercado ve un favorito claro y el modelo bastante menos")
        st.markdown(_avoid_html(avoid, tz), unsafe_allow_html=True)

    _section_title("Cómo les fue a los picks", "Partidos ya jugados, a cuota de cierre")
    codes = sorted(ctx.models, key=ORDERED_CODES.index)
    if st.button(f"Ver los picks de los últimos 30 días ({len(codes)} competiciones de este día)",
                 icon=":material/history:", key="pd_pick_record"):
        records, bar = [], st.progress(0.0)
        for n, code in enumerate(codes, start=1):
            bar.progress(n / len(codes), text=f"{comps.BY_CODE[code].name} ({n}/{len(codes)})…")
            try:
                rec = perf.pick_record(_backtest(code).matched)
            except mm.PredictionError:
                continue
            if len(rec):
                records.append(rec[rec["datetime"] >= rec["datetime"].max() - pd.Timedelta(days=30)])
        bar.empty()
        record = (pd.concat(records, ignore_index=True).sort_values("datetime", ascending=False)
                  if records else pd.DataFrame())
        if record.empty:
            st.markdown("<div class='pd-empty'>Sin picks con cuotas de cierre en los últimos 30 días de estas "
                        "competiciones.</div>", unsafe_allow_html=True)
        else:
            profit = record["profit"].sum()
            st.markdown(f"<div class='pd-summary'>Ganaron <b>{int(record['won'].sum())} de {len(record)}</b> "
                        f"({record['won'].mean():.0%}) · {profit:+.1f} unidades apostando 1 a cada uno "
                        f"(ROI {profit / len(record):+.1%})</div>", unsafe_allow_html=True)
            st.markdown(_record_html(record.head(40), tz), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Picks de goles, córners y tarjetas, y parlays del día
# ---------------------------------------------------------------------------


@st.cache_resource(ttl=MODEL_TTL_S, show_spinner=False, max_entries=40)
def _market_history(code: str) -> list[mp.MarketPick]:
    """Picks que la regla habría dado en los partidos de validación de la competición, con su resultado."""
    model = _competition_model(code)
    val = model.trained.val_predictions
    focus = val[val["competition"] == code]
    try:  # los partidos con cuotas se pronostican como hoy: con las de la casa
        odds = backtest.with_espn_over_under(_backtest(code).matched, code)
    except Exception:  # noqa: BLE001 — sin cuotas pasadas: el historial del modelo propio
        odds = None
    picks = mp.goal_history(focus if len(focus) >= 30 else val, model.trained.rho, odds)
    for count_model in _count_models_or_none(code).values():
        picks += mp.count_history(count_model)
    return picks


def _histories(codes: list[str]) -> list[mp.MarketPick]:
    out, bar = [], st.progress(0.0, text="Probando la regla en partidos ya jugados…") if len(codes) > 1 else None
    for n, code in enumerate(codes, start=1):
        if bar:
            bar.progress(n / len(codes), text=f"Probando la regla: {comps.BY_CODE[code].name} ({n}/{len(codes)})…")
        try:
            out += _market_history(code)
        except Exception:  # noqa: BLE001 — sin historial de una competición, el resto sigue
            continue
    if bar:
        bar.empty()
    return out


def _actual(item: DayItem, family: str) -> tuple[float, float] | None:
    """Goles, córners o tarjetas reales de un partido ya jugado (None si no se jugó o no hay dato)."""
    pred = item.pred
    if pred is None or pred.final_score is None:
        return None
    if family == "Goles":
        return float(pred.final_score[0]), float(pred.final_score[1])
    cols = {"Córners": ("h_corners", "a_corners"), "Tarjetas": ("h_cards", "a_cards")}[family]
    vals = [pd.to_numeric(item.row.get(c), errors="coerce") for c in cols]
    return (float(vals[0]), float(vals[1])) if all(pd.notna(v) for v in vals) else None


def _day_market_picks(ctx: DayContext) -> tuple[list[mp.MarketPick], int]:
    """Picks de goles, córners y tarjetas del día y cuántos partidos se dejaron afuera por separarse de la casa."""
    picks, skipped = [], 0
    for it in ctx.items:
        pred = it.pred
        if pred is None or not _matches_query(it.row, ctx.query):
            continue
        disagree = bool(pred.market) and mp.market_disagrees(pred.own, np.asarray(pred.market["p_1x2"], float))
        if disagree and not pred.anchored:
            skipped += 1
            continue
        groups, forecasts = _match_markets(it.code, pred)
        if pred.anchored:  # un pick de goles sale solo si la casa y el modelo propio lo ven (lo mínimo de los dos)
            groups = {**groups, "Goles": markets.consensus(groups["Goles"], markets.own_goal_selections(pred))}
        low = {fc.label for fc in forecasts.values() if fc.low_data}
        if disagree:  # córners y tarjetas salen del modelo propio, que se separa de la casa
            low |= set(groups) - {"Goles"}
            skipped += 1
        sels = [s for fam, group in groups.items() if fam not in low for s in group]
        for tier, sel in mp.match_picks(sels):
            actual = _actual(it, sel.family)
            hit = mp.selection_hit(sel, *actual, pred.home, pred.away) if actual is not None else None
            picks.append(mp.MarketPick(it.key, it.row["datetime"], it.code, pred.home, pred.away, tier, sel, hit))
    return picks, skipped


def _rate(df: pd.DataFrame, tier: str, family: str | None = None) -> tuple[int, int, float] | None:
    g = df[(df["tier"] == tier) & ((df["family"] == family) if family else True)]
    n = int(g["n"].sum())
    return (int(g["hits"].sum()), n, float((g["mean_p"] * g["n"]).sum() / n)) if n else None


def _hit_chip(hit: bool | None) -> str:
    if hit is None:
        return ""
    return "<span class='pd-pill ok'>✓ Salió</span>" if hit else "<span class='pd-pill miss'>✗ No salió</span>"


def _market_pick_cards(picks: list[mp.MarketPick], items: dict[str, DayItem], hist: pd.DataFrame, tz: str) -> str:
    cards = []
    for pk in picks:
        it = items[pk.key]
        teams = "".join(f"<div class='pd-hl-team'>{_crest(tid, name)}<span>{_esc(name)}</span></div>"
                        for name, tid in ((it.row["home"], it.home_id), (it.row["away"], it.away_id)))
        rate = _rate(hist, pk.tier, pk.sel.family)
        rate_html = f"{rate[0] / rate[1]:.0%}" if rate else "—"
        rate_title = (f"Picks de {pk.sel.family.lower()} de este nivel en partidos ya jugados: salieron {rate[0]} de "
                      f"{rate[1]} (el modelo decía {rate[2]:.0%})" if rate else "Sin historial")
        cards.append(
            "<div class='pd-pick-card'>"
            f"<div class='pd-pick-head'><span class='pd-hl-top'><b>{_local(pk.kickoff, tz):%H:%M}</b>"
            f"{_esc(comps.BY_CODE[pk.competition].name)}, {_esc(pk.sel.family.lower())}</span>{_hit_chip(pk.hit)}</div>"
            f"<div class='pd-hl-teams'>{teams}</div>"
            f"<div class='pd-pick-what' title='{_esc(pk.sel.text)}'>{_esc(pk.sel.text)}</div>"
            "<div class='pd-pick-grid'>"
            f"<div><span title='Con cuotas, lo menos entre la casa y el modelo propio'>Probabilidad</span>"
            f"<b>{pk.sel.p:.0%}</b></div>"
            f"<div><span title='En un partido medio de la competición'>Normal</span><b>{pk.sel.base:.0%}</b></div>"
            f"<div><span>Cuota justa</span><b>{pk.sel.fair_odds:.2f}</b></div>"
            f"<div><span title='{_esc(rate_title)}'>Histórico</span><b>{rate_html}</b></div>"
            "</div></div>")
    return f"<div class='pd-picks'>{''.join(cards)}</div>"


def _market_summary_html(hist: pd.DataFrame) -> str:
    head = "<tr><th>Nivel</th><th>Familia</th><th>Picks</th><th>Salieron</th><th>El modelo decía</th></tr>"
    rows = [f"<tr><td>{_esc(r.tier)}</td><td>{_esc(r.family)}</td><td>{r.n:,}</td><td>{r.hits / r.n:.0%}</td>"
            f"<td>{r.mean_p:.0%}</td></tr>".replace(",", ".") for r in hist.itertuples() if r.n]
    return f"<div class='pd-card'><table class='pd-mini'>{head}{''.join(rows)}</table></div>"


def _market_record_html(picks: list[mp.MarketPick], tz: str) -> str:
    rows = []
    for pk in picks:
        rows.append(
            f"<div class='pd-hist-row'><span class='pd-hist-date'>{_short_date(pk.kickoff, tz)}</span>"
            f"<span class='pd-hist-match'>{_esc(pk.home)} – {_esc(pk.away)}</span>"
            f"<span class='pd-hist-pick'><span class='pd-pill'>{_esc(pk.tier)} · {_esc(pk.sel.text)} · "
            f"{pk.sel.p:.0%}</span></span><span class='pd-hist-res'>{_hit_chip(pk.hit)}</span></div>")
    return f"<div class='pd-hist'>{''.join(rows)}</div>"


def _picks_markets(ctx: DayContext, tz: str) -> None:
    with st.spinner("Calculando goles, córners y tarjetas…"):
        picks, skipped = _day_market_picks(ctx)
    codes = sorted(ctx.models, key=ORDERED_CODES.index)
    history = _histories(codes)
    hist = mp.summary(history)
    counts = {t: sum(p.tier == t for p in picks) for t in mp.TIER_NAMES}
    _day_summary(ctx, tz, f"{sum(counts.values())} picks",
                 f"{skipped} partido{'s' if skipped != 1 else ''} sin picks de córners ni tarjetas porque el modelo se "
                 "separa de la casa" if skipped else "")
    items = {it.key: it for it in ctx.items}
    notes = {"Fijo": "90% o más", "Intermedio": "80–90%", "Arriesgado": "65–80%"}
    for tier in mp.TIER_NAMES:
        tier_picks = sorted((p for p in picks if p.tier == tier), key=lambda p: (-p.sel.p, p.kickoff))
        rate = _rate(hist, tier)
        extra = f" · en partidos ya jugados salieron {rate[0] / rate[1]:.0%} (decía {rate[2]:.0%})" if rate else ""
        _section_title(f"{tier}s ({len(tier_picks)})", notes[tier] + extra)
        if tier_picks:
            st.markdown(_market_pick_cards(tier_picks, items, hist, tz), unsafe_allow_html=True)
        else:
            st.markdown("<div class='pd-empty'>Ningún pick de este nivel en este día.</div>", unsafe_allow_html=True)

    _section_title("Cómo les fue", f"Partidos que el modelo no había visto, de las {len(codes)} competiciones del día")
    if len(hist):
        st.markdown(_market_summary_html(hist), unsafe_allow_html=True)
    if history and st.button("Ver los picks de los últimos 30 días", icon=":material/history:", key="pd_mk_record"):
        last = max(p.kickoff for p in history)
        recent = sorted((p for p in history if p.kickoff >= last - pd.Timedelta(days=30)), key=lambda p: p.kickoff,
                        reverse=True)
        won = sum(bool(p.hit) for p in recent)
        st.markdown(f"<div class='pd-summary'>Salieron <b>{won} de {len(recent)}</b> ({won / max(len(recent), 1):.0%}) "
                    "en los últimos 30 días con datos</div>", unsafe_allow_html=True)
        st.markdown(_market_record_html(recent[:60], tz), unsafe_allow_html=True)


def _parlay_html(parlay: mp.Parlay, sim: pd.DataFrame, tz: str) -> str:
    legs = "".join(
        f"<div class='pd-parlay-leg'><span class='t'>{_local(leg.kickoff, tz):%H:%M}</span>"
        f"<span class='what' title='{_esc(leg.sel.text)}'>{_esc(leg.sel.text)}</span>"
        f"<span class='p'>{leg.sel.p:.0%}{'' if leg.hit is None else (' ✓' if leg.hit else ' ✗')}</span>"
        f"<span class='match'>{_esc(leg.home)} – {_esc(leg.away)} · {_esc(leg.sel.family)}</span></div>"
        for leg in parlay.legs)
    days = sim[sim["name"] == parlay.name]
    hist_html = f"{days['hit'].mean():.0%}" if len(days) else "—"
    hist_title = (f"Con la misma regla, este parlay salió {int(days['hit'].sum())} de {len(days)} días de validación "
                  f"(el modelo le daba {days['p'].mean():.0%} en promedio)" if len(days) else "Sin historial")
    status = "" if parlay.hit is None else (" · ✓ salió" if parlay.hit else " · ✗ no salió")
    return (f"<div class='pd-parlay'><div class='pd-parlay-head'><b>{_esc(parlay.name)}</b>"
            f"<span>{len(parlay.legs)} patas{status}</span></div>{legs}"
            "<div class='pd-parlay-foot'>"
            f"<div><span title='Producto de las patas'>Probabilidad</span><b>{parlay.p:.0%}</b></div>"
            f"<div><span>Cuota justa</span><b>{parlay.fair_odds:.2f}</b></div>"
            f"<div><span title='{_esc(hist_title)}'>Histórico</span><b>{hist_html}</b></div></div></div>")


def _picks_parlays(ctx: DayContext, tz: str) -> None:
    with st.spinner("Calculando goles, córners y tarjetas…"):
        picks, skipped = _day_market_picks(ctx)
    codes = sorted(ctx.models, key=ORDERED_CODES.index)
    sim = mp.simulate_parlays(_histories(codes))
    parlays = mp.build_parlays(picks)
    _day_summary(ctx, tz, f"{len(picks)} picks para armar",
                 f"{skipped} partido{'s' if skipped != 1 else ''} sin córners ni tarjetas por separarse de la casa"
                 if skipped else "")
    if not parlays:
        st.markdown("<div class='pd-empty'>No hay picks suficientes para armar parlays en este día (cada parlay necesita "
                    "al menos 2 partidos distintos del mismo nivel).</div>", unsafe_allow_html=True)
    else:
        _section_title("Parlays del día", "El número chico de cada pata es su probabilidad según el modelo")
        st.markdown("<div class='pd-parlays'>" + "".join(_parlay_html(p, sim, tz) for p in parlays.values()) + "</div>",
                    unsafe_allow_html=True)
    if len(sim):
        _section_title("Cómo les habría ido", f"Un parlay por día con la misma regla, en partidos que el modelo no había "
                                              f"visto ({len(codes)} competiciones del día)")
        rows = []
        for name, _, _ in mp.PARLAYS:
            d = sim[sim["name"] == name]
            if len(d):
                rows.append(f"<tr><td>{_esc(name)}</td><td>{len(d)}</td><td>{int(d['hit'].sum())}</td>"
                            f"<td>{d['hit'].mean():.0%}</td><td>{d['p'].mean():.0%}</td><td>{d['legs'].mean():.1f}</td></tr>")
        head = ("<tr><th>Parlay</th><th>Días</th><th>Salieron</th><th>%</th><th>El modelo decía</th>"
                "<th>Patas</th></tr>")
        st.markdown(f"<div class='pd-card'><table class='pd-mini'>{head}{''.join(rows)}</table></div>",
                    unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Mercados: goles, córners y tarjetas
# ---------------------------------------------------------------------------


def _count_models_or_none(code: str) -> dict[str, cc.CountModel]:
    try:
        return _count_models(code)
    except Exception:  # noqa: BLE001 — sin córners ni tarjetas, los goles siguen
        return {}


def _match_markets(code: str, pred: mm.MatchPrediction
                   ) -> tuple[dict[str, list[markets.Selection]], dict[str, cc.CountForecast]]:
    """Selecciones de cada familia (Goles, Córners, Tarjetas) y lo esperado de córners y tarjetas."""
    groups = {"Goles": markets.goal_selections(pred)}
    forecasts = {}
    for stat, model in _count_models_or_none(code).items():
        try:
            fc = cc.forecast(model, pred.home, pred.away, pred.competition, pred.match_id, pred.neutral)
        except (KeyError, ValueError):
            continue
        forecasts[stat] = fc
        groups[fc.label] = markets.count_selections(fc, pred.home, pred.away)
    return groups, forecasts


def _mk_cell(sel: markets.Selection | None) -> str:
    if sel is None:
        return "<td>—</td>"
    base = f"Partido medio de la competición: {sel.base:.0%} · " if sel.base is not None else ""
    title = f"{base}cuota justa {sel.fair_odds:.2f}"
    hot = " class='hot'" if sel.p >= markets.CONFIDENT else ""
    return f"<td{hot} title='{_esc(title)}'><span>{sel.p:.0%}</span><small>{sel.fair_odds:.2f}</small></td>"


def _mk_table(head: list[str], rows: list[tuple[str | None, list[markets.Selection | None]]]) -> str:
    """Tabla de probabilidades: una columna de etiqueta (si la fila la trae) y una por selección. Con tres
    columnas de valores o más, la cuota justa va debajo del porcentaje para que entre."""
    labeled = rows[0][0] is not None
    n_values = len(head) - (1 if labeled else 0)
    cols = ("<col style='width:33%'>" if labeled else "") + "<col>" * n_values
    thead = "<tr>" + "".join(f"<th title='{_esc(h)}'>{_esc(h)}</th>" for h in head) + "</tr>"
    body = "".join("<tr>" + (f"<td title='{_esc(label)}'>{_esc(label)}</td>" if labeled else "")
                   + "".join(_mk_cell(c) for c in cells) + "</tr>" for label, cells in rows)
    stack = " stack" if n_values >= 3 else ""
    return f"<table class='pd-mk{stack}'><colgroup>{cols}</colgroup>{thead}{body}</table>"


def _find(sels: list[markets.Selection], market: str, label: str) -> markets.Selection | None:
    return next((s for s in sels if s.market == market and s.label == label), None)


def _over_under_table(sels: list[markets.Selection], market: str, lines: tuple[float, ...]) -> str:
    rows = [(f"{line:g}", [_find(sels, market, f"Más de {line:g}"), _find(sels, market, f"Menos de {line:g}")])
            for line in lines]
    return _mk_table(["Línea", "Más", "Menos"], rows)


def _team_lines_table(sels: list[markets.Selection], prefix: str, home: str, away: str,
                      lines: tuple[float, ...]) -> str:
    rows = [(name, [_find(sels, f"{prefix} de {name}", f"Más de {line:g}") for line in lines]) for name in (home, away)]
    return _mk_table(["Más de"] + [f"{line:g}" for line in lines], rows)


def _over_under_note(pred: mm.MatchPrediction) -> str:
    """Más/menos de 2.5 frente a la casa y, si el modelo se separa OU_EDGE o más, cómo salió eso en la liga."""
    market = pred.market.get("over25") if pred.market else None
    if market is None:
        return ""
    over_edge = pred.over25 - market
    side, edge = ("más", over_edge) if over_edge >= 0 else ("menos", -over_edge)
    text = f"Casa: más de 2.5 {market:.0%} · modelo {pred.over25:.0%}."
    note = ""
    if edge >= vh.OU_EDGE:
        history = _over_under_history(pred.competition)
        note = _vh_note(history.for_over_under(side) if history is not None else None)
    return f"<div class='pd-vh'>{_esc(text)}</div>{note}"


def _goals_card(pred: mm.MatchPrediction, sels: list[markets.Selection]) -> str:
    base = pred.base_home + pred.base_away
    sub = (f"Esperados {pred.lam_home + pred.lam_away:.1f} ({pred.lam_home:.1f} – {pred.lam_away:.1f})"
           + (f" · partido medio {base:.1f}" if np.isfinite(base) else ""))
    dc = [_find(sels, "Doble oportunidad", c) for c in ("1X", "X2", "12")]
    by2 = [_find(sels, "Ganar por 2 o más", n) for n in (pred.home, pred.away)]
    return ("<div class='pd-mk-card'><div class='pd-mk-title'>Goles</div>"
            f"<div class='pd-mk-sub'>{_esc(sub)}</div>"
            f"<div class='pd-mk-label'>Total</div>{_over_under_table(sels, 'Total de goles', markets.GOAL_LINES)}"
            f"{_over_under_note(pred)}"
            "<div class='pd-mk-label'>Ambos anotan · doble oportunidad</div>"
            + _mk_table(["", "Sí", "No"], [("Ambos anotan", [_find(sels, "Ambos anotan", "Sí"),
                                                             _find(sels, "Ambos anotan", "No")])])
            + _mk_table(["", "1X", "X2", "12"], [("Doble oport.", dc)])
            + "<div class='pd-mk-label'>Goles de cada equipo</div>"
            + _team_lines_table(sels, "Goles", pred.home, pred.away, markets.TEAM_GOAL_LINES)
            + "<div class='pd-mk-label'>Gana por 2 o más</div>"
            + _mk_table([pred.home, pred.away], [(None, by2)])
            + "</div>")


def _count_card(fc: cc.CountForecast | None, sels: list[markets.Selection] | None, label: str,
                pred: mm.MatchPrediction) -> str:
    if fc is None or not sels:
        return (f"<div class='pd-mk-card'><div class='pd-mk-title'>{label}</div><div class='pd-mk-empty'>"
                "ESPN no publica este dato para esta competición (o hay muy pocos partidos con él).</div></div>")
    spec = cc.STATS[fc.stat]
    unit = label.lower()
    sub = (f"Esperados {fc.mu_total:.1f} ({fc.mu_home:.1f} – {fc.mu_away:.1f}) · partido medio "
           f"{fc.league_home + fc.league_away:.1f}" + (" · pocos datos de algún equipo" if fc.low_data else ""))
    market = "Quién saca más córners" if fc.stat == "corners" else "Quién recibe más tarjetas"
    more = [_find(sels, market, k) for k in (pred.home, "Iguales", pred.away)]
    return (f"<div class='pd-mk-card'><div class='pd-mk-title'>{label}</div><div class='pd-mk-sub'>{_esc(sub)}</div>"
            f"<div class='pd-mk-label'>Total</div>{_over_under_table(sels, f'Total de {unit}', spec['total_lines'])}"
            f"<div class='pd-mk-label'>{'Quién saca más' if fc.stat == 'corners' else 'Quién recibe más'}</div>"
            + _mk_table([pred.home, "Iguales", pred.away], [(None, more)])
            + f"<div class='pd-mk-label'>{label} de cada equipo</div>"
            + _team_lines_table(sels, label, pred.home, pred.away, spec["team_lines"])
            + "</div>")


def _market_tables_html(pred: mm.MatchPrediction, groups: dict, forecasts: dict) -> str:
    return ("<div class='pd-mk-grid'>" + _goals_card(pred, groups["Goles"])
            + _count_card(forecasts.get("corners"), groups.get("Córners"), "Córners", pred)
            + _count_card(forecasts.get("cards"), groups.get("Tarjetas"), "Tarjetas", pred) + "</div>")


def _mk_highlights_html(entries: list[tuple[DayItem, dict, dict]], tz: str, per_family: int = 8) -> str:
    cards = []
    for family in markets.FAMILIES:
        best = []
        for it, groups, forecasts in entries:
            low = any(fc.low_data for fc in forecasts.values() if fc.label == family)
            sel = markets.highlight(groups.get(family, [])) if not low else None
            if sel is not None:
                best.append((sel, it))
        best.sort(key=lambda x: -x[0].p)
        rows = "".join(
            f"<div class='pd-mk-row'><span class='what' title='{_esc(sel.text)}'>{_esc(sel.text)}</span>"
            f"<span class='p'>{sel.p:.0%}<small>cuota {sel.fair_odds:.2f}</small>"
            f"<small title='En un partido medio de la competición'>medio {sel.base:.0%}</small></span>"
            f"<span class='match'>{_local(it.row['datetime'], tz):%H:%M} · {_esc(it.row['home'])} – "
            f"{_esc(it.row['away'])}</span></div>"
            for sel, it in best[:per_family])
        if not rows:
            rows = "<div class='pd-mk-row'><span class='match'>Ningún partido llega al 60% en estos mercados.</span></div>"
        cards.append(f"<div class='pd-mk-card'><div class='pd-mk-title'>{family}</div>{rows}</div>")
    return f"<div class='pd-mk-hl'>{''.join(cards)}</div>"


def _checks_html(checks: list[markets.Check]) -> str:
    head = ("<tr><th>Mercado</th><th>Acierta</th>"
            "<th title='Partidos en que el modelo daba 65% o más a un lado'>Con 65% o más</th></tr>")
    rows = []
    for c in checks:
        conf = (f"{c.confident_hits / c.confident_n:.0%} <small>de {c.confident_n:,}".replace(",", ".")
                + (f" · decía {c.confident_mean:.0%}" if np.isfinite(c.confident_mean) else "") + "</small>"
                if c.confident_n else "<small>ninguno</small>")
        rows.append(f"<tr><td>{_esc(c.market)} <small>· {c.n:,} partidos</small></td>".replace(",", ".")
                    + f"<td>{c.hits / c.n:.0%}</td><td>{conf}</td></tr>")
    return f"<div class='pd-card'><table class='pd-mini'>{head}{''.join(rows)}</table></div>"


@st.cache_resource(ttl=MODEL_TTL_S, show_spinner=False, max_entries=40)
def _competition_checks(code: str) -> list[list[markets.Check]]:
    """Aciertos de goles, córners y tarjetas de la competición en sus partidos de validación."""
    model = _competition_model(code)
    val = model.trained.val_predictions
    focus = val[val["competition"] == code]
    groups = [markets.goal_checks(focus if len(focus) >= 30 else val, model.trained.rho)]
    groups += [markets.count_checks(m) for m in _count_models_or_none(code).values()]
    return groups


def section_markets(tz: str) -> None:
    st.markdown(
        "<div class='pd-note'>Probabilidad de cada mercado y su <b>cuota justa</b> (1 ÷ probabilidad). Los goles "
        "salen de las cuotas de la casa cuando las hay (predicen mejor que el modelo) y si no, del modelo propio. "
        "Pasá el mouse (o tocá) una celda para ver lo que pasa en "
        "un partido medio de la competición. Córners y tarjetas salen de un modelo aparte por equipo con datos de "
        "ESPN: aciertan bien quién saca más córners y poco más que la media de la liga en los totales. "
        "<b>No es una recomendación de apuesta.</b></div>", unsafe_allow_html=True)
    ctx = _day_context(tz)
    if ctx is None:
        return
    items = [it for it in ctx.items if it.pred is not None and _matches_query(it.row, ctx.query)]
    _day_summary(ctx, tz)
    if not items:
        st.markdown("<div class='pd-empty'>Ningún partido con predicción para mostrar.</div>", unsafe_allow_html=True)
        return
    with st.spinner("Calculando córners y tarjetas…"):
        entries = [(it, *_match_markets(it.code, it.pred)) for it in items]

    _section_title("Lo más claro del día", "Mercados que en un partido medio están cerca del 50%")
    st.markdown(_mk_highlights_html(entries, tz), unsafe_allow_html=True)

    _section_title("Mercados de un partido", "En azul, 65% o más · el número chico es la cuota justa")
    keys = [it.key for it, _, _ in entries]
    labels = {it.key: f"{_local(it.row['datetime'], tz):%H:%M} · {it.row['home']} – {it.row['away']} · "
                      f"{comps.BY_CODE[it.code].name}" for it, _, _ in entries}
    chosen = st.selectbox("Partido", keys, format_func=labels.get, key=f"pd_mk_match_{ctx.day}",
                          label_visibility="collapsed")
    it, groups, forecasts = entries[keys.index(chosen)]
    st.markdown(_market_tables_html(it.pred, groups, forecasts), unsafe_allow_html=True)

    _section_title("Qué tan confiable es", "Partidos que el modelo no había visto, de las competiciones del día")
    checks = markets.merge_checks([g for code in dict.fromkeys(i.code for i in items)
                                   for g in _competition_checks(code)])
    st.markdown(_checks_html(checks), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Comparar: la cuota de tu casa contra el precio justo
# ---------------------------------------------------------------------------

VERDICT_PILL = {oc.VALUE: "ok", oc.FAIR: "val", oc.NO_VALUE: "miss"}


def _reference_note(row: pd.Series, from_odds: bool) -> str:
    if not from_odds:
        return ("<div class='pd-note'><b>Este partido no tiene cuotas de referencia</b>: la probabilidad es la del "
                "modelo propio, que en partidos ya jugados acierta menos que la casa. Tomá el veredicto con cuidado."
                "</div>")
    odds = [float(row[c]) for c in ("odds_h", "odds_d", "odds_a")]
    margin = sum(1 / o for o in odds) - 1
    return (f"<div class='pd-note'>Referencia: cuotas de DraftKings (vía ESPN) {odds[0]:.2f} · {odds[1]:.2f} · "
            f"{odds[2]:.2f}, con {margin:.1%} de margen que se le quita por el método de potencia. Los demás mercados "
            "salen de los goles que implican esas cuotas.</div>")


def _bet_name(price: oc.FairPrice) -> str:
    """El nombre de la apuesta sin la columna del mercado (en el celular no entran las dos)."""
    if price.group == "Empate no válido":
        return f"{price.label} (empate no válido)"
    if price.group == "Total de goles":
        return f"{price.label} goles"
    if price.group == "Ambos anotan":
        return f"Ambos anotan: {price.label.lower()}"
    return price.label


def _compare_table(prices: list[oc.FairPrice]) -> pd.DataFrame:
    # "Tu cuota" al lado de la apuesta: en el celular las demás columnas quedan a la derecha, deslizando.
    return pd.DataFrame({
        "Apuesta": [_bet_name(p) for p in prices],
        "Tu cuota": np.full(len(prices), np.nan),
        "Justa": [round(p.fair_odds, 2) for p in prices],
        "Mínima": [round(p.min_odds, 2) for p in prices],
        "Prob.": [f"{p.p_win:.0%}" + (f" (+{p.p_push:.0%})" if p.p_push else "") for p in prices],
    })


def _stake_text(stake: float, bank: float) -> str:
    if stake <= 0:
        return "—"
    return f"{stake * bank:,.0f}" if bank > 0 else f"{stake:.1%}"


def _compare_results_html(rows: list[tuple[oc.FairPrice, oc.Evaluation]], bank: float) -> str:
    order = {oc.VALUE: 0, oc.FAIR: 1, oc.NO_VALUE: 2}
    cards = []
    for price, ev in sorted(rows, key=lambda r: (order[r[1].verdict], -r[1].ev)):
        cards.append(
            "<div class='pd-pick-card'><div class='pd-pick-head'>"
            f"<span class='pd-hl-top'>{_esc(price.group)}</span>"
            f"<span class='pd-pill {VERDICT_PILL[ev.verdict]}'>{ev.verdict}</span></div>"
            f"<div class='pd-pick-what'>{_esc(price.label)}</div><div class='pd-pick-grid'>"
            f"<div><span>Cuota</span><b>{ev.odds:.2f}</b></div>"
            f"<div><span>Justa</span><b>{price.fair_odds:.2f}</b></div>"
            f"<div><span title='Ganancia esperada por cada unidad apostada'>Valor</span><b>{ev.ev:+.1%}</b></div>"
            f"<div><span>Apostar</span><b>{_stake_text(ev.stake, bank)}</b></div></div>"
            + (f"<div class='pd-note' style='margin:8px 0 0'>{ev.stake:.1%} de tu bank (un cuarto de Kelly)</div>"
               if ev.stake > 0 else "") + "</div>")
    return f"<div class='pd-picks'>{''.join(cards)}</div>"


def section_compare(tz: str) -> None:
    st.markdown("<div class='pd-note'>Escribí la cuota que te da tu casa de apuestas y te digo si paga más de lo que "
                "vale la apuesta. <b>Ninguna apuesta es segura.</b></div>", unsafe_allow_html=True)
    with st.expander("Cómo se calcula"):
        st.markdown(
            "- **Cuota justa:** la de las cuotas de referencia del partido (DraftKings) sin el margen de la casa, por "
            "el método de potencia. En partidos ya jugados aciertan más que el modelo propio.\n"
            f"- **Mínima:** la justa con {oc.CUSHION:.0%} menos de probabilidad, por si la referencia también se "
            "equivoca. Desde ahí, tu cuota es **Con valor**.\n"
            f"- **Precio justo:** no llega a la mínima, pero perdés menos del {oc.FAIR_BAND:.0%} esperado.\n"
            f"- **Apostar:** {oc.KELLY_FRACTION:.0%} del criterio de Kelly, con tope del {oc.MAX_STAKE:.0%} del bank.\n"
            "- **Sin cuotas de referencia** (algunos partidos de copa), la probabilidad es la del modelo propio y la "
            "página lo avisa.")
    ctx = _day_context(tz)
    if ctx is None:
        return
    items = [it for it in ctx.items if it.pred is not None and _matches_query(it.row, ctx.query)]
    _day_summary(ctx, tz)
    if not items:
        st.markdown("<div class='pd-empty'>Ningún partido con predicción para comparar.</div>", unsafe_allow_html=True)
        return
    keys = [it.key for it in items]
    labels = {it.key: f"{_local(it.row['datetime'], tz):%H:%M} · {it.row['home']} – {it.row['away']} · "
                      f"{comps.BY_CODE[it.code].name}" for it in items}
    c1, c2 = st.columns([3, 1])
    wanted = str(st.query_params.get(COMPARE_PARAM, ""))
    chosen = c1.selectbox("Partido", keys, index=keys.index(wanted) if wanted in keys else 0, format_func=labels.get,
                          key=f"pd_cmp_match_{ctx.day}")
    bank = c2.number_input("Tu bank", min_value=0.0, value=8000.0, step=500.0, format="%.0f", key="pd_cmp_bank",
                           help="Para pasar el monto sugerido de % del bank a dinero. 0: solo el porcentaje.")
    it = items[keys.index(chosen)]
    matrix, from_odds = oc.reference_matrix(it.pred, it.row)
    st.markdown(_reference_note(it.row, from_odds), unsafe_allow_html=True)

    prices = oc.fair_prices(matrix, it.pred.home, it.pred.away)
    edited = st.data_editor(
        _compare_table(prices), key=f"pd_cmp_{ctx.day}_{it.key}", hide_index=True, width="stretch",
        disabled=["Apuesta", "Justa", "Mínima", "Prob."],
        column_config={
            "Tu cuota": st.column_config.NumberColumn(min_value=1.01, max_value=1000.0, step=0.01, format="%.2f",
                                                      help="La cuota decimal que te da tu casa"),
            "Justa": st.column_config.NumberColumn(format="%.2f", help="Cuota sin margen de la casa"),
            "Mínima": st.column_config.NumberColumn(format="%.2f", help="Desde esta cuota, tiene valor"),
            "Prob.": st.column_config.TextColumn(help="De ganar la apuesta; entre paréntesis, de que te "
                                                      "devuelvan la plata (empate no válido)"),
        })
    rows = [(price, oc.evaluate(price, float(odds))) for price, odds in zip(prices, edited["Tu cuota"])
            if pd.notna(odds) and float(odds) > 1]
    if not rows:
        st.markdown("<div class='pd-empty'>Escribí tus cuotas en la columna <b>Tu cuota</b> (por ejemplo 1.45) y "
                    "acá aparece el veredicto de cada una.</div>", unsafe_allow_html=True)
        return
    n_value = sum(ev.verdict == oc.VALUE for _, ev in rows)
    _section_title("Veredicto", f"{n_value} de {len(rows)} con valor")
    st.markdown(_compare_results_html(rows, bank), unsafe_allow_html=True)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _espn_team_ids(code: str) -> dict[str, str]:
    """Nombre de ESPN → id de equipo (para los escudos), del listado de equipos de la competición."""
    try:
        resp = requests.get(f"{espn_source.ESPN}/{code}/teams", headers=espn_source.HTTP_HEADERS, timeout=(6, 20))
        resp.raise_for_status()
        teams = resp.json()["sports"][0]["leagues"][0]["teams"]
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return {}
    out = {}
    for entry in teams:
        team = entry.get("team") or {}
        for name in (team.get("displayName"), team.get("shortDisplayName")):
            if name and team.get("id"):
                out[name] = str(team["id"])
    return out


def _team_crest_id(code: str, data: mm.LeagueData, team: str) -> str | None:
    """Id de ESPN del equipo: de los propios partidos (ligas de ESPN) o, si no hay (Understat), del listado
    de equipos de ESPN por nombre parecido (0.85 o más)."""
    m = data.matches
    for side in ("home", "away"):
        if f"{side}_id" in m:
            ids = m.loc[m[side] == team, f"{side}_id"].dropna()
            if len(ids):
                return str(ids.iloc[-1])
    names = _espn_team_ids(code)
    if not names:
        return None
    best = max(names, key=lambda n: mm.team_similarity(team, n))
    return names[best] if mm.team_similarity(team, best) >= 0.85 else None


def _compare_html(pred: mm.MatchPrediction, crest_ids: tuple[str | None, str | None]) -> str:
    """Los dos equipos enfrentados, dato por dato; en negrita el mejor de cada fila."""
    h, a = pred.home_snap, pred.away_snap
    rh, ra = h["recent_rows"], a["recent_rows"]
    att_h, def_h = pred.attack_defense("home")
    att_a, def_a = pred.attack_defense("away")
    sig = pred.signal_short
    rows = [("Ataque (1.00 = media)", att_h, att_a, True, "{:.2f}"),
            ("Defensa (menos es mejor)", def_h, def_a, False, "{:.2f}")]
    if pred.signal_name != "goles":
        rows += [(f"{sig} a favor", rh["sf"].mean(), ra["sf"].mean(), True, "{:.2f}"),
                 (f"{sig} en contra", rh["sa"].mean(), ra["sa"].mean(), False, "{:.2f}")]
    rows += [("Goles a favor", rh["gf"].mean(), ra["gf"].mean(), True, "{:.2f}"),
             ("Goles en contra", rh["ga"].mean(), ra["ga"].mean(), False, "{:.2f}"),
             ("Puntos, últimos 5", h["form_rows"]["pts"].sum(), a["form_rows"]["pts"].sum(), True, "{:.0f}"),
             ("Puntos de local / visitante", h["venue_rows"]["pts"].sum(), a["venue_rows"]["pts"].sum(), True, "{:.0f}"),
             ("Días de descanso", h["rest_days"], a["rest_days"], None, "{:.0f}")]
    html = ["<div class='pd-card'><div class='pd-cmp-head'>"
            f"<span>{_crest(crest_ids[0], pred.home)}<b>{_esc(pred.home)}</b></span>"
            f"<span class='pd-cmp-l'>últimos {len(rh)} / {len(ra)} partidos</span>"
            f"<span>{_crest(crest_ids[1], pred.away)}<b>{_esc(pred.away)}</b></span></div>"]
    html.append("<div class='pd-cmp-row'>" + f"<span class='pd-cmp-v'>{_form_html(h['form_rows'])}</span>"
                "<span class='pd-cmp-l'>Racha</span>" + f"<span class='pd-cmp-v'>{_form_html(a['form_rows'])}</span></div>")
    for label, vh, va, higher, fmt in rows:
        best_h = higher is not None and (vh > va if higher else vh < va)
        best_a = higher is not None and (va > vh if higher else va < vh)
        html.append("<div class='pd-cmp-row'>"
                    f"<span class='pd-cmp-v{' best' if best_h else ''}'>{fmt.format(vh)}</span>"
                    f"<span class='pd-cmp-l'>{_esc(label)}</span>"
                    f"<span class='pd-cmp-v{' best' if best_a else ''}'>{fmt.format(va)}</span></div>")
    return "".join(html) + "</div>"


def _recent_html(name: str, crest_id: str | None, snap: dict, pred: mm.MatchPrediction, tz: str) -> str:
    rows = snap["recent_rows"].iloc[::-1]
    sig = pred.signal_short if pred.signal_name != "goles" else None
    head = (f"<div class='pd-rec-row head'><span>Fecha</span><span></span><span>Rival</span><span>Res.</span>"
            f"<span style='text-align:right'>{_esc(sig) if sig else ''}</span></div>")
    items = []
    for r in rows.itertuples():
        letter = "G" if r.gf > r.ga else ("E" if r.gf == r.ga else "P")
        xg = f"{r.sf:.1f}–{r.sa:.1f}" if sig and pd.notna(r.sf) and pd.notna(r.sa) else ""
        venue = "L" if r.venue == "h" else "V"
        items.append(f"<div class='pd-rec-row'><span class='pd-hist-date'>{_short_date(r.datetime, tz)}</span>"
                     f"<span class='pd-rec-venue' title='{'Local' if venue == 'L' else 'Visitante'}'>{venue}</span>"
                     f"<span class='pd-rec-opp'>{_esc(r.opp)}</span>"
                     f"<span class='pd-rec-res'><span class='pd-form'><i class='{letter}'>{letter}</i></span>"
                     f"{int(r.gf)}-{int(r.ga)}</span><span class='pd-rec-xg'>{xg}</span></div>")
    return (f"<div class='pd-hist'><div class='pd-rec-title'>{_crest(crest_id, name)}{_esc(name)}"
            f"<small>· últimos {len(rows)}</small></div>{head}{''.join(items)}</div>")


def _h2h_html(data: mm.LeagueData, home: str, away: str, tz: str, limit: int = 6) -> str:
    m = data.matches
    both = m[m["played"] & (((m["home"] == home) & (m["away"] == away)) | ((m["home"] == away) & (m["away"] == home)))]
    both = both.sort_values("datetime", ascending=False).head(limit)
    if both.empty:
        return ("<div class='pd-empty'>No se enfrentaron en los datos descargados (las últimas temporadas de esta "
                "competición).</div>")
    rows = []
    for r in both.itertuples():
        d = _local(r.datetime, tz)
        comp = comps.BY_CODE[r.competition].name if r.competition in comps.BY_CODE else r.competition
        rows.append(f"<div class='pd-hist-row'><span class='pd-hist-date'>{d.day} {MONTHS_SHORT[d.month - 1]} {d.year}"
                    f"</span><span class='pd-hist-match'>{_esc(r.home)}<span class='sc'>{int(r.hg)}-{int(r.ag)}</span>"
                    f"{_esc(r.away)}</span><span class='pd-hist-pick'><span class='pd-pill'>{_esc(comp)}</span></span>"
                    "<span class='pd-hist-res'></span></div>")
    return f"<div class='pd-hist'>{''.join(rows)}</div>"


def section_manual(tz: str) -> None:
    with st.container(key="pd_manual_form"):
        code = st.selectbox("Liga o copa", ORDERED_CODES, key="pd_m_code",
                            format_func=lambda c: f"{comps.BY_CODE[c].name} · {comps.BY_CODE[c].region}")
        model = _model_or_error(code)
        if model is None:
            return
        teams = model.data.teams
        c1, c2 = st.columns(2)
        with c1:
            home = st.selectbox("Local", teams, index=0, key=f"pd_m_home_{code}")
        with c2:
            away = st.selectbox("Visitante", teams, index=min(1, len(teams) - 1), key=f"pd_m_away_{code}")
        run = st.button("Correr modelo", type="primary", icon=":material/play_arrow:", width="stretch",
                        disabled=home == away)
        if home == away:
            st.caption("Elige dos equipos distintos.")
    if run:
        st.session_state["pd_manual"] = (code, home, away)

    request = st.session_state.get("pd_manual")
    if not request or request[0] != code:
        st.markdown(f"<div class='pd-note'>Si el partido está en el calendario de los próximos "
                    f"{mm.FIXTURE_HORIZON_DAYS} días se usa su fecha (y sus cuotas); si no, todos los datos "
                    "disponibles hasta hoy.</div>", unsafe_allow_html=True)
        return

    code, home, away = request
    comp = comps.BY_CODE[code]
    try:
        pred = comps.predict_fixture(comp, model, home, away)
    except mm.PredictionError as exc:
        st.warning(str(exc))
        return
    crest_ids = (_team_crest_id(code, model.data, pred.home), _team_crest_id(code, model.data, pred.away))

    _match_card(pred, tz, key="manual", show_date=True, with_detail=False, crest_ids=crest_ids)
    left, right = st.columns([1.1, 1])
    with left:
        _section_title("Cara a cara")
        st.markdown(_compare_html(pred, crest_ids), unsafe_allow_html=True)
    with right:
        _section_title("Modelo y mercado")
        st.markdown(f"<div class='pd-card pd-detail'>{_model_table_html(pred)}{_model_footer_html(pred)}</div>",
                    unsafe_allow_html=True)
    _section_title("Mercados", "En azul, 65% o más · el número chico es la cuota justa")
    with st.spinner("Calculando córners y tarjetas…"):
        groups, forecasts = _match_markets(code, pred)
    st.markdown(_market_tables_html(pred, groups, forecasts), unsafe_allow_html=True)
    _section_title("Últimos partidos", "L = local · V = visitante")
    c1, c2 = st.columns(2)
    for col, name, snap, cid in ((c1, pred.home, pred.home_snap, crest_ids[0]),
                                 (c2, pred.away, pred.away_snap, crest_ids[1])):
        with col:
            st.markdown(_recent_html(name, cid, snap, pred, tz), unsafe_allow_html=True)
    _section_title("Entre ellos", "Últimos enfrentamientos en los datos")
    st.markdown(_h2h_html(model.data, pred.home, pred.away, tz), unsafe_allow_html=True)


def _backtest_row(code: str, r: backtest.BacktestResult) -> dict:
    return {
        "Competición": comps.BY_CODE[code].name,
        "Partidos": r.n_matched,
        "Modelo": round(r.ll_model, 4),
        "Mercado": round(r.ll_market, 4),
        "Distancia": round(r.gap, 4),
        "Peso del modelo en la mezcla": f"{r.alpha:.0%}",
        "Over/Under modelo": round(r.ll_ou_model, 4) if r.ll_ou_model is not None else None,
        "Over/Under mercado": round(r.ll_ou_market, 4) if r.ll_ou_market is not None else None,
    }


def _short_date(ts: pd.Timestamp, tz: str) -> str:
    d = _local(ts, tz)
    return f"{WEEKDAYS_SHORT[d.weekday()]} {d.day} {MONTHS_SHORT[d.month - 1]}"


def _outcome_name(k: int, home: str, away: str) -> str:
    return (f"1 · {home}", "X · Empate", f"2 · {away}")[k]


def _kpis_html(tiles: list[tuple[str, str, str]]) -> str:
    return "<div class='pd-kpis'>" + "".join(
        f"<div class='pd-kpi'><div class='pd-kpi-label'>{_esc(label)}</div><div class='pd-kpi-value'>{_esc(value)}</div>"
        f"<div class='pd-kpi-sub'>{_esc(sub)}</div></div>" for label, value, sub in tiles) + "</div>"


def _calibration_svg(model: pd.DataFrame, market: pd.DataFrame | None) -> str:
    """Calibración en SVG con los colores del tema (cambian solos entre claro y oscuro): el modelo en azul,
    el mercado en gris con marcadores huecos, la diagonal perfecta tenue. Cada punto tiene un área de 24px
    con su tooltip (<title>)."""
    w, h, ml, mr, mt, mb = 420, 312, 40, 70, 24, 42
    px = lambda v: ml + v * (w - ml - mr)  # noqa: E731
    py = lambda v: h - mb - v * (h - mt - mb)  # noqa: E731
    parts = [f"<svg class='pd-cal-svg' viewBox='0 0 {w} {h}' role='img' "
             "aria-label='Calibración: lo que decía la probabilidad frente a lo que pasó'>"]
    for v in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f"<line x1='{px(0)}' x2='{px(1)}' y1='{py(v):.1f}' y2='{py(v):.1f}' "
                     "style='stroke: var(--fc-border); stroke-width: 1'/>")
        parts.append(f"<line x1='{px(v):.1f}' x2='{px(v):.1f}' y1='{py(0)}' y2='{py(1)}' "
                     "style='stroke: var(--fc-border); stroke-width: 1'/>")
        parts.append(f"<text x='{ml - 7}' y='{py(v) + 4:.1f}' text-anchor='end' "
                     f"style='fill: var(--fc-faint); font-size: 11px'>{v:.0%}</text>")
        parts.append(f"<text x='{px(v):.1f}' y='{h - mb + 16}' text-anchor='middle' "
                     f"style='fill: var(--fc-faint); font-size: 11px'>{v:.0%}</text>")
    parts.append(f"<text x='{px(0.5):.1f}' y='{h - 6}' text-anchor='middle' style='fill: var(--fc-muted); "
                 "font-size: 11px'>Lo que decía la probabilidad</text>")
    parts.append("<text x='4' y='11' style='fill: var(--fc-muted); font-size: 11px'>Lo que pasó</text>")
    parts.append(f"<line x1='{px(0)}' y1='{py(0)}' x2='{px(1)}' y2='{py(1)}' "
                 "style='stroke: var(--fc-border-strong); stroke-width: 1.5'/>")
    parts.append(f"<text x='{px(1) + 6}' y='{py(1) + 4:.1f}' style='fill: var(--fc-faint); font-size: 11px'>Perfecto</text>")

    labels = []
    series = [("Mercado", market, "var(--pd-ref)", True), ("Modelo", model, "var(--pd-home)", False)]
    for name, df, color, hollow in series:
        if df is None or df.empty:
            continue
        pts = [(px(r.predicted), py(r.observed), r) for r in df.itertuples()]
        parts.append("<polyline fill='none' points='" + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts) +
                     f"' style='stroke: {color}; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round'/>")
        for x, y, r in pts:
            fill = "var(--fc-surface)" if hollow else color
            ring = color if hollow else "var(--fc-surface)"
            tip = f"{name}: decía {r.predicted:.0%} → pasó {r.observed:.0%} ({r.n} casos)"
            parts.append(f"<g><title>{_esc(tip)}</title><circle cx='{x:.1f}' cy='{y:.1f}' r='12' "
                         "style='fill: transparent'/>"
                         f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.5' style='fill: {fill}; stroke: {ring}; "
                         "stroke-width: 2'/></g>")
        labels.append([name, pts[-1][1], color])
    if len(labels) == 2 and abs(labels[0][1] - labels[1][1]) < 14:  # etiquetas finales sin pisarse
        lo, hi = sorted(labels, key=lambda lb: lb[1])
        lo[1], hi[1] = lo[1] - 7, hi[1] + 7
    for name, y, color in labels:
        parts.append(f"<line x1='{px(1) + 4}' x2='{px(1) + 14}' y1='{y:.1f}' y2='{y:.1f}' "
                     f"style='stroke: {color}; stroke-width: 2'/>"
                     f"<text x='{px(1) + 18}' y='{y + 4:.1f}' style='fill: var(--fc-text); font-size: 11px; "
                     f"font-weight: 600'>{name}</text>")
    parts.append("</svg>")
    return "".join(parts)


def _calibration_html(model: pd.DataFrame, market: pd.DataFrame | None) -> str:
    legend = ["<span><i class='pd-key' style='background: var(--pd-home)'></i>Modelo</span>"]
    if market is not None and not market.empty:
        legend.append("<span><i class='pd-key' style='background: var(--pd-ref)'></i>Mercado (cuotas de cierre)</span>")
    legend.append("<span><i class='pd-key' style='background: var(--fc-border-strong)'></i>Perfecto</span>")
    return (f"<div class='pd-card'><div class='pd-cal-legend'>{''.join(legend)}</div>"
            f"{_calibration_svg(model, market)}</div>")


def _calibration_table(model: pd.DataFrame, market: pd.DataFrame | None) -> str:
    """Los mismos números del gráfico, como tabla (también para leerlos sin pasar el mouse)."""
    has_market = market is not None and not market.empty
    head = "<tr><th>Decía</th><th>Modelo: pasó</th>" + ("<th>Mercado: pasó</th>" if has_market else "") + "</tr>"
    rows = []
    for r in model.itertuples():
        cells = (f"<td>{r.lo:.0%}–{r.hi:.0%}</td><td>{r.observed:.0%} <small>({r.predicted:.0%} · {r.n})</small></td>")
        if has_market:
            m = market[(market["lo"] == r.lo)]
            cells += (f"<td>{m['observed'].item():.0%} <small>({m['predicted'].item():.0%} · {m['n'].item()})</small></td>"
                      if len(m) else "<td>—</td>")
        rows.append(f"<tr>{cells}</tr>")
    return f"<div class='pd-card'><table class='pd-mini'>{head}{''.join(rows)}</table></div>"


def _history_html(hist: pd.DataFrame, tz: str) -> str:
    rows = []
    for r in hist.itertuples():
        score = f"{int(r.hg)}-{int(r.ag)}" if pd.notna(r.hg) and pd.notna(r.ag) else "–"
        pick = f"<span class='pd-pill pick'>{_esc(_outcome_name(int(r.pick), r.home, r.away))} · {r.p_pick:.0%}</span>"
        res = "<span class='pd-pill ok'>Acertó</span>" if r.hit else "<span class='pd-pill miss'>Falló</span>"
        rows.append(f"<div class='pd-hist-row'><span class='pd-hist-date'>{_short_date(r.datetime, tz)}</span>"
                    f"<span class='pd-hist-match'>{_esc(r.home)}<span class='sc'>{score}</span>{_esc(r.away)}</span>"
                    f"<span class='pd-hist-pick'>{pick}</span><span class='pd-hist-res'>{res}</span></div>")
    return f"<div class='pd-hist'>{''.join(rows)}</div>"


def _technical_details(model: mm.LeagueModel, r: backtest.BacktestResult | None) -> None:
    t = model.trained
    st.markdown(f"**Log loss 1X2** (mide qué probabilidad le dio el modelo a lo que pasó; menor es mejor): modelo "
                f"{t.ll_model:.4f} · referencia que predice siempre las frecuencias de 1/X/2 {t.ll_baseline:.4f} · "
                f"{t.n_val} partidos ({t.val_period}).")
    market = (f"mercado {t.market_weight:.0%} ({model.data.market_coverage:.0%} de partidos con cuotas en 12 "
              f"meses) · " if t.market_weight else "sin señal de mercado · ")
    st.caption(f"Parámetros elegidos con datos: {market}señal {model.data.signal_name} {t.signal_weight:.0%} / goles "
               f"{1 - t.signal_weight:.0%} · Dixon-Coles ρ {t.rho:+.3f} · total de goles {t.total_shrink:.0%} propio "
               f"/ {1 - t.total_shrink:.0%} media · recién llegados ×{t.newcomer[0]:.2f} goles, ×{t.newcomer[1]:.2f} "
               f"rival.")
    if r is not None:
        st.markdown(f"**Contra el cierre** · {r.n_matched} partidos ({r.period}) · cuotas: {r.odds_source}: modelo "
                    f"{r.ll_model:.4f} · mercado {r.ll_market:.4f} · distancia {r.gap:+.4f} · peso del modelo en la "
                    f"mejor mezcla {r.alpha:.0%} (mezcla con validación cruzada {r.ll_blend_cv:.4f}).")
        if r.ll_ou_model is not None:
            st.caption(f"Over/Under 2.5 ({r.n_ou} partidos): modelo {r.ll_ou_model:.4f} · mercado {r.ll_ou_market:.4f}.")
        st.markdown("ROI simulado apostando 1 unidad a la cuota de cierre cuando el modelo da al menos el umbral de "
                    "puntos más que el mercado (orientativo: muestras pequeñas, mucho ruido):")
        roi = r.roi.assign(ROI=r.roi["ROI"].map(lambda x: f"{x * 100:+.1f}%" if pd.notna(x) else "—"))
        st.dataframe(roi, hide_index=True, width="stretch")
    if st.button("Resumen de todas las competiciones", icon=":material/table_chart:"):
        rows, skipped = [], []
        bar = st.progress(0.0)
        for n, c in enumerate(ORDERED_CODES, start=1):
            bar.progress(n / len(ORDERED_CODES), text=f"{comps.BY_CODE[c].name} ({n}/{len(ORDERED_CODES)})…")
            try:
                rows.append(_backtest_row(c, _backtest(c)))
            except Exception as exc:  # noqa: BLE001 — una competición sin datos no corta el resumen
                skipped.append(f"{comps.BY_CODE[c].name} ({exc})")
        bar.empty()
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if skipped:
            st.caption("Sin backtest: " + "; ".join(skipped))


def section_performance(tz: str) -> None:
    with st.container(key="pd_perf_form"):
        code = st.selectbox("Liga o copa", ORDERED_CODES, key="pd_perf_code",
                            format_func=lambda c: f"{comps.BY_CODE[c].name} · "
                                                  f"{'cuotas históricas' if fd.has_odds(c) else 'cuotas recientes'}")
    model = _model_or_error(code)
    if model is None:
        return
    t = model.trained
    val = t.val_predictions
    focus = val[val["competition"] == code]
    pooled = len(focus) < 30  # copas con pocos partidos propios: se mide con las ligas de sus equipos
    if pooled:
        focus = val
    with st.spinner("Comparando con las cuotas de cierre…"):
        try:
            r = _backtest(code)
        except mm.PredictionError:
            r = None
    matched = r.matched if r is not None else None

    p, y = perf.model_probs(focus), perf.outcomes(focus)
    hits = perf.hit_rate(p, y)
    fav, fav_mean = perf.favorites(p, y)
    hist = perf.history(focus)
    st.markdown(
        f"<div class='pd-note'>Cómo le fue al modelo en los <b>{len(focus)} partidos más recientes</b> "
        f"({_esc(t.val_period)}), que no usó para ajustarse: cada pronóstico se hizo solo con lo que se sabía antes "
        f"del partido{' (incluye las ligas de sus equipos)' if pooled else ''}.</div>", unsafe_allow_html=True)

    tiles = [("Aciertos del modelo", f"{hits.share:.0%}",
              f"el resultado más probable salió en {hits.hits} de {hits.n} partidos")]
    if matched is not None and len(matched):
        ym = perf.outcomes(matched)
        m_hits, same = perf.hit_rate(perf.market_probs(matched), ym), perf.hit_rate(perf.model_probs(matched), ym)
        tiles.append(("Aciertos del mercado", f"{m_hits.share:.0%}",
                      f"cuotas de cierre en {m_hits.n} de esos partidos (el modelo, {same.share:.0%})"))
    else:
        tiles.append(("Aciertos del mercado", "—", "sin cuotas de cierre suficientes para comparar"))
    tiles.append(("Favoritos claros", f"{fav.share:.0%}" if fav.n else "—",
                  f"ganaron {fav.hits} de {fav.n} con 65% o más; el modelo les daba {fav_mean:.0%}" if fav.n
                  else "ningún partido con 65% o más"))
    record = perf.pick_record(matched) if matched is not None else None
    if record is not None and len(record):
        roi = record["profit"].sum() / len(record)
        tiles.append(("Picks del modelo", f"{record['won'].mean():.0%}",
                      f"ganaron {int(record['won'].sum())} de {len(record)} · ROI {roi:+.1%} a cuota de cierre"))
    else:
        tiles.append(("Picks del modelo", "—", "sin picks con cuotas de cierre en este periodo"))
    st.markdown(_kpis_html(tiles), unsafe_allow_html=True)

    _section_title("¿Las probabilidades son realistas?", "Si dice 60%, debería pasar 6 de cada 10 veces")
    if matched is not None and len(matched) >= 50:
        cal_model = perf.calibration(perf.model_probs(matched), perf.outcomes(matched))
        cal_market = perf.calibration(perf.market_probs(matched), perf.outcomes(matched))
    else:
        cal_model, cal_market = perf.calibration(p, y), None
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown(_calibration_html(cal_model, cal_market), unsafe_allow_html=True)
    with right:
        st.markdown(_calibration_table(cal_model, cal_market), unsafe_allow_html=True)
        st.markdown("<div class='pd-note' style='margin-top:8px'>Cada fila junta las probabilidades de un tramo "
                    "(los tres resultados de cada partido). Entre paréntesis, lo que decía en promedio y cuántos "
                    "casos hay. Cuanto más cerca de la diagonal, más creíbles los porcentajes.</div>",
                    unsafe_allow_html=True)

    recent = hist[hist["datetime"] >= hist["datetime"].max() - pd.Timedelta(days=30)] if len(hist) else hist
    note = (f"Acertó {int(recent['hit'].sum())} de {len(recent)} en los últimos 30 días ({recent['hit'].mean():.0%})"
            if len(recent) else "")
    _section_title("Últimos partidos", note)
    st.markdown(_history_html(hist.head(15), tz), unsafe_allow_html=True)

    _section_title("Otros mercados", "Línea principal de cada uno y quién tiene más")
    with st.spinner("Calculando córners y tarjetas…"):
        checks = [c for group in _competition_checks(code) for c in group]
    st.markdown(_checks_html(checks), unsafe_allow_html=True)

    with st.expander("Detalles técnicos: log loss, parámetros y ROI"):
        _technical_details(model, r)


# ---------------------------------------------------------------------------
# Página
# ---------------------------------------------------------------------------

browser_tz = _browser_timezone()
tz_options = ([browser_tz] if browser_tz and browser_tz not in TIMEZONES else []) + TIMEZONES
default_tz = browser_tz if browser_tz else "UTC"

st.markdown(
    "<div class='pd-head'><div class='pd-title'>Partidos del día</div>"
    f"<div class='pd-sub'>Pronósticos para {len(comps.COMPETITIONS)} ligas y copas a partir de las cuotas sin margen, "
    "y un comparador para tu casa de apuestas.</div></div>",
    unsafe_allow_html=True)

with st.sidebar:
    tz = st.selectbox("Zona horaria", tz_options, index=tz_options.index(default_tz), key="pd_tz",
                      help="Por defecto, la de tu navegador. Define qué partidos son \"del día\" y sus horas.")
# ?vista=comparar (desde el enlace de un partido) abre esa pestaña; las demás, por su nombre en minúsculas
_url_view = {v.lower(): v for v in VIEWS}.get(str(st.query_params.get("vista", "")).lower(), "Partidos")
view = st.segmented_control("Sección", VIEWS, default=_url_view, key="pd_view",
                            required=True, label_visibility="collapsed")

if view == "Picks":
    section_picks(tz)
elif view == "Mercados":
    section_markets(tz)
elif view == "Comparar":
    section_compare(tz)
elif view == "Analizar":
    section_manual(tz)
elif view == "Rendimiento":
    section_performance(tz)
else:
    section_today(tz)
