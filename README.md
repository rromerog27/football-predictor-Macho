# Football Predictor

Aplicación web local (Streamlit) para cargar archivos de partidos de fútbol
(Excel o CSV), analizar el rendimiento de los equipos y generar predicciones
estadísticas de un partido mediante un modelo de distribución de Poisson.

**Todo el análisis se basa únicamente en los datos del archivo que cargues.**
No se consulta internet, rankings, lesiones, alineaciones ni datos
históricos externos.

La app incluye además una sección independiente, **FC 27 Mercado**, que sí
usa internet: descarga datos en vivo de FUT.GG para buscar oportunidades de
trading en EA SPORTS FC 27 Ultimate Team (ver "Sección FC 27 Mercado" más
abajo). No comparte datos con el predictor de partidos.

La página **Partidos del día** también usa internet: descarga resultados y
xG (Understat) o tiros y cuotas (ESPN) de 48 ligas y copas y muestra, para
los partidos de la fecha elegida, la predicción de un modelo de Poisson
(Dixon-Coles) comparada con el mercado; también
permite correr el modelo para cualquier cruce de una competición. El mismo modelo se puede
usar desde la terminal con **`modelo_prediccion.py`** (ver "Partidos del día
y predicción por terminal" más abajo). No comparte datos con el predictor de
archivos.

## Estado actual: Fase 3 — Exportación (completa)

Implementado hasta ahora:

**Fase 1:**
- Carga de archivos `.xlsx`, `.xls` y `.csv` (uno o varios a la vez).
- Reconocimiento automático de columnas, con el formato football-data.co.uk
  como caso principal soportado.
- Mapeo manual de columnas cuando el reconocimiento automático falla.
- Limpieza y validación de datos (fechas, duplicados, valores imposibles,
  separación de partidos jugados vs. pendientes).
- Estadísticas por equipo (general, como local, como visitante, forma
  reciente).
- Modelo de predicción por distribución de Poisson (goles esperados,
  probabilidades 1X2, mercados de goles, matriz de marcadores).

**Fase 2:**
- `feature_engineering.py`: variables pre-partido (forma, rendimiento
  local/visitante, descanso) calculadas cronológicamente sin fuga de
  información.
- `prediction_model.py`: regresión logística multiclase de respaldo,
  calibrada con `CalibratedClassifierCV` cuando el volumen de datos lo
  permite, con división cronológica de entrenamiento/prueba.
- Backtest de Poisson sobre el mismo split cronológico, para comparar
  ambos modelos de forma justa.
- Predicción combinada: pondera Poisson y regresión logística según su
  log loss de validación (no una ponderación arbitraria), con nivel de
  confianza calculado a partir de cantidad de datos, margen entre
  probabilidades, consistencia entre modelos, desempeño de validación y
  completitud de los datos.
- Selector de modelo en el dashboard (Poisson / Regresión logística /
  Combinado), deshabilitado a las opciones no disponibles cuando hay
  menos de 100 partidos utilizables.
- Sección "Rendimiento del modelo": métricas de validación, matriz de
  confusión, importancia de variables, comparación Poisson vs. regresión
  logística.
- Modelos entrenados guardados en `models/` con `joblib`.

**Fase 3:**
- `report_generator.py`: exportación de la tabla de estadísticas de todos
  los equipos (CSV), la predicción de un partido (CSV), la comparación de
  dos equipos (Excel con varias hojas), la matriz de marcadores (CSV) y un
  reporte HTML completo autocontenido (fecha del análisis, archivo,
  equipos comparados, resultados y advertencias).
- Botones de descarga distribuidos en cada sección relevante del
  dashboard (Resumen, Comparación, Predicción, Rendimiento del modelo).

No implementado (fuera del alcance pedido para esta app): exportación a
PDF y matriz de marcadores como imagen (se exporta como CSV en su lugar,
ver sección "Mejoras futuras").

**Extra — Análisis de valor (apuestas):**
- `data_loader.py` ahora conserva (en vez de descartar) la cuota de cierre
  promedio 1X2 de cada partido (o la mejor alternativa disponible: apertura
  promedio, Bet365 o Pinnacle) cuando el archivo las trae.
- `market_odds.py`: convierte esas cuotas a probabilidad implícita quitando
  el margen de la casa (overround), evalúa qué tan bien predice el propio
  mercado los partidos de prueba (comparable con Poisson y la regresión
  logística en la misma tabla de "Rendimiento del modelo"), y simula en
  retrospectiva una estrategia simple de apuestas de valor (cuándo el
  modelo se aleja del mercado por más de un umbral configurable) con
  ganancia/pérdida y ROI simulados.
- Todo esto se activa automáticamente cuando el archivo cargado trae
  columnas de cuotas reconocibles; si no las trae, esta sección se oculta
  con una nota explicativa y el resto de la app sigue igual.
- Advertencia explícita en la propia sección: es una simulación
  retrospectiva sobre muestras pequeñas, no una recomendación de apuesta
  ni una garantía de resultados futuros.

## Requisitos

- Python 3.11 o más nuevo (las pruebas pasan con 3.11, 3.12 y 3.13).

## Instalación

```bash
cd football_predictor
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Ejecución

```bash
streamlit run app.py
```

Se abrirá automáticamente en el navegador (por defecto en
`http://localhost:8501`).

## Publicar en Streamlit Community Cloud

La app funciona tal cual en [Streamlit Community Cloud](https://share.streamlit.io)
(gratis): no usa claves ni secretos, la zona horaria sale del navegador de cada
visitante y las cachés se escriben junto al código.

1. Entra en [share.streamlit.io](https://share.streamlit.io) con tu cuenta de
   GitHub y autoriza el acceso al repositorio.
2. **Create app** → **Deploy a public app from GitHub**.
3. Repositorio `rromerog27/football-predictor-Macho`, rama `master`, archivo
   principal `app.py`.
4. En **App URL** elige la dirección (por ejemplo
   `football-predictor-macho.streamlit.app`).
5. En **Advanced settings**, Python 3.12 o 3.13. No hace falta cargar secretos.
6. **Deploy**. Streamlit instala `requirements.txt` (las dependencias de
   pruebas están aparte, en `requirements-dev.txt`).

Qué esperar:

- **Primera visita.** El servidor arranca sin datos: descarga el historial de
  las ligas del día y entrena sus modelos. Medido desde cero: unos 70 segundos
  un viernes con 7 ligas; mientras tanto la página muestra qué modelo está
  preparando. Las visitas siguientes salen de la caché en 1-2 segundos, y los
  modelos se vuelven a entrenar cada 3 horas para sumar los resultados nuevos.
- **Reposo.** Si nadie la abre en 12 horas, Streamlit la pone a dormir. La
  siguiente visita la despierta (con un botón) y vuelve a empezar sin caché.
- **Actualizaciones.** Cada cambio que llega a `master` se publica solo.
  `app.py` recarga los módulos de `src/` que cambiaron, así no hace falta
  reiniciar la app.
- **Memoria.** Unos 600-700 MB con un día cargado (pico medido: 720 MB con
  11 ligas), por debajo del límite de Community Cloud (2,7 GB).
- **Mercado FC 27.** El historial (`data/fc27_market.sqlite`) se guarda en el
  servidor solo mientras la app está despierta: se pierde al dormirse o
  reiniciarse, y las instantáneas programadas de `scripts/` son para tu
  computadora. Si FUT.GG no responde desde el servidor, la sección lo avisa.

## Estructura del proyecto

```
football_predictor/
│
├── app.py                    # Punto de entrada: configuración y navegación entre páginas
├── views/
│   ├── fc27_mercado.py       # Página Mercado FC 27
│   ├── partidos_del_dia.py   # Página Partidos del día (predicciones de 48 ligas y copas)
│   └── predictor.py          # Página Predictor de partidos
├── modelo_prediccion.py      # Predicción por terminal (el modelo de Partidos del día)
├── requirements.txt          # Dependencias de la app (las que instala Streamlit Cloud)
├── requirements-dev.txt      # requirements.txt + pytest, para correr las pruebas
├── README.md                 # Este archivo
│
├── data/                     # Archivos de datos locales (ejemplo)
├── models/                   # Modelos entrenados guardados (joblib)
├── reports/                  # Carpeta reservada para futuros reportes guardados a disco
│
├── src/
│   ├── data_loader.py          # Lectura de Excel/CSV, detección de hojas,
│   │                             #   eliminación de columnas de cuotas de apuestas
│   ├── column_mapper.py        # Reconocimiento y mapeo de columnas a nombres canónicos
│   ├── data_cleaner.py         # Limpieza, validación, separación histórico/pendiente
│   ├── statistics.py           # Estadísticas por equipo, forma reciente, comparación
│   ├── poisson_model.py        # Modelo Poisson (goles esperados, mercados) + backtest
│   ├── feature_engineering.py  # Variables pre-partido sin fuga de información
│   ├── prediction_model.py     # Regresión logística de respaldo + predicción combinada
│   ├── report_generator.py     # Exportación a CSV, Excel y HTML
│   ├── market_odds.py          # Comparación contra cuotas de mercado + simulación de value bets
│   ├── match_model.py          # Modelo Poisson (Dixon-Coles), independiente de la fuente
│   ├── competitions.py         # Registro de ligas y copas, carga de datos, calendario y cuotas del día
│   ├── understat_source.py     # Descarga de Understat (xG)
│   ├── espn_source.py          # Descarga de ESPN (resultados, tiros, calendario, cuotas)
│   ├── football_data_source.py # Descarga de football-data.co.uk (cuotas de cierre: señal de mercado y backtest)
│   ├── market_signal.py        # Goles esperados implícitos en las cuotas de cierre de partidos anteriores
│   ├── lineups.py              # Alineaciones de ESPN: rotación de cada equipo y ajuste del 1X2
│   ├── backtest.py             # Backtest de las predicciones de validación contra las cuotas de cierre
│   ├── performance.py          # Aciertos, calibración, historial y regla de los picks (pestañas Picks y Rendimiento)
│   ├── value_history.py        # Cómo salió apostar cada tipo de valor del modelo en cada liga
│   ├── corners_cards.py        # Modelo por equipo de córners y tarjetas (binomial negativa) y su validación
│   ├── markets.py              # Mercados de goles, córners y tarjetas: probabilidad, cuota justa y aciertos
│   ├── market_picks.py         # Picks de mercados por niveles, su historial y los parlays del día
│   ├── ui_theme.py             # Botón de modo claro/oscuro y colores de los componentes propios
│   ├── visualizations.py       # Construcción de gráficos Plotly
│   └── utils.py                 # Utilidades comunes (safe_divide, logging, formateo)
│
└── tests/
    ├── test_data_loader.py     # Pruebas de carga y limpieza de columnas de cuotas
    ├── test_statistics.py      # Pruebas de cálculo de estadísticas
    ├── test_predictions.py     # Pruebas de feature engineering, regresión logística y combinación
    ├── test_reports.py         # Pruebas de exportación (CSV/Excel/HTML)
    ├── test_market_odds.py     # Pruebas de probabilidad implícita y simulación de apuestas de valor
    ├── test_fc27.py            # Pruebas de la sección FC 27 Mercado (lectura, historial, señales)
    ├── test_performance.py     # Pruebas de aciertos, calibración, historial y regla de los picks
    ├── test_value_history.py   # Pruebas del historial del valor
    ├── test_markets.py         # Pruebas de córners y tarjetas (ESPN, modelo) y de los mercados de un partido
    ├── test_market_picks.py    # Pruebas de la regla de picks de mercados, su historial y los parlays
    └── test_modelo_prediccion.py # Pruebas sin red del modelo, sus fuentes (Understat, ESPN) y el script
```

### Para qué sirve cada archivo

| Archivo | Responsabilidad |
|---|---|
| `app.py` | Punto de entrada: configuración común y navegación (`st.navigation`) entre las páginas. Recarga los módulos de `src/` que cambiaron en disco (Streamlit Cloud puede actualizar el código sin reiniciar el proceso). |
| `views/predictor.py` | Página del predictor: sidebar, pestañas, y llama a las funciones de `src/` para mostrar resultados. No contiene lógica de negocio. |
| `src/data_loader.py` | Lee archivos Excel/CSV, lista hojas de Excel, descarta columnas de cuotas de apuestas cuando detecta el formato football-data.co.uk, y genera el resumen técnico del archivo (filas, columnas, faltantes, duplicados). |
| `src/column_mapper.py` | Detecta automáticamente qué columna del archivo corresponde a cada campo canónico (equipo local, goles, fecha, etc.), con nombres alternativos como respaldo. Infiere la temporada a partir de las fechas y detecta la competición cuando hay un único valor. |
| `src/data_cleaner.py` | Limpia strings, convierte fechas y columnas numéricas, detecta valores imposibles, elimina duplicados, separa partidos jugados de partidos pendientes y ordena cronológicamente. |
| `src/statistics.py` | Calcula el récord, promedios de goles, mercados (%btts, over/under), forma reciente, enfrentamientos directos y el resumen general del dataset. |
| `src/poisson_model.py` | Calcula fortalezas de ataque/defensa relativas a la liga, goles esperados, matriz de marcadores, mercados derivados (1X2, over/under, ambos anotan, etc.) y el backtest cronológico usado para comparar con la regresión logística. |
| `src/feature_engineering.py` | Construye las variables pre-partido (forma, rendimiento local/visitante, descanso) para cada fila de entrenamiento, usando solo partidos anteriores a la fecha del partido (sin fuga de información). |
| `src/prediction_model.py` | Entrena y calibra la regresión logística de respaldo, calcula sus métricas de validación, y combina sus probabilidades con las de Poisson ponderando por desempeño de validación (log loss). |
| `src/report_generator.py` | Exporta a CSV/Excel/HTML lo que ya calcularon los demás módulos: tabla de estadísticas, predicción de un partido, comparación de equipos, matriz de marcadores y el reporte HTML completo. |
| `src/market_odds.py` | Convierte cuotas 1X2 a probabilidad implícita (quitando el margen de la casa), evalúa qué tan bien predice el mercado los partidos de prueba, y simula en retrospectiva una estrategia de apuestas de valor comparando el modelo contra el mercado. |
| `views/partidos_del_dia.py` | Página Partidos del día, con seis pestañas: los partidos de la fecha (en la zona horaria del navegador) con la predicción y el mercado de cada uno, los picks del día (resultado, otros mercados y parlays), los mercados de goles, córners y tarjetas, "Comparar" la cuota de tu casa con la justa, "Analizar" un partido y el rendimiento del modelo. Solo presenta: el modelo vive en `src/match_model.py` y `src/corners_cards.py`, y las cuentas en `src/performance.py`, `src/markets.py` y `src/market_picks.py`. |
| `src/match_model.py` | Modelo independiente de la fuente: fuerza ajustada por rival (señal y goles), Poisson con Dixon-Coles, validación y predicción de un partido (con las probabilidades del mercado si hay cuotas). |
| `src/competitions.py` | Registro de las 48 ligas y copas (fuente, región, pool de ligas de las copas), carga de sus datos (en copas, con el campo neutral deducido del estadio; si Understat no responde, de ESPN), partidos del día y cruce de cuotas de ESPN con los partidos de Understat. |
| `src/understat_source.py` | Descarga y caché del xG de Understat, convertido a las columnas estándar del modelo. |
| `src/football_data_source.py` | Descarga y caché de football-data.co.uk: resultados con cuotas de cierre (Pinnacle o media del mercado, 1X2 y Over/Under), descartando cuotas corruptas. |
| `src/market_signal.py` | Despeja los goles esperados que implican las cuotas de cierre de cada partido jugado (football-data.co.uk o ESPN), empareja nombres por resultados y los añade como señal de mercado. |
| `src/lineups.py` | Lee los titulares de ESPN (~1 h antes del partido), mide cuánto rota cada equipo respecto a sus 10 partidos anteriores y ajusta el 1X2 final. |
| `src/performance.py` | Funciones puras sobre las predicciones de validación y el backtest: aciertos del modelo y del mercado, favoritos claros, calibración por tramos, historial y la regla de los picks (y de los partidos a evitar). |
| `src/value_history.py` | Historial del valor: con los partidos de validación y las cuotas de cierre, el ROI de apostar cada tipo de valor del modelo (1X2 por resultado y tramo de puntos, más/menos 2.5, regla de los picks) en cada liga. |
| `src/corners_cards.py` | Modelo de córners y tarjetas por equipo: tasas a favor y en contra relativas a la media de cada competición, acercamiento a la media de la liga y binomial negativa, con la validación (línea principal y quién tiene más). |
| `src/market_picks.py` | Regla de picks de goles, córners y tarjetas por niveles (fijo, intermedio, arriesgado), su prueba con los partidos de validación, y los parlays del día con su simulación histórica. |
| `src/markets.py` | Mercados de un partido (goles desde la matriz de marcadores; córners y tarjetas desde `src/corners_cards.py`) con probabilidad, cuota justa y partido medio, los destacados del día y los aciertos de cada mercado. |
| `src/odds_compare.py` | Comparador de cuotas: probabilidad justa de 20 apuestas desde las cuotas de referencia sin margen (método de potencia, `match_model.devig`), cuota justa y mínima, y el veredicto, la ganancia esperada y el monto (Kelly) de la cuota de tu casa. |
| `src/backtest.py` | Cruza las predicciones de validación con las cuotas de cierre (football-data.co.uk o ESPN) y compara log loss, mezcla modelo + mercado, Over/Under y ROI simulado. |
| `src/espn_source.py` | Descarga y caché del marcador de ESPN (resultados, tiros, córners, tarjetas, calendario, campo neutral, estadio, cuotas de DraftKings) y cálculo del xG aproximado con tiros. |
| `views/nba.py` | Página NBA, con cuatro vistas: los partidos del día con las cuotas de DraftKings sin margen y el modelo al lado, los picks del día con su récord, el ranking de equipos del modelo y su rendimiento contra el cierre de la casa. Solo presenta. |
| `src/nba_source.py` | Descarga y caché del marcador de la NBA en ESPN (mes a mes: resultados, estadísticas de equipo, cuotas de DraftKings de los partidos por jugar) y de las cuotas de cierre de los ya jugados desde la ficha de cada partido. |
| `src/nba_players.py` | Bajas de jugadores para el modelo de la NBA: valor de cada jugador (game score por minuto sobre un reemplazo), cuánto cambia cada equipo según quién juega, la probabilidad de jugar según el reporte de lesionados de ESPN y la corrección del pronóstico. |
| `src/nba_model.py` | Modelo de equipos de la NBA (ataque y defensa por puntos con localía y cansancio, ponderado por recencia), sus probabilidades de ganador, spread y total, el pronóstico día a día sin datos del futuro, la comparación con la casa y las reglas de picks (totales y ganador) con su récord. |
| `src/visualizations.py` | Construye los gráficos Plotly (barras, radar, evolución de forma, mapas de calor, importancia de variables) a partir de datos ya calculados. |
| `src/utils.py` | Funciones auxiliares compartidas: división segura, formateo de porcentajes/métricas, logging, semilla aleatoria y umbrales de suficiencia de datos. |

## Sección FC 27 Mercado

Página `views/fc27_mercado.py` ("Mercado FC 27" en el menú lateral). Al
ejecutar `streamlit run app.py` se abre por defecto "Partidos del día".

Orden de la página: cabecera (mercado en vivo y última actualización),
**Resumen de hoy** (mejor compra, mayor riesgo y próximo evento, tres tarjetas
de la misma altura), una barra de estado (tono del mercado en 24h, cuántas
cartas suben y bajan, y cuántas señales hay de cada tipo) y las alertas
importantes agrupadas en un desplegable. Debajo, la navegación: **Señales**,
**Mercado** (mapa, tabla y ficha de la carta), **Mi lista** (cartas que
sigues, con tus precios de PC) y **Operaciones**; en **Más** están Fodder &
SBC, Alertas y Cómo funciona. Solo se dibuja la sección abierta. El selector
**Presupuesto** de la barra lateral filtra el resumen, las señales y el
mercado.

**Qué hace al abrirla:**

1. Descarga de FUT.GG las ~280 cartas con más movimiento en 24h, las cartas
   más baratas por rating (fodder) y los SBC activos (puntos exigidos, coste
   en consola y PC, fecha de fin y carta de premio). Reutiliza la descarga
   durante ~10 minutos; el botón **Actualizar ahora** fuerza una nueva y el
   interruptor **Actualizar cada 10 min** la repite mientras la página esté
   abierta.
2. Guarda una instantánea en `data/fc27_market.sqlite` (máximo una cada 10
   minutos; el archivo no se versiona).
3. Calcula para cada carta el **Market Score** (0-100), el **Risk Score**
   (0-100) y una señal **COMPRAR / VIGILAR / RIESGO**, con zona de compra,
   objetivo e invalidación.
4. Muestra alertas (SBC nuevos o por expirar, subidas verticales, sustitutos
   más baratos por SBC, caídas fuertes en 1h) y el calendario.

Si FUT.GG no responde, se muestra la última instantánea guardada con su
antigüedad.

**PC y consola.** FUT.GG solo publica abiertamente precios de cartas de
**consola**; sus precios de PC pasan por un servicio protegido contra
descargas automáticas, que la app no intenta saltarse. Por eso:

- Los precios de cartas se muestran marcados como "(consola)".
- La tabla de SBC muestra primero el coste en PC, que FUT.GG sí publica.
- En **⭐ Mi lista** apuntas a cuánto compraste cada carta en PC y cuánto vale
  ahora; la app calcula el precio para no perder (compra / 0,95), el objetivo
  (+10% neto), la invalidación (−10%) y el beneficio neto si vendes ya, todo
  con el 5% de impuesto de EA.

**Historial y calibración.** Las variaciones de 1h, 6h, 3 días y 7 días, y la
tasa de acierto de las señales, se calculan con el historial propio, así que
aparecen a medida que se acumulan instantáneas. Para que crezca sin abrir la
app:

- **Windows:** doble clic en `scripts/programar_snapshots_windows.bat`. Crea una
  tarea del Programador de tareas que guarda una instantánea cada 30 minutos,
  sin abrir ventanas, mientras tu sesión esté abierta. Para quitarla:
  `scripts/quitar_snapshots_windows.bat`.
- **Linux/macOS:** programa `python scripts/fc27_snapshot.py` con cron.

Cada ejecución deja una línea en `data/fc27_snapshot.log` (no se versiona).

**Visualizaciones.**
- *Señales*: filtro Todas / Comprar / Vigilar / Riesgo y rejilla de tarjetas
  (3, 2 o 1 por fila según el ancho) ordenadas por relevancia. Cada tarjeta
  muestra jugador, precio, señal, cambio de 24h, Market Score y Risk Score,
  la estrategia y el historial; **Ver análisis** despliega el plan, las
  razones y los riesgos, y **Ver ficha** abre la ficha completa con gráfico.
- *Mapa del mercado* (Mercado): filtros de jugador, rareza, movimiento y
  cuántas cartas ver (Top 50 por defecto, Top 100 o todas). El Top ordena por
  relevancia (movimiento de 24h, señal, Market Score, Risk Score y precio)
  solo para elegir qué se ve: no cambia ninguna puntuación. Bloques
  agrupados por rareza; tamaño según precio (escala logarítmica) y color
  según la variación de 24h; los bloques grandes muestran más datos.
- *Tabla del mercado*: vista básica (carta, precio corto, 24h, Market,
  Riesgo y señal) o avanzada (todas las columnas). Al seleccionar una fila se
  abre la ficha de mercado de la carta: cifras, plan, razones, riesgos y
  gráfico de precio.
- *Gráfico de cada carta* (ficha en Mercado y Mi lista): rango 24h / 7 días /
  todo, niveles del plan (objetivo, stop…), eventos del calendario y tus
  compras y ventas de Operaciones.
- *Índice de fodder* (Fodder & SBC): precio de referencia de los ratings 84,
  85 y 86 en tus instantáneas, normalizado a 100.

**Diseño.** Los colores y radios están en un solo sitio: `TOKENS` en
`src/ui_theme.py`, publicados como variables CSS `--fc-*` (verde césped =
color de la app: navegación, enlaces y botones; verde = comprar/sube o acertó,
amarillo = vigilar, rojo = riesgo/baja, azul = información y Market Score,
gris con un toque verde = información secundaria). Las tarjetas son planas:
bordes finos, sin sombras. El tema de Streamlit (tipografía Archivo, que tiene
ancho variable, bordes, radios) está en `.streamlit/config.toml`. En Partidos
del día, la fecha va en una banda con las franjas del césped cortado y en
Archivo angosta, igual que las cifras grandes (probabilidades, cuotas); las
etiquetas van en minúscula normal. Las
imágenes de las cartas y su nombre corto salen de la misma página de FUT.GG
que ya se descarga; solo se muestran (no se guardan en el historial) y, si
faltan, la carta se muestra con una insignia con su media.

**Más ayudas.**
- *🔔 Avisos de precio* (Mi lista): "avísame si baja de X / sube de Y" sobre el
  precio de consola; se muestran arriba de la página cuando se cumplen.
- *🆕 Desde tu última visita*: SBC nuevos, señales nuevas de compra o riesgo y
  avisos de precio que saltaron mientras no estabas.
- *💰 Curva de beneficio* (Operaciones): beneficio neto acumulado y caída desde
  el máximo.

**📒 Operaciones.** Diario de compras y ventas reales, con precios de PC por
unidad. Muestra el beneficio neto (con el 5% de EA), el ROI, el % de
operaciones ganadoras, el capital invertido en operaciones abiertas y qué
señal había al comprar, para ver qué señales te hacen ganar dinero.

**Calendario y notas del analista.** Las fechas de promos, rumores y tesis
manuales viven en `data/fc27_analyst.json`. Las notas desaparecen solas al
pasar su fecha `expires`; un evento de tipo `promo` a menos de 48h activa la
regla de "promo próxima" en las puntuaciones.

| Archivo | Responsabilidad |
|---|---|
| `src/fc27_market.py` | Descarga y lee las páginas de FUT.GG; tabla de coste por punto de Item Score del fodder. |
| `src/fc27_history.py` | Historial SQLite: instantáneas, variaciones por ventana, registro y evaluación de señales (con el 5% de impuesto de EA). |
| `src/fc27_signals.py` | Reglas de Market Score, Risk Score, señales, plan de operación, estado del mercado y alertas. |
| `views/fc27_mercado.py` | La página de Streamlit. |
| `scripts/fc27_snapshot.py` | Guarda una instantánea desde la línea de comandos. |
| `scripts/programar_snapshots_windows.bat` / `quitar_snapshots_windows.bat` | Activan o quitan la instantánea automática cada 30 min en Windows. |
| `data/fc27_analyst.json` | Calendario y notas mantenidos a mano. |

Las señales son heurísticas: el Market Score es un indicador comparativo, no
una probabilidad de ganar. FUTBIN no se usa porque bloquea las peticiones
automáticas.

## Partidos del día y predicción por terminal

La página **Partidos del día** es la que se abre por defecto al ejecutar
`streamlit run app.py`. Cubre **48 ligas y copas** (Europa, América, copas
internacionales, copas nacionales y Japón). Tiene cinco pestañas:

- **Partidos:** un panel con la fecha (con ‹ › para cambiar de día),
  un buscador de equipos ("man u" encuentra Manchester United) y la
  selección de ligas y copas (por defecto 26: las 5 grandes, Portugal,
  Países Bajos, Liga MX, Argentina, Brasil, MLS, Champions, Europa League,
  Libertadores, Sudamericana, Leagues Cup y las copas nacionales de esos
  países). Debajo:
  - **Destacados**, en cuatro vistas: los favoritos más claros, los
    partidos más parejos, donde el modelo más se aleja del mercado y, cerca
    del inicio, los partidos con alineaciones confirmadas. Cada tarjeta lleva
    a su partido en la tabla.
  - **Todos los partidos**, en una tabla ordenable por hora, por liga
    (agrupada) o por favorito. Cada fila muestra los escudos (de ESPN), la
    barra 1X2, Over 2.5 y el pronóstico ("Parejo" si ningún resultado pasa
    del 45%), que salen de las cuotas de la casa cuando ya las hay (ver
    "Pronóstico con las cuotas de la casa") y si no, del modelo propio. Una
    etiqueta amarilla ("+11 al 1") marca dónde el modelo propio da 10
    o más puntos más que el mercado (≈1 de cada 10 partidos; no es una
    recomendación de apuesta), en rojo con ⚠ si en esa liga apostar ese tipo
    de valor perdía plata (ver **Historial del valor**). Al tocar una fila se
    despliega el análisis: modelo, alineaciones, mercado (con el historial del
    valor), racha y señal de cada equipo.
  - En partidos ya jugados muestra el resultado y si el pronóstico acertó.
    Si no hay partidos ese día, ofrece saltar a la próxima fecha con
    partidos. `?fecha=AAAA-MM-DD` en la URL abre la página en ese día.
- **Picks**, en tres partes con la misma fecha, buscador y ligas:
  **Resultado**, **Otros mercados** y **Parlays**.
  - **Resultado:** los partidos en los que el
  modelo ve un favorito claro (65% o más) y no le da menos que el mercado,
  ordenados por valor (probabilidad del modelo × cuota − 1), con la cuota y
  lo que da el mercado. Debajo, **Para evitar**: favoritos claros del mercado
  a los que el modelo les da 8 puntos o más menos. Un botón muestra cómo
  salieron los picks de los últimos 30 días en las competiciones del día. En
  el backtest la regla dio 753 picks y ganó el 74%, pero a cuota de cierre
  quedó en empate (ROI +0.8%): son favoritos que suelen ganar, no una fuente
  de ganancias. Cada pick dice cómo salió la regla en su liga. **No es una
  recomendación de apuesta.**
  - **Otros mercados:** picks de goles (más/menos, ambos anotan, goles de
    cada equipo, doble oportunidad, ganar por 2 o más), córners y tarjetas
    en tres niveles: **fijos** (90% o más), **intermedios** (80–90%) y
    **arriesgados** (65–80%). Solo entran los que el modelo ve al menos 10
    puntos (15 en los arriesgados) por encima de un partido medio de la
    competición, uno por partido, familia y nivel. En goles, si hay cuotas,
    cada selección vale **lo menos entre la casa y el modelo propio** (el pick
    sale solo si los dos lo ven; ver "Pronóstico con las cuotas de la casa");
    los de córners y tarjetas, que salen del modelo propio, no se dan en un
    partido en el que el favorito del modelo y el de la casa no coinciden o
    se separan más de 15 puntos. Cada pick muestra la probabilidad, lo
    normal, la cuota justa y cuánto acertó su nivel en partidos ya jugados;
    abajo, la tabla por nivel y familia y los picks de los últimos 30 días.
  - **Parlays:** fija, intermedia y arriesgada del día, armadas con esos
    picks (una pata por partido, las más probables de su nivel: hasta 4 en la
    fija y 5 en las otras). Muestra la probabilidad del parlay según el
    modelo, la cuota justa y cuántas veces habría salido cada uno en los días
    de validación.
- **Historial del valor** (`src/value_history.py`): que el modelo vea valor
  frente a la casa no quiere decir que apostarlo gane. En los partidos de
  validación cruzados con las cuotas de cierre se apuesta 1 unidad cada vez
  que se cumplía la misma condición (al local, al empate o al visitante con
  5–10 o 10+ puntos más que la casa; al más o al menos de 2.5 con 5+ puntos
  más; la regla de los picks) y se mide el ROI por liga. La app lo muestra
  junto a cada valor: en rojo si perdía 10% o más, en verde si ganaba 5% o
  más (con la advertencia de que con pocos partidos puede ser suerte), y
  "sin historial" con menos de 20 apuestas. En más/menos 2.5, donde la
  fuente de cierre no trae esas cuotas (Argentina, Brasil, México, MLS...),
  se usan las previas de ESPN. Ejemplos (noviembre de 2026): en la
  Championship, el local con 5+ puntos más perdió 21% en 125 partidos; en
  Argentina, el menos de 2.5 con valor perdió 21% en 128 y el empate 19% en
  40; en Chile, el local con valor ganó 13% en 138.
- **Mercados:** goles, córners y tarjetas de los partidos del día, con la
  probabilidad del modelo y la **cuota justa** (1 ÷ probabilidad: si una casa
  paga más, el modelo ve valor). Bajo el total de goles, el más/menos 2.5 de la
  casa y, si el modelo se separa 5 puntos o más, su historial en la liga. Arriba, **Lo más claro del día**: por
  familia, los partidos en los que el modelo ve más claro un mercado que en un
  partido medio de la competición está cerca del 50% (más/menos de 2.5 goles,
  ambos anotan, quién saca más córners, la línea principal de tarjetas...),
  con lo que pasa en un partido medio al lado. Debajo, todos los mercados de
  un partido a elección:
  - **Goles:** más/menos de 0.5 a 4.5, ambos anotan, doble oportunidad,
    goles de cada equipo y ganar por 2 o más.
  - **Córners:** total (7.5 a 12.5), quién saca más y córners de cada equipo.
  - **Tarjetas:** total (2.5 a 6.5), quién recibe más y tarjetas de cada
    equipo (amarillas y rojas, cada una cuenta 1).
  Al final, **Qué tan confiable es**: los aciertos de cada mercado en los
  partidos que el modelo no había visto, de las competiciones del día.
- **Comparar** (`src/odds_compare.py`): para saber si la cuota de **tu casa
  de apuestas** (DoradoBet u otra) paga más de lo que vale la apuesta. Se
  elige un partido del día y la tabla muestra, para 20 apuestas (1X2, doble
  oportunidad, empate no válido, más/menos 1.5/2.5/3.5, ambos anotan y goles
  de cada equipo), la probabilidad, la **cuota justa** y la **mínima**; en la
  columna "Tu cuota" se escribe la de tu casa y debajo sale el veredicto:
  **Con valor** (llega a la mínima: la justa con 2 puntos menos de
  probabilidad, por si la referencia también se equivoca), **Precio justo**
  (pierde menos del 2% esperado) o **Sin valor**, con la ganancia esperada y
  el monto sugerido (un cuarto de Kelly, con tope del 5% del bank que se
  indica arriba). La probabilidad justa sale de las cuotas de DraftKings del
  partido sin margen por el **método de potencia** (ver "Margen de la casa:
  método de potencia"); los demás mercados, de la matriz de marcadores del
  pronóstico reescalada a ese 1X2. El modelo propio solo entra en partidos sin cuotas, y
  la página lo avisa: en partidos ya jugados la casa acierta más (log loss
  0.992 contra 1.007 en 10.123 partidos de 34 ligas, diciembre de 2026) y
  apostar donde el modelo veía valor perdió 11.8% en 6.634 apuestas.
- **Analizar:** elige liga o copa, local y visitante y pulsa "Correr
  modelo". Si el partido está en el calendario de los próximos 14 días se
  usan su fecha y sus cuotas; si no, los datos disponibles hasta hoy. Muestra
  la tarjeta del partido con los escudos y debajo:
  - **Cara a cara:** racha, ataque, defensa, xG, goles, puntos de los
    últimos 5, puntos de local / visitante y días de descanso de los dos
    equipos lado a lado, con el mejor valor en negrita.
  - **Modelo y mercado:** las probabilidades 1X2 y los marcadores más
    probables.
  - **Mercados:** goles, córners y tarjetas del partido, como en la
    pestaña Mercados.
  - **Últimos partidos** de cada equipo (fecha, local o visitante, rival,
    resultado y xG) y **Entre ellos**, los últimos enfrentamientos.
- **Rendimiento:** cómo le fue al modelo de cada competición con los
  partidos que no usó para ajustarse, en lenguaje llano: cuántas veces salió
  su resultado más probable (y el del mercado en los mismos partidos), cuántos
  favoritos claros ganaron y cómo salieron los picks. Un gráfico compara lo
  que decían las probabilidades con lo que pasó, con el mercado al lado y la
  misma información en una tabla, y la lista de últimos partidos muestra el
  pronóstico de cada uno y si acertó. **Otros mercados** muestra los aciertos
  de más/menos de 2.5 goles, ambos anotan y la línea principal y "quién tiene
  más" de córners y tarjetas. El log loss, los parámetros y el ROI quedan en
  "Detalles técnicos".

Cada competición se entrena una vez y queda en caché 3 horas (unos segundos
por competición la primera vez); predecir cada partido es instantáneo. Las horas
y el "día" usan la zona horaria del navegador (se puede cambiar en la barra
lateral). Toda la app arranca en el modo claro u oscuro del sistema, y el
botón de luna/sol de arriba a la derecha (en todas las páginas, también en el
celular) cambia de modo: la elección queda guardada en ese navegador y se
aplica al volver a entrar. `.streamlit/config.toml` define los dos temas y
`src/ui_theme.py` el botón y los colores de los componentes propios, que
siguen al tema activo.

Desde la terminal:

```bash
python3 modelo_prediccion.py "Arsenal" "Leeds" --liga "Premier League"
python3 modelo_prediccion.py "América" "Monterrey" --liga "Liga MX" --detalle   # + los 10 partidos de cada equipo
python3 modelo_prediccion.py "Real Madrid" "Bayern Munich" --liga Champions --refrescar
python3 modelo_prediccion.py "Arsenal" "Leeds" --backtest                         # + comparación con las cuotas de cierre
python3 modelo_prediccion.py --listar                                            # ligas y copas disponibles
```

El informe de la terminal termina con **Otros mercados**: más de 1.5, 2.5 y
3.5 goles, y córners y tarjetas esperados con sus líneas, quién tiene más y
la validación de la competición.

**Datos** (`src/competitions.py`, `src/understat_source.py`, `src/espn_source.py`).

- **Understat** (xG real): Premier League, LaLiga, Bundesliga, Serie A,
  Ligue 1 y liga rusa. `https://understat.com/getLeagueData/<liga>/<temporada>`,
  temporada en curso y 5 anteriores. **Si Understat no responde** (caído o
  bloqueado), la liga se carga de ESPN con el xG aproximado, como las demás,
  y tras el fallo las otras ligas de Understat van directo a ESPN durante 30
  minutos (sin esperar sus reintentos). Frente al mercado da lo mismo: en
  noviembre de 2026, en las 5 grandes, la distancia media a las cuotas de
  cierre fue +0.010 con Understat y +0.010 con ESPN (Premier +0.021 / +0.007,
  LaLiga +0.010 / +0.007, Bundesliga +0.003 / +0.016, Serie A +0.007 /
  +0.011, Ligue 1 +0.008 / +0.011).
- **ESPN** (resto de ligas y copas): el marcador público
  `https://site.api.espn.com/apis/site/v2/sports/soccer/<slug>/scoreboard`
  da por año natural los resultados con **tiros y tiros a puerta**, el
  calendario, el campo neutral y, en partidos por jugar, las **cuotas de
  DraftKings** (1X2 y Over/Under 2.5). Sin xG, la señal es un **xG
  aproximado** = 0.2295 · tiros a puerta + 0.0647 · tiros fuera, calibrado
  con una regresión del xG de Understat sobre los tiros de ESPN en 5.838
  partidos-equipo de las 5 grandes ligas (correlación con el xG real 0.73,
  frente a 0.61 de los goles). Uruguay y Paraguay no tienen tiros en ESPN:
  allí la señal son los goles. Si ESPN da 0 tiros a ambos equipos (lo hace
  en cientos de partidos de la Championship, la segunda argentina o Chipre),
  se toma como estadística ausente y ese partido usa los goles. ESPN también da el calendario del día y las
  cuotas de las ligas de Understat (cruzadas por hora y nombre de equipo).
- **Córners y tarjetas** (ESPN, en todas las competiciones): córners de cada
  equipo (`wonCorners`) y tarjetas de la lista de incidencias del partido
  (amarillas y rojas). En las ligas de Understat se cruzan partido a partido
  (fecha ±36 h y nombres) con los últimos 3 años de ESPN: 98% de los partidos
  de la Premier desde 2024. 0 córners de los dos equipos se toma como dato
  ausente, igual que un partido sin incidencias. Uruguay no publica córners
  ni tarjetas y Paraguay casi no publica córners.
- **Copas internacionales** (Champions, Europa League, Conference League,
  Libertadores, Sudamericana, Concacaf Champions Cup, Leagues Cup): se modelan
  junto con las ligas de sus participantes (20 ligas UEFA, 10 CONMEBOL, 5
  CONCACAF; Liga MX y MLS en la Leagues Cup; 3 años de ESPN), así la fuerza de
  cada equipo sale sobre todo de su liga y los cruces entre países calibran
  unas ligas frente a otras. El suavizado de cada equipo apunta a la media de
  **su** liga (no a la de todo el pool) y el nivel de cada liga sale de esos
  cruces (ver "Copas contra el mercado").
- **Copas nacionales** (Copa del Rey, FA Cup, Carabao Cup, DFB-Pokal, Coppa
  Italia, Copa de Francia, Taça de Portugal, Copa KNVB, Copa de Escocia, Copa
  de la Liga escocesa, Copa do Brasil, Copa Argentina, Copa Colombia y US Open
  Cup): igual, con las ligas de su país que tiene ESPN, divisiones inferiores
  incluidas (Inglaterra hasta la National League, Escocia hasta la League Two,
  la USL en la Open Cup...); las dos copas de Inglaterra y las dos de Escocia
  se modelan juntas. Los partidos de equipos con menos de 5 partidos en 12
  meses (amateurs de categorías que ESPN no tiene) salen **sin pronóstico**
  (ver "Copas nacionales" en los resultados).
- **Campo neutral en copas:** ESPN casi nunca lo marca (ni en la final de la
  FA Cup ni en la Copa Argentina, que se juega entera en cancha neutral). Se
  deduce del estadio: un partido de copa es neutral si el local no lo juega
  en ninguno de sus estadios (donde jugó de local al menos 3 partidos de liga).
  Cubre finales y semifinales en estadio neutral y la Leagues Cup, donde ESPN
  suele poner de local al equipo mexicano aunque se juegue en la cancha del de
  la MLS (40 de 201 partidos).
- **football-data.co.uk** (señal de mercado y backtest): resultados con
  cuotas de cierre de las ligas principales y sus segundas divisiones, y de
  Liga MX, MLS, Argentina, Brasil, Japón, Rusia, Grecia, Austria, Dinamarca,
  Noruega y Suecia.
- **Cuotas pasadas de ESPN**: la ficha de cada partido
  (`.../<slug>/summary?event=<id>`) guarda las cuotas previas de DraftKings
  desde finales de 2025 (tan precisas como las de cierre de football-data:
  mismo log loss en 200 partidos de la Premier). Se usan en las copas y en
  las ligas que football-data no cubre (Colombia, Chile, Perú, Ecuador,
  Uruguay, Paraguay...), una petición por partido la primera vez.
- Caché en `data/understat_cache/`, `data/espn_cache/` (con las cuotas
  pasadas en `odds_<slug>.json`) y `data/football_data_cache/`: lo pasado no
  caduca; la temporada o el año en curso, a las 3 horas (o con
  `--refrescar`). Si una descarga falla, el script se detiene y la página lo
  avisa: nunca se rellenan datos inventados. Las lesiones y sanciones solo
  entran a través de las alineaciones (cuando se publican) y, de forma
  indirecta, de las cuotas de cierre de los partidos anteriores.

**Recién ascendidos.** En las ligas que tienen segunda división en ESPN
(las 5 grandes, Championship, Serie B, Eredivisie, Süper Lig, Escocia,
Argentina, Brasil, Colombia y Chile) esa división entra como historial: un
ascendido llega con sus partidos de la temporada anterior. En las ligas de
Understat los nombres se emparejan entre fuentes ("Leeds United" ↔ "Leeds")
solo si se parecen mucho y nunca coinciden en la misma temporada. El salto de
división se calibra con datos: un recién llegado (menos de 10 partidos en la
competición en 12 meses) marca ~10-20% menos y recibe ~20-35% más de lo que
diría su fuerza en la división inferior.

**Modelo** (`src/match_model.py`).

1. *Fuerza ajustada por rival:* para cada señal (xG o xG aproximado, goles
   y, donde hay cuotas, mercado) se ajusta con los partidos de los 12 meses anteriores al día del
   partido el modelo multiplicativo `señal = media_sede · ataque ·
   defensa_rival` (ajuste proporcional iterativo, equivalente a máxima
   verosimilitud de Poisson). Cada partido pesa según su antigüedad (el peso
   se reduce a la mitad cada 120 días) y cada equipo arranca con 2 partidos
   "de media de la liga" que evitan fuerzas extremas o nulas.
2. *Señal de mercado* (`src/market_signal.py`): de cada partido anterior con
   cuotas de cierre se despejan los goles esperados λ local/visitante que
   reproducen su 1X2 y su Over/Under (Poisson con Dixon-Coles, mínimos
   cuadrados vectorizados). Esos λ recogen lo que el mercado sabía antes de
   cada partido (fichajes, lesiones, alineaciones) y forman la tercera señal.
   Nunca entran las cuotas del propio partido que se predice. Los nombres de
   football-data se emparejan con los de la fuente por resultados (misma
   fecha ±1 día y marcador), no por parecido de nombre.
3. *Mezcla de señales y forma:* la fuerza por señal se mezcla con la fuerza
   por goles y con la de mercado, y la de 12 meses con la de los últimos 10
   partidos. Los pesos se eligen con datos (máxima verosimilitud de los
   goles reales en el periodo de entrenamiento; se probó elegirlos por log
   loss 1X2 y fue peor). Si solo hay cuotas recientes (las de ESPN), el
   entrenamiento no puede estimar el peso del mercado y se usa el típico de
   las ligas con histórico completo (70%), en proporción a los partidos
   recientes de cada equipo que tienen cuotas.
4. *Calibraciones de nivel* (también con datos de entrenamiento): goles por
   competición y sede cuando se mezclan competiciones (κ; no en las copas,
   donde empeoraba la validación), recién llegados, y el total de goles de
   cada partido se acerca a la media de su competición (el producto ataque ×
   defensa exagera las diferencias de total entre partidos: sin esto, las
   probabilidades de Over 2.5 salían demasiado extremas).
5. *Poisson con Dixon-Coles:* `λ = goles medios de la competición por sede ·
   ataque · defensa rival` (en campo neutral, la media de ambas sedes), con
   la corrección de Dixon-Coles para los marcadores bajos (ρ por máxima
   verosimilitud). De la matriz de marcadores salen el 1X2, el Over/Under
   2.5, ambos anotan y los marcadores más probables.
6. *Favorito claro:* Poisson es prudente de más con los favoritos fuertes
   (cuando decía 64%, ganaban el 70%; con 74%, el 80%; con 83%, el 90%).
   Si un resultado pasa del 55%, su probabilidad se estira en log-odds,
   `logit(p') = logit(p) + 0.5 · (logit(p) − logit(0.55))`, y los otros dos
   se reparten el resto en la misma proporción; por debajo del 55% no cambia
   nada. Umbral y estiramiento se eligieron con validación "una liga afuera"
   (se ajustan con las demás competiciones y se miden en la que queda
   afuera) sobre 8.846 partidos con cuotas de 29 competiciones: 0.55 / 0.5
   salió en 27 de las 29. Resultado: −0.0011 ± 0.0005 de log loss en total;
   −0.0073 ± 0.0024 en los partidos con un favorito claro del mercado (≥60%,
   1 de cada 5) y −0.030 con favoritos de 75% o más; +0.0004 en los
   parejos. Mejora 18 de las 29 competiciones y el Over/Under (0.6791 →
   0.6788). Con favoritos de 60-70%, 70-80% y 80% o más el modelo ahora dice
   68%, 81% y 91%; ganaron el 70%, el 80% y el 90%.
7. *Alineaciones* (`src/lineups.py`): cuando ESPN publica los titulares
   (~1 h antes), la rotación de cada equipo es la suma de titularidades
   (en sus 10 partidos anteriores de la competición) de sus 11 habituales
   que no salen de titulares, dividida por la de esos 11. El 1X2 final se
   desplaza en log-odds local/visitante en ±0.85 · (rotación local −
   rotación visitante) / 2. La diferencia entre el mercado y el modelo
   correlaciona −0.28/−0.45 con las rotaciones (buena parte de la ventaja
   del cierre son las alineaciones); con un efecto común a todas las ligas
   (por liga es demasiado ruidoso), la validación cruzada en dos mitades
   sobre 5.871 partidos de 17 ligas mejora el log loss en 0.0021. Probado y
   descartado: anticipar las rotaciones con el calendario (copas a pocos
   días), que no las predice. Solo en ligas, desde 2 h antes del inicio
   hasta 3 h después.
   Con alineaciones, la matriz de Poisson se reescala para que reproduzca
   el 1X2 ajustado (Over/Under y ambos anotan).

Hasta octubre de 2026 había además una regresión logística (racha de puntos,
localía y descanso sobre la señal de Poisson) y un ensemble de ambos. Se
quitó: su peso se elegía con los mismos partidos con que se medía, lo que
inflaba su aporte. Elegido en una mitad de la validación y medido en la otra,
el ensemble daba 1.0089 frente a 1.0084 de Poisson solo (7.325 partidos de
21 ligas), y la logística sola era peor que Poisson en 17 de las 21. Sin ella,
cada competición entrena ~40% más rápido y nada se elige mirando la
validación.

En las ligas, las filas de entrenamiento son solo partidos de la propia
competición (la división inferior solo aporta historial). Se entrena con los
partidos en los que ambos equipos tienen al menos 5 partidos de historial y
se valida con todos, como se usa el modelo.

**Validación** (log loss 1X2 en el 30% más reciente; la referencia es
predecir siempre las frecuencias de 1/X/2 del entrenamiento): las 33
competiciones mejoran la referencia, de +0.013 (Uruguay, solo goles) a
+0.171 (Primeira Liga). Lo único elegido con esos partidos son las dos
constantes del favorito claro, y siempre dejando afuera la liga que se mide. La pestaña "Rendimiento" de la página
muestra la validación y el backtest de cada competición.

**Backtest contra el mercado** (`src/backtest.py`, `src/football_data_source.py`).
Las predicciones de validación se cruzan (fecha ±1 día, marcador y nombres)
con las **cuotas de cierre** de football-data.co.uk (Pinnacle; si no, la
media del mercado; se descartan cuotas corruptas con margen fuera de 0-25%)
en las 21 competiciones que publica: las 5 grandes y sus segundas
divisiones, liga rusa, Portugal, Países Bajos, Bélgica, Turquía, Escocia,
Liga MX, MLS, Argentina, Brasil y Japón. En las demás ligas y copas se usan
las cuotas previas que ESPN guarda en la ficha de cada partido (desde finales
de 2025; hacen falta al menos 50 partidos de validación con cuotas).

Resultado en 7.325 partidos de las 21 competiciones:

| | Modelo | Cierre del mercado |
|---|---|---|
| Log loss 1X2 | **1.0073** | 0.9944 |
| Log loss Over/Under 2.5 (5.331 partidos) | 0.6788 | 0.6730 |

- Distancia al cierre: +0.013 (+0.014 antes de calibrar al favorito
  claro). Ejemplos: Premier League 1.036 vs 1.018, LaLiga 0.961 vs 0.954,
  Bundesliga 0.966 vs 0.960, Primeira Liga 0.912 vs 0.904. LaLiga 2
  (+0.0001) y la liga rusa (−0.026) quedan a la par o por delante del
  cierre. En aciertos (el resultado más probable), 50% del modelo contra 51%
  del mercado.
- Las cifras anteriores de este README (1.0145 → 1.0072 al sumar la señal
  de mercado) se midieron con el ensemble Poisson/logística, cuyo peso se
  elegía con estos mismos partidos; con esa ventaja quitada, el modelo de
  entonces daba 1.0089. La señal de mercado mejoró 20 de las 21 ligas (las
  que más, Serie A −0.016, LaLiga 2 −0.017, Primeira Liga −0.014, LaLiga
  −0.013 y Süper Lig −0.011); esas comparaciones siguen valiendo porque
  ambos lados se midieron igual.
- Con cuotas de ESPN: Colombia +0.012, Chile −0.007 (mejor que el mercado),
  Perú +0.035, Ecuador +0.024, Uruguay +0.022, Paraguay +0.023,
  Libertadores +0.073 y Sudamericana +0.049 (52 y 63 partidos). En esas
  competiciones la señal de mercado mejoró la validación de −0.001
  (Colombia, Paraguay) a −0.027 (Sudamericana). En las copas UEFA, con
  menos de 30 partidos con cuotas por copa, no hay backtest.
- Mezclar modelo y mercado sigue sin mejorar al mercado solo: el cierre ya
  contiene la información del modelo. El ROI simulado apostando cuando el
  modelo se aleja del mercado es negativo en casi todas las ligas.
- Probado y descartado, sobre los mismos partidos: vida media propia para
  la señal de mercado (60 o 30 días: ±0.0002), forma reciente propia para
  el mercado (−0.0002), elegir los pesos por log loss 1X2 en lugar de
  verosimilitud de goles (+0.0013, peor), cuotas recientes de ESPN en las
  divisiones inferiores (empeoraba Argentina, Países Bajos y Serie B) y
  añadir a las copas UEFA las ligas que ESPN no tiene (Suiza, Rumanía,
  Polonia, Finlandia e Irlanda, desde football-data: peor en las tres
  copas), estirar la diferencia local/visitante (−0.0003: incluso la mejor
  calibración a posteriori gana solo 0.0004, así que la prudencia del
  modelo con los favoritos es información que no tiene, no mala
  calibración) y descontar la temporada anterior tras el parón (−0.0001).
- Probado y descartado en noviembre de 2026 (27 ligas, 9.241 partidos de
  validación): en casi todas las ligas el modelo esperaba menos goles de los
  que salieron (−0.065 por partido; Argentina −0.24, Bélgica −0.27, Serie A
  −0.19) porque la temporada 2026/27 arrancó con más goles (Serie A 3.2 por
  partido, Bundesliga 3.5, Eredivisie 3.8). Seguir más rápido ese ritmo no
  mejora: nivel de goles de la liga ponderado por antigüedad (1X2 +0.0002 y
  +0.0005, más/menos −0.0007 y −0.0011), acercar el total a la media real de
  la liga en 12 meses en lugar de la fija del entrenamiento (1X2 +0.00002,
  más/menos −0.00024 ± 0.00025) y corregir por el error reciente (elegida
  con el entrenamiento, solo se activaba en Japón). En córners y tarjetas
  de las copas, ajustar el encogimiento y la dispersión con los partidos de
  la propia copa en lugar de todo el pool da lo mismo (−0.003 a +0.005 por
  copa).
- Probado y descartado en octubre de 2026 (diferencia total sobre los
  mismos 7.325 partidos ± su error estándar; nada supera el ruido):
  - xG aproximado con los penales convertidos: se parece más al xG real
    (correlación 0.744 → 0.776 en 15.888 partidos-equipo de las 5 grandes,
    fuera de muestra) pero no predice mejor (+0.00002 ± 0.00015; sin
    penales, −0.00007 ± 0.00010). Córners, posesión y pases de tiro casi no
    lo acercan al xG real (+0.002 de correlación entre los tres).
  - Pesar menos los partidos con una roja temprana (antes del minuto 60 o
    75, peso 0.5 o 0.2): entre +0.00002 y +0.00005.
  - Localía propia de cada equipo (altura, viajes): no se repite de una
    temporada a la siguiente (correlación entre temporadas ~0 en Liga MX,
    MLS, Colombia, Brasil y las 5 grandes): es ruido.
  - Parámetros comunes a todas las ligas en vez de los de cada una: ρ de
    Dixon-Coles −0.06 (+0.0003), peso de la forma reciente (+0.00004),
    acercamiento del total (−0.00001); ventana de 18 meses (+0.0011, peor);
    1 o 4 partidos de suavizado inicial (±0.0001).
  - xG real de Understat en lugar del aproximado: en las 5 grandes da lo
    mismo (−0.0009 ± 0.0015), así que llevarlo a las copas no cambiaría nada.
  - Descendidos en las segundas divisiones (Championship, LaLiga 2,
    2. Bundesliga, Serie B, Ligue 2): meter la primera división en el
    cálculo de fuerzas empeora (+0.003, y sobre todo en los partidos sin
    descendidos: mezclar divisiones cambia las referencias de todos los
    equipos; Serie B +0.012). Usarla solo para reconocer a los descendidos
    y darles una calibración propia también empeora (+0.0014; Ligue 2
    +0.011): con 2 o 3 descendidos por temporada y liga, lo que se aprende
    es ruido. En 88 partidos de validación con un descendido, este ganó el
    42,0%; el modelo le daba 41,4% y el mercado 44,7%. El modelo no los
    subestima: el mercado los sobrevalora.
  - La calibración ya es buena (empates y favoritos salen con frecuencias
    muy cercanas a las reales, igual que en el mercado) y mezclar el modelo
    con las cuotas no mejora a las cuotas solas (+0.0014): la distancia al
    cierre es información que el modelo no tiene (lesiones y alineaciones
    antes de que se publiquen; ESPN no publica lesionados de fútbol).
- Versión anterior: variables de Poisson en la logística (−0.0004),
  decaimiento temporal (−0.0006), historial de la división inferior
  (−0.0006), acercamiento del total (Over/Under 0.6851 → 0.6802).

Desde la terminal: `python3 modelo_prediccion.py "Arsenal" "Leeds" --backtest`.

**Picks de goles, córners y tarjetas** (`src/market_picks.py`). La regla de
la pestaña Picks → Otros mercados, aplicada a los partidos de validación de
las 33 competiciones (cada uno predicho solo con los anteriores; goles con el
modelo de goles, córners y tarjetas con su predicción previa y los parámetros
del entrenamiento):

| Nivel | Goles | Córners | Tarjetas |
|---|---|---|---|
| Fijo (90% o más) | 706 de 754: 94% (decía 93%) | 11 de 11 | 18 de 20: 90% (decía 92%) |
| Intermedio (80–90%) | 2.116 de 2.498: 85% (85%) | 363 de 437: 83% (83%) | 151 de 184: 82% (84%) |
| Arriesgado (65–80%) | 1.260 de 1.704: 74% (73%) | 646 de 861: 75% (72%) | 82 de 121: 68% (71%) |

Los parlays armados cada día de la validación con la misma regla salieron:
la fija 128 de 156 días (82%; el modelo decía 80%, 3.3 patas de media), la
intermedia 156 de 292 (53%; decía 55%, 4.1 patas) y la arriesgada 92 de 271
(34%; decía 33%, 4.0 patas). O sea, la regla acierta lo que dice. **No se
mide la ganancia:** no hay cuotas históricas de córners, tarjetas ni ambos
anotan en las fuentes (solo de más/menos 2.5 goles), y las casas pagan menos
que la cuota justa por su margen.

**Copas contra el mercado** (octubre de 2026). En las copas el modelo se
alejaba mucho de las cuotas: el 13/10 daba Galatasaray–Barcelona 30/22/49
(mercado 12/14/75), Inter–Brugge 51/23/26 (76/15/9) y Viking–Bayern 18/18/64
(5/7/87). La causa: cada equipo arrancaba con 2 partidos "de media" de todo
el pool, y con pocos cruces entre ligas ese suavizado achicaba la diferencia
entre ellas (equivalía a sumarle a cada liga decenas de partidos contra un
"equipo europeo medio").

- **Cambio** (`src/match_model.py`): con varias ligas juntas, el suavizado
  de cada equipo apunta a la media de su liga (la competición, sin copas,
  en la que más jugó en los 12 meses; los equipos que solo juegan la copa
  forman un grupo aparte), y el nivel de cada liga sale de los cruces, con
  10 partidos "de media" para que una liga casi sin cruces no se dispare.
  Además, las copas usan 3 años de ESPN en lugar de 2.
- **Resultado** en partidos de copa que el modelo no había visto, con las
  cuotas previas de ESPN (log loss 1X2; la distancia al mercado es la
  diferencia con el log loss de las cuotas):

  | Copas | Partidos | Antes | Ahora | Mercado | Distancia al mercado |
  |---|---|---|---|---|---|
  | Champions, Europa y Conference | 167 | 0.9733 | 0.9434 | 0.9234 | +0.050 → +0.020 |
  | Libertadores y Sudamericana | 243 | 1.0020 | 0.9751 | 0.9315 | +0.070 → +0.044 |

  El 13/10 quedaron Galatasaray–Barcelona 20/19/62, Inter–Brugge 66/18/16 y
  Viking–Bayern 7/10/82.
- **En las ligas no cambia nada:** solo las que tienen división inferior en el pool se mueven,
  y en total quedan igual (−0.0002 ± 0.0003 en los 7.334 partidos del
  backtest de 21 ligas).
- **Probado y descartado:** 0, 30 o 100 partidos "de media" por liga (0 es inestable,
  30 y 100 quedan más lejos del mercado), 1 o 4 partidos de suavizado por
  equipo (1 igual, 4 peor) y estirar además la diferencia local/visitante
  solo en copas (−0.002 y −0.001 de log loss, dentro del ruido).

**Pronóstico con las cuotas de la casa** (noviembre de 2026). En los 9.349
partidos de validación con cuotas de cierre de 33 competiciones, la casa
predice mejor que el modelo en casi todas (salvo la liga rusa, LaLiga 2 y
Chile), y mezclar los dos no la mejora con ningún peso:

| Log loss | Modelo | Casa | Mejor mezcla |
|---|---|---|---|
| 1X2 (9.349 partidos) | 1.0035 | **0.9880** | casa sola (peso del modelo 0; elegido en la 1.ª mitad, en la 2.ª: 0.9846 contra 1.0023 del modelo) |
| Más/menos 2.5 (6.897) | 0.6824 | **0.6756** | casa sola |

Por eso, cuando el partido ya tiene cuotas, el **pronóstico** (1X2 y todos
los mercados de goles) sale de la casa (`match_model.MARKET_ANCHOR`): su 1X2
sin margen y los goles esperados que reproducen su 1X2 y su más/menos 2.5
(`market_lambdas`). Esos goles esperados también predicen mejor que los del
modelo el resto de los mercados (diferencia de log loss ± error estándar,
6.897 partidos con más/menos):

| Mercado | Diferencia |
|---|---|
| Más de 1.5 / 2.5 / 3.5 | −0.0053 ± 0.0009 / −0.0065 ± 0.0012 / −0.0042 ± 0.0011 |
| Ambos anotan | −0.0031 ± 0.0009 |
| Marca el local / el visitante | −0.0042 ± 0.0011 / −0.0060 ± 0.0012 |

El modelo propio sigue en el detalle de cada partido y es el que busca valor
frente a la casa (con el historial del valor), el de los picks de resultado,
el de córners y tarjetas y el de los partidos sin cuotas. Para los picks de
goles por niveles, lo mejor resultó **exigir que coincidan**: cada selección
vale lo menos entre la casa y el modelo. En los mismos partidos:

| Picks de goles | Fijo (90%+) | Intermedio | Arriesgado | Parlay fija / intermedia / arriesgada (días) |
|---|---|---|---|---|
| Solo el modelo | 92.6% (decía 92.7%) | 84.7% | 73.5% | 78% / 57% / 35% |
| Solo la casa | 94.9% (decía 92.2%) | 85.6% | 75.2% | 86% / 56% / 35% |
| **Los dos (lo menos)** | **95.8%** (decía 92.2%) | **87.0%** | **78.4%** | **88% / 62% / 45%** |

Salen menos picks (3.616 contra 4.505 del modelo solo) y la probabilidad
que muestran es prudente: aciertan más de lo que dicen. La matriz de
marcadores también es ~12 veces más rápida (Poisson con numpy en lugar de
scipy.stats), lo que acelera el entrenamiento y el historial de los picks.

**Margen de la casa: método de potencia** (diciembre de 2026). Para pasar de
cuotas a probabilidades hay que quitar el margen de la casa. Hasta ahora se
repartía en proporción (método multiplicativo), pero la casa carga más margen
en los resultados poco probables, así que eso sobreestima a los tapados. Se
probaron los cuatro métodos del skill `betting` de
[sports-skills](https://github.com/machina-sports/sports-skills) en 43.232
partidos de 28 ligas (cuotas de football-data.co.uk, 2022-23 a 2026-27); el
de **potencia** (p = (1/cuota)^k, con el k que hace que sumen 1) fue el mejor
o empatado con el mejor en todas las casas (diferencia de log loss contra el
multiplicativo ± error estándar):

| Cuotas | Aditivo | Potencia | Shin |
|---|---|---|---|
| 1X2 Bet365 antes del partido (27.673) | −0.00092 ± 0.00018 | **−0.00093 ± 0.00020** | −0.00077 ± 0.00013 |
| 1X2 Bet365 al cierre (31.690) | −0.00091 ± 0.00018 | **−0.00093 ± 0.00019** | −0.00077 ± 0.00013 |
| 1X2 Pinnacle al cierre (33.668, margen 3%) | −0.00039 ± 0.00010 | **−0.00040 ± 0.00010** | −0.00032 ± 0.00007 |
| Más/menos 2.5 Bet365 antes del partido | −0.00014 ± 0.00006 | **−0.00016 ± 0.00010** | −0.00014 ± 0.00006 |

La ganancia es chica (la casa ya acierta mucho; la diferencia entre el modelo
y la casa es ~0.015) pero firme, y mayor cuanto más margen tiene la casa: las
cuotas de DraftKings que usa la app tienen 5–8%. `match_model.devig` aplica
el método al pronóstico (1X2 y más/menos 2.5 del partido) y al comparador.
En la **señal de mercado** del modelo propio (los goles esperados que se
despejan de las cuotas de cierre de partidos pasados) se probó lo mismo y la
validación del modelo empeoró un poco (log loss +0.0007 ± 0.0004 en 3.889
partidos de 10 ligas, peor en 7): sus pesos se eligieron con el método
multiplicativo, así que ahí se queda (`market_signal.DEVIG_METHOD`).

**Copas nacionales** (octubre de 2026). Se modelan como las internacionales,
con las ligas de su país (ver "Datos"). El problema eran los equipos
chicos: un amateur que solo jugó una ronda previa quedaba con la fuerza de un
equipo medio del pool (en la primera ronda de la Copa del Rey el modelo le
daba 57% a UB Lebrijana contra el Getafe; el mercado, 1%). En los partidos de
copa de validación con algún equipo de menos de 5 partidos en 12 meses (114,
51 con cuotas) el modelo daba 0.99 de log loss y el mercado 0.62: por eso
esos partidos **no se pronostican** (tampoco en las copas internacionales,
donde eran 20 partidos de rondas previas con 1.01 contra 0.93 del mercado).
Con equipos conocidos, en partidos que el modelo no había visto:

| Copas | Partidos | Aciertos (mercado) | Log loss modelo | Mercado | Distancia |
|---|---|---|---|---|---|
| 10 de Europa (Inglaterra, España, Alemania, Italia, Francia, Portugal, Países Bajos, Escocia) | 274 | 76% (74%) | 0.759 | 0.740 | +0.020 ± 0.014 |
| 5 de América (Brasil, Argentina, Colombia, US Open Cup, Leagues Cup) | 192 | 59% (59%) | 0.946 | 0.935 | +0.010 ± 0.015 |
| Total | 466 | 69% (68%) | 0.837 | 0.821 | +0.016 ± 0.011 |

(Log loss sobre los 424 partidos con cuotas de ESPN.) Queda tan cerca del
mercado como en las copas internacionales. Donde más se aleja es en la Carabao
Cup (+0.061) y la DFB-Pokal (+0.083): son las copas con más rotaciones y el
ajuste por alineaciones no se usa en copas. Con el campo neutral deducido del
estadio, la semifinal de la Copa de la Liga escocesa Rangers–Aberdeen (en
Hampden) pasó de 76/13/10 a 65/19/17 (mercado 61/23/16); en las copas
internacionales, en los partidos que ya se pronosticaban, no cambia nada
(+0.0001 ± 0.0012 en 304 partidos UEFA, −0.0006 ± 0.0046 en 249 CONMEBOL).

**Córners y tarjetas** (`src/corners_cards.py`, `src/markets.py`). Un modelo
aparte del de goles, por equipo:

1. Cada equipo tiene una tasa a favor y otra en contra, relativas a la media
   de la competición de cada partido (local y visitante por separado), con
   suavizado exponencial (vida media de 40 partidos) y encogidas hacia la
   media con 20 partidos "de media".
2. Esperado del local = media del local en la competición × su tasa a favor
   × la tasa en contra del visitante (y al revés).
3. Lo esperado se acerca a la media de la liga en la proporción que mejor
   predijo el entrenamiento (por separado para lo de cada equipo y para el
   total), y las cantidades siguen una binomial negativa con la dispersión
   ajustada con las predicciones previas a cada partido.
4. Los mercados de goles salen de la matriz de marcadores del modelo
   (reescalada al 1X2 final); "partido medio" usa los goles medios de la
   competición.

Validación (el 30% más reciente de cada competición, cada partido predicho
solo con los anteriores; 31 competiciones con córners y 32 con
tarjetas):

| Mercado | Partidos | Acierta | Con 65% o más (partidos · acierta · decía) |
|---|---|---|---|
| Más/menos de 2.5 goles (33 competiciones) | 15.617 | 56% | 10% · 68% · 69% |
| Ambos anotan | 15.617 | 56% | 3% · 68% · 67% |
| Más/menos de la línea principal de córners (9.5 o 10.5) | 8.114 | 56% | 8% · 65% · 69% |
| Quién saca más córners (empate = fallo) | 8.114 | 58% | 20% · **74%** |
| Más/menos de la línea principal de tarjetas (2.5 a 5.5) | 9.576 | 59% | 21% · 69% · 69% |
| Quién recibe más tarjetas (empate = fallo) | 9.576 | 46% | casi nunca |

- En goles, cuando el modelo da 65% o más acierta lo que dice; pasa en pocos
  partidos porque el total de goles es casi una moneda al aire.
- **Quién saca más córners** es lo más útil: los equipos que dominan sacan
  más córners, y con 65% o más acierta 3 de cada 4.
- En los **totales**, el modelo mejora poco a usar la media de la liga
  (log loss 0.6825 frente a 0.6854 en córners, 0.6702 frente a 0.6749 en
  tarjetas; mejor en 25 de 31 y 24 de 32 competiciones): lo que más pesa es
  la liga. En córners, con 65% o más se pasa un poco de confiado (65% real
  frente a 69%). En tarjetas falta el árbitro, que pesa mucho y ESPN no
  publica en el marcador.
- En 6.065 partidos de 18 ligas europeas (2025/26, football-data, con el
  mismo método) los resultados fueron parecidos: quién saca más córners 64%
  sin contar empates (77% en el cuarto de partidos más desparejos).
- No hay cuotas pasadas de córners ni de tarjetas: no se puede comprobar si
  el modelo le gana al mercado, solo sus aciertos.

## NBA (diciembre de 2026)

Página **NBA** en la sección Básquetbol. Datos de ESPN (`src/nba_source.py`): el
marcador mes a mes (`dates=AAAAMM`) trae resultados y estadísticas de equipo de
cada partido desde al menos 2015, y para los partidos por jugar las cuotas de
DraftKings (ganador, spread y total, de apertura y de cierre). Las cuotas de los
partidos ya jugados salen de la ficha de cada uno; ESPN las guarda desde
2025-26 (en 2023-24 y 2024-25 no hay). La misma ficha trae la planilla de cada
jugador (minutos, puntos, tiros, rebotes, asistencias, +/-…), que usa el ajuste
por bajas; para los partidos por jugar, el plantel de cada equipo y el reporte
de lesionados de ESPN (`/injuries`: "Out" o "Day-To-Day" con una nota que dice
si está en duda, difícil o probable).

**Modelo de equipos** (`src/nba_model.py`). Cada partido da dos filas, los puntos
de cada equipo: media + ataque del equipo + defensa del rival + localía +
cansancio (jugar la segunda noche seguida, propio y del rival). Mínimos
cuadrados ponderados con ridge, vida media de 60 días y 0.8 de peso por
temporada hacia atrás. Los parámetros se eligieron en 2024-25 (1.321 partidos
pronosticados día a día); las diferencias entre combinaciones fueron chicas.
De la diferencia y el total esperados salen las probabilidades con una normal
(desviaciones de 14.2 y 18.4 puntos, el error medido en 2024-25). Al 18/12/2026
la localía vale 1.6 puntos y la segunda noche seguida −0.5 puntos propios y
+1.2 para el rival.

**Contra la casa** (1.463 partidos con cuotas de cierre de DraftKings, cada
pronóstico hecho solo con los días anteriores):

| | Casa (cierre) | Modelo |
|---|---|---|
| Error típico de la diferencia de puntos | 14.17 | 14.78 |
| Error típico del total | 18.17 | 18.92 |
| Log loss del ganador | 0.584 | 0.612 |
| Acierto del ganador | 68.0% | 67.4% |

- La casa gana en las dos temporadas y en las tres medidas. Mezclar el modelo
  con la casa no mejora: el error de la diferencia sube de 14.17 a 14.18 con
  10% de modelo y a 14.35 con 50%.
- Apostar donde el modelo no está de acuerdo con el **cierre** pierde: entre
  −4% y −9% en spread y total, según cuánto se separe.
- El modelo sí se adelanta en parte a cómo se **mueve** la línea: lo que se
  separa de la apertura correlaciona 0.22 (diferencia) y 0.27 (total) con el
  movimiento de apertura a cierre.
- **Totales con la línea de apertura**, cuando el modelo se separa 3 puntos o
  más: el lado del modelo salió 267 de 494 (54.0%) en 2025-26 y 102 de 193
  (52.8%) en 2026-27. A −110 hace falta 52.4%: es una ventaja chica y puede ser
  suerte. La página lo marca en el partido ("se inclina por el más/menos")
  y la vista Rendimiento lo sigue con los partidos nuevos.
- Por eso la página muestra primero la casa (sin margen, método de potencia)
  y el modelo como segunda opinión, igual que en el fútbol.

**Bajas de jugadores** (`src/nba_players.py`, diciembre de 2026). El modelo de
equipos ve a cada equipo con los jugadores que tuvo en la ventana; el ajuste
suma o resta según quién juega hoy:

- Valor de cada jugador: *game score* por minuto (puntos, tiros, rebotes,
  asistencias, robos, tapones, pérdidas, faltas) sobre el de un reemplazo
  (0.25, el percentil 10 de la NBA), encogido con 300 minutos de reemplazo y
  con los mismos pesos por recencia que el modelo de equipos.
- Cambio del equipo: valor × (minutos esperados hoy − minutos promedio en los
  partidos del equipo de la ventana). Resta la estrella lesionada y el que se
  fue en un traspaso; suma el que vuelve de una lesión larga o llegó hace poco.
- Pasa a puntos con 0.37 por punto de game score en la diferencia y 0.09 en el
  total. Ese coeficiente y los parámetros (grilla de encogimiento, reemplazo y
  vida media de los minutos) se eligieron en 2024-25; las diferencias entre
  combinaciones fueron chicas. Una estrella afuera resta entre 3 y 5 puntos
  (Wembanyama 5.2, Doncic 4.1, Giannis 3.8 al 18/12/2026).
- Hoy: plantel de ESPN y reporte de lesionados; "Out" = no juega, doubtful
  25%, questionable 50%, probable 90%. Una nota de "Day-To-Day" que nombra
  otro día ("ruled out for Friday's game" leída para un partido del domingo)
  no dice nada de este partido: cuenta como duda (50%). Los de menos de 10
  minutos juegan según sus últimos 10 partidos.

Medido en los mismos partidos con cuotas de cierre (en la historia, con quién
jugó de verdad: ESPN no guarda el reporte de cada día, así que esto es lo mejor
que puede dar el ajuste; en vivo el reporte puede cambiar hasta el inicio):

| | Casa (cierre) | Modelo sin bajas | Modelo con bajas |
|---|---|---|---|
| Error de la diferencia, 2025-26 | 14.27 | 14.87 | 14.44 |
| Error de la diferencia, 2026-27 | 13.87 | 14.55 | 14.38 |
| Error del total, 2025-26 | 18.34 | 19.07 | 19.07 |
| Error del total, 2026-27 | 17.72 | 18.50 | 18.49 |
| Log loss del ganador, 2025-26 | 0.578 | 0.605 | 0.588 |
| Log loss del ganador, 2026-27 | 0.599 | 0.633 | 0.628 |

- Las bajas cierran buena parte de la distancia con la casa en la diferencia
  y el ganador (en 2026-27 el acierto del favorito igual bajó de 64.9% a
  63.7%); en el total no cambian nada. El +/- en cancha, probado como segunda
  medida, no agregó.
- Sigue sin ganarle al cierre: apostar el spread donde el modelo con bajas se
  separa 3+ puntos del cierre salió 46% en 2025-26 y 45% en 2026-27, y
  mezclarlo con la casa no mejora.

**Picks** (vista Picks; reglas en `src/nba_model.py`, récord con el pronóstico
día a día de cada partido jugado, con las bajas). Al 18/12/2026, 2025-26 |
2026-27:

| Pick | Salieron | ROI |
|---|---|---|
| Total, línea a favor (el pick) | 62% (166 de 268) \| 59% (61 de 103) | +17% |
| Total, línea quieta | 40% (24 de 60) \| 42% (8 de 19) | −23% |
| Total, línea en contra | 45% (61 de 136) \| 44% (28 de 63) | −15% |
| Ganador, fijo (85%+) | 94% (58 de 62) \| 83% (10 de 12) | −1% |
| Ganador, intermedio (75–85%) | 83% (146 de 175) \| 87% (41 de 47) | −3% |
| Ganador, arriesgado (65–75%) | 75% (199 de 266) \| 69% (72 de 105) | −5% |

Sin las bajas daban casi lo mismo (totales a favor 62% | 61%).

- **Total**: el modelo se separa 3 puntos o más de la apertura de DraftKings y
  la línea ya se movió al menos medio punto hacia el modelo. Se cuenta a la
  línea de apertura y a −110. El modelo solo ganó cuando el mercado terminó
  dándole la razón: con la línea quieta o en contra pierde, y a la línea de
  cierre los mismos picks quedan en 50%. Sacarle ese ROI pide conseguir la
  apertura cuando DraftKings ya se movió (una casa más lenta). El movimiento
  explica buena parte: apostar a la apertura hacia donde se movió la línea,
  sin el modelo, salió 57% | 59%; con el modelo de acuerdo, 62% | 61%.
- **Ganador**: favorito en el que coinciden la casa (sin margen) y el modelo,
  con lo menos de las dos probabilidades. Aciertan lo que dicen, pero a la
  cuota de cierre no dejan ganancia: sirven para armar parlays.
- Los spreads quedan afuera: frente a la apertura salieron 53% en 2025-26 y
  46% en 2026-27 (no se sostiene).

## Formato de archivo esperado

El caso principal soportado es el formato **football-data.co.uk**, como el
archivo de referencia usado para construir este proyecto (`E0 (2).csv`,
Premier League inglesa, temporada 2025-2026, 380 partidos).

Columnas reconocidas automáticamente en ese formato:

```
Div, Date, Time, HomeTeam, AwayTeam, FTHG, FTAG, FTR,
HTHG, HTAG, HTR, Referee,
HS, AS, HST, AST, HF, AF, HC, AC, HY, AY, HR, AR
```

Notas sobre este formato:

- **Cuotas de apuestas**: todas las columnas de casas de apuestas (B365,
  Pinnacle, Max, Avg, Betfair Exchange, hándicap asiático, over/under 2.5,
  versiones de apertura y cierre) se descartan automáticamente al cargar
  el archivo — no se usan en ningún cálculo.
- **xG**: este formato no incluye Expected Goals. La aplicación funciona
  igual usando solo goles reales, e indica "xG no disponible" en vez de
  omitir la fila silenciosamente.
- **Competición**: la columna `Div` (ej. `"E0"`) se mapea directo a
  competición; si el archivo tiene un único valor, se asigna
  automáticamente sin pedir selección manual.
- **Temporada**: no hay columna de temporada explícita. Cada archivo se
  trata como una sola temporada y la etiqueta (ej. `"2025-2026"`) se
  infiere a partir del rango de fechas. Si cargas varios archivos de
  distintas temporadas, se concatenan respetando el orden cronológico.
- **HTHG/HTAG/HTR/Referee**: se detectan y se conservan en el dataframe,
  aunque no se usan todavía en ningún cálculo.

Para archivos con otros nombres de columna (español, snake_case, etc.), el
mapeo automático intenta reconocer variantes comunes (`Local`/`Equipo
Local`/`home_team`, etc.). Si una columna obligatoria no se puede
identificar, la aplicación pide seleccionarla manualmente desde un menú
desplegable en la barra lateral antes de continuar.

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

## Reglas de diseño

- No se inventan estadísticas: cuando no hay datos suficientes para
  calcular una métrica, se muestra "Datos insuficientes" en vez de un
  valor inventado.
- No se usan datos futuros para predecir partidos históricos: los cálculos
  respetan el orden cronológico.
- Las semillas aleatorias están fijadas (`RANDOM_SEED = 42` en
  `src/utils.py`) para resultados reproducibles en las fases con modelos
  entrenados.
- Ninguna probabilidad mostrada garantiza el resultado real de un partido.

## Hoja de ruta

Las tres fases planeadas (base funcional, modelo de respaldo, exportación)
están completas.

**Mejoras futuras** (no implementadas todavía, mencionadas pero fuera de
alcance por ahora): Random Forest / Gradient Boosting / XGBoost como
alternativas al modelo de respaldo, SHAP para explicabilidad, exportación
a PDF, matriz de marcadores como imagen (PNG) en vez de CSV, tema oscuro
nativo, mercados de córners y tarjetas en el Predictor de archivos cuando el
archivo lo permita (en Partidos del día ya están, con datos de ESPN).
