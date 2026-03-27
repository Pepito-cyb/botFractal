# PROJECT DIRECTION - Fractal Crypto Trading Bot

> Este documento es la fuente de verdad para cualquier agente de IA que trabaje en este proyecto.
> Contiene la vision completa, la base academica, la arquitectura actual, y los objetivos pendientes.

---

## 1. Vision del Proyecto

Construir un **bot de trading algoritmico para criptomonedas** que detecte regimenes de mercado usando **analisis fractal** (exponente de Hurst) y dimensione posiciones con el **Criterio de Kelly**, respaldado por un sistema completo de backtesting, simulacion Monte Carlo y validacion Walk-Forward. Todo accesible desde un dashboard web en tiempo real.

La idea central es: **los mercados no son aleatorios**. Tienen memoria fractal medible. Cuando esa memoria es fuerte (persistencia), el bot opera trend-following. Cuando desaparece (ruido), el bot se queda flat. El tamano de cada posicion lo decide Kelly automaticamente segun el edge estadistico real.

---

## 2. Base Academica - Los 3 PDFs Fundamentales

### 2.1. Peters (1989) - "Fractal Structure in the Capital Markets"
**Archivo:** `Fractal_Structure_in_the_Capital_Markets.pdf`
**Publicacion:** Financial Analysts Journal, Vol. 45, No. 4, pp. 32-37

**Que dice:**
- La Hipotesis del Mercado Eficiente (EMH) afirma que los retornos son un random walk puro (movimiento browniano). Peters demuestra que esto es falso.
- Usando **Rescaled Range (R/S) Analysis** (desarrollado originalmente por H.E. Hurst en los anos 50 para estudiar el rio Nilo), Peters analizo retornos mensuales del S&P 500, bonos del Tesoro a 30 anos y retornos relativos stock/bond desde enero 1950 hasta junio 1988.
- **Resultados clave:**
  - S&P 500: H = 0.61 (R-squared = 98.8%) -> persistencia del 16.8%
  - Bonos 30y: H = 0.64 (R-squared = 97.8%) -> persistencia del 21.5%
  - Stock/Bond relativo: H = 0.66 (R-squared = 97.8%) -> persistencia del 24.5%
- Los mercados exhiben **movimiento browniano fraccionario** (fractional Brownian motion): tienen memoria de largo plazo que persiste hasta que un evento exogeno cambia el sesgo.

**Conceptos fundamentales para el bot:**
- **H = 0.5**: Random walk puro, no hay memoria -> NO operar
- **H > 0.5**: Serie persistente (trending) -> operar trend-following
- **H < 0.5**: Serie anti-persistente (mean-reverting) -> operar mean-reversion
- La correlacion entre periodos se calcula como: `C_N = 2^(2H-1) - 1`
- La ley empirica de Hurst: `R/S = (N/2)^H`
- H se estima por regresion OLS entre log(R/S) y log(N) para distintos N

**Como se aplica en el codigo:**
- `backend/core/fractal/rs_analysis.py` implementa el R/S Analysis de Peters
- `backend/core/strategy/regime_detector.py` usa los umbrales de H para clasificar regimenes
- El R/S se usa como **cross-validation** del estimador primario (MF-DFA)

---

### 2.2. Tang et al. (2024) - "Stylized Facts of High-Frequency Bitcoin Time Series"
**Archivo:** `2402.11930v2.pdf`
**Publicacion:** arXiv:2402.11930v2 (Universidad de Sydney)

**Que dice:**
- Analiza datos intradiarios de Bitcoin (BTC/USD) de 2018 a 2022, frecuencia de 10 minutos, datos tick-by-tick de Reuters Datascope.
- Identifica dos periodos distintos con cambio abrupto de volatilidad: 2019-20 y 2021-22.
- **Hallazgos clave para el bot:**

  1. **Distribuciones de colas pesadas (fat tails):** Los retornos de Bitcoin NO siguen una distribucion gaussiana. Siguen una **distribucion q-Gaussiana**, que es una generalizacion que captura las colas pesadas. Parametro q entre 1 y 3 (q=1 es gaussiana normal, q>1 tiene colas mas pesadas).

  2. **Difusion anomala:** El desplazamiento cuadratico medio de los retornos escala con el tiempo como `<x^2> ~ t^H`, donde H != 0.5. Esto confirma que Bitcoin NO es un random walk.

  3. **Multifractalidad:** Usando **Multifractal Detrended Fluctuation Analysis (MF-DFA)**, demuestran que Bitcoin es multifractal: el exponente H varia segun el orden del momento (q). El espectro completo h(q) revela la complejidad de la dinamica de precios.

  4. **Hurst via MF-DFA:** El exponente h(2) del MF-DFA es el equivalente al Hurst clasico pero **mas robusto para series no estacionarias** (como crypto). Periodo 1: H ~ 0.42 (subdifusion). Periodo 2: H ~ 0.49 (casi eficiente). El mercado gano eficiencia con el tiempo.

  5. **Autocorrelacion de retornos:** Decae rapidamente (memoria finita de corto plazo), consistente con EMH a corto plazo pero con dependencia de largo plazo medible por R/S y DFA.

  6. **Clustering de volatilidad:** La volatilidad se agrupa: periodos de alta volatilidad siguen a otros de alta volatilidad (Mandelbrot). Esto justifica el modulo de deteccion de spikes de volatilidad.

**Como se aplica en el codigo:**
- `backend/core/fractal/mf_dfa.py` implementa el MF-DFA completo del paper
- `backend/core/fractal/q_gaussian.py` implementa el ajuste q-Gaussiano para Monte Carlo
- `backend/core/fractal/hurst_engine.py` usa h(2) del MF-DFA como estimador primario
- `backend/engine/monte_carlo.py` genera paths sinteticos con distribucion q-Gaussiana (no gaussiana)
- La anchura multifractal `delta_h = max(h) - min(h)` se calcula como medida de complejidad

**Por que MF-DFA y no solo R/S:**
- R/S es susceptible a outliers y puede dar estimaciones sesgadas en crypto (Tang et al.)
- MF-DFA maneja mejor series no estacionarias (crypto es altamente no estacionaria)
- MF-DFA da un espectro completo, no solo un numero
- Se usa R/S como cross-validation (si ambos coinciden, mayor confianza)

---

### 2.3. Thorp (2007) - "The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market"
**Archivo:** `Thorpe_KellyCriterion2007.pdf`
**Publicacion:** Handbook of Asset and Liability Management, Vol. 1 (Elsevier)

**Que dice:**
- Edward O. Thorp (el matematico que vencio a los casinos contando cartas) explica el Criterio de Kelly para maximizar el crecimiento geometrico del capital a largo plazo.

**Conceptos fundamentales:**

1. **Kelly Discreto (Seccion 2-3):** Para apuestas con probabilidad p de ganar y q = 1-p de perder:
   - Fraccion optima: `f* = p - q` (para pagos iguales)
   - Para pagos desiguales: `f* = (bp - q) / b` donde b es el ratio ganancia/perdida
   - La funcion de crecimiento: `g(f) = p*log(1+f) + q*log(1-f)`
   - g(f) tiene un unico maximo en f* y g(f*) > 0 cuando hay edge positivo

2. **Propiedades del Kelly (Teorema 1):**
   - (i) Si g(f) > 0, el capital crece a infinito casi seguramente
   - (ii) Si g(f) < 0, el capital va a 0 casi seguramente
   - (iii) En g(f) = 0, el capital oscila entre 0 e infinito
   - (iv) Kelly maximiza la tasa de crecimiento asintoticamente
   - (v) Kelly minimiza el tiempo esperado para alcanzar cualquier meta

3. **Kelly Continuo (Seccion 7.1):** Para mercados financieros:
   - `f* = (m - r) / s^2` donde m = retorno esperado, r = tasa libre de riesgo, s = desviacion estandar
   - Esta es la aproximacion que conecta Kelly con teoria de portfolio

4. **Half-Kelly (Seccion 7.3):** En la practica, apostar Kelly completo es demasiado volatil:
   - Half-Kelly (`f_actual = f*/2`) logra ~75% del crecimiento con ~50% de la volatilidad
   - Es el estandar de la industria para gestion de riesgo real
   - "The case for fractional Kelly" - Thorp recomienda explicitamente fracciones de Kelly

5. **Probabilidad de ruina (Seccion 3.2):**
   - Con Kelly, la probabilidad de que tu capital caiga a una fraccion x del bankroll inicial es: `P(ruin to x) = x^(1-f*/f)` para fraccion f
   - Con Half-Kelly, la probabilidad de ruina es cuadraticamente menor

**Como se aplica en el codigo:**
- `backend/core/kelly/criterion.py` implementa:
  - Kelly discreto con pagos desiguales (Seccion 3): `f* = (b*p - q) / b`
  - Ajuste por comisiones: `b_net = b - fee`, `loss_net = 1 + fee`
  - Kelly continuo (Seccion 7.1): `f* = (m - r) / s^2`
  - Calculo de tasa de crecimiento: `g(f) = p*log(1+b*f) + q*log(1-f)`
- `backend/core/kelly/position_sizer.py` implementa:
  - Half-Kelly cap (Seccion 7.3): `f_actual = min(f*, kelly_cap) / 2`
  - Max position 20% del equity (seguridad adicional)
  - Min edge threshold 0.5% (debe superar comisiones para operar)
  - Bayesian blending para pocas trades (< 30): mezcla prior uniforme con datos observados
  - Bootstrap position 5% mientras aprende (primeras trades)
  - Scaling por volatilidad (reduce posicion en spikes de vol)

---

## 3. Arquitectura del Sistema

### 3.1. Pipeline de Trading (Live y Backtest)

```
Binance API (klines 1m via REST/WebSocket)
         |
         v
  Price Buffer (ventana rolling de 1024 velas)
         |
         v
  Hurst Engine
  +-- MF-DFA h(2)  [estimador primario - Tang et al. 2024]
  +-- R/S Analysis  [cross-validation - Peters 1989]
  +-- delta_h       [anchura multifractal]
  +-- agreement     [concordancia entre estimadores]
         |
         v
  Regime Detector
  +-- EMA smoothing del H crudo
  +-- Hysteresis band (+/- 0.02) anti-flapping
  +-- Debounce: 3 lecturas consecutivas para confirmar cambio
  +-- Resultado: PERSISTENT | NOISE | ANTI_PERSISTENT | TRANSITION
         |
         v
  Signal Generator
  +-- Regimen + Direccion de tendencia (SMA crossover fast=20, slow=50)
  +-- PERSISTENT + uptrend   -> LONG
  +-- PERSISTENT + downtrend -> SHORT
  +-- NOISE o TRANSITION     -> FLAT (no operar)
  +-- Ruptura de PERSISTENT  -> CLOSE posicion abierta
         |
         v
  Position Sizer (Kelly)
  +-- Calcula f* con datos historicos de win_rate y win/loss ratio
  +-- Aplica Half-Kelly cap
  +-- Ajusta por volatilidad actual
  +-- Respeta max position % y max drawdown
  +-- Resultado: tamano_usd y cantidad del activo
         |
         v
  Trade Manager
  +-- Maquina de estados: IDLE <-> OPEN
  +-- Entry con ATR-based stop-loss y take-profit
  +-- Tracking de PnL en tiempo real
  +-- Log de cada trade a DB con razon de entrada/salida
         |
         v
  Risk Guards
  +-- Drawdown Guard: si equity cae > 15% del peak, para todo
  +-- Volatility Monitor: si vol spike > 2sigma, reduce Kelly fraction
```

### 3.2. Motores de Analisis

| Motor | Proposito | Metodo |
|-------|-----------|--------|
| **Backtester** | Replay historico, medir performance | Event-driven, mismos componentes que live |
| **Monte Carlo** | Estimar distribuciones de riesgo/retorno | N paths sinteticos q-Gaussianos (no gaussianos) |
| **Walk-Forward** | Prevenir overfitting | In-sample optimiza, out-of-sample valida |

### 3.3. Stack Tecnologico

| Capa | Tecnologia |
|------|------------|
| Backend API | FastAPI 0.109 + Uvicorn |
| Computo cientifico | NumPy 1.26 + SciPy 1.12 |
| Exchange | CCXT 4.2 (Binance) |
| Base de datos | SQLite via aiosqlite + SQLAlchemy 2.0 |
| Frontend | Next.js 16 + React 19 + TypeScript |
| UI Components | Shadcn/UI + Tailwind CSS 4 |
| Charts | Lightweight Charts 5.1 + Recharts 3.8 |
| Comunicacion | REST API + SSE (Server-Sent Events) |

### 3.4. Estructura de Directorios

```
botFractalCrypto/
  backend/
    main.py                    # FastAPI entry point + rutas
    config.py                  # Pydantic settings desde .env
    core/
      fractal/
        hurst_engine.py        # Orquestador MF-DFA + R/S
        mf_dfa.py              # Multifractal DFA (Tang et al.)
        rs_analysis.py         # Rescaled Range (Peters)
        q_gaussian.py          # Distribucion q-Gaussiana
      kelly/
        criterion.py           # Formulas Kelly (Thorp)
        position_sizer.py      # Sizing seguro con constraints
      risk/
        drawdown_guard.py      # Max drawdown tracking
        volatility.py          # Vol tracking + spike detection
      strategy/
        regime_detector.py     # H -> Regimen (Peters framework)
        signal_generator.py    # Regimen + Trend -> Senal
        trade_manager.py       # Ciclo de vida de posiciones
    engine/
      backtester.py            # Event-driven backtester
      monte_carlo.py           # Simulacion Monte Carlo
      walk_forward.py          # Validacion Walk-Forward
    data/
      historical.py            # Descarga klines de Binance
      price_buffer.py          # Buffer circular de precios
    db/
      models.py                # Schema SQLite (6 tablas)
      repository.py            # Operaciones CRUD
    api/                       # Endpoints adicionales
    tests/                     # Unit tests (pytest)
  frontend/
    src/app/
      page.tsx                 # Dashboard principal
      backtest/page.tsx        # UI de backtesting
      montecarlo/page.tsx      # UI de Monte Carlo
      walkforward/page.tsx     # UI de Walk-Forward
    src/components/ui/         # Shadcn components
    src/lib/
      api.ts                   # Cliente API fetch
      types.ts                 # Interfaces TypeScript
  data/                        # SQLite DB + datos runtime
  logs/                        # Logs de aplicacion
  .env                         # Configuracion (API keys, umbrales)
```

---

## 4. Configuracion Clave (.env)

```
# Modo de operacion
BOT_MODE=paper                 # paper (simulado) | testnet | live

# Umbrales de Hurst (Peters framework)
BOT_H_PERSISTENT=0.60          # H > 0.60 = trending
BOT_H_NOISE_LOW=0.45           # 0.45 < H < 0.55 = random walk
BOT_H_NOISE_HIGH=0.55
BOT_H_ANTI_PERSISTENT=0.40     # H < 0.40 = mean-reverting

# Kelly Criterion (Thorp)
BOT_KELLY_CAP=0.5              # Half-Kelly
BOT_MAX_POSITION_PCT=0.20      # Max 20% equity por trade
BOT_MAX_DRAWDOWN_PCT=0.15      # Stop si drawdown > 15%

# Analisis fractal
BOT_PRICE_WINDOW=1024          # Velas para calcular H
BOT_DFA_MIN_SCALE=10           # Escala minima MF-DFA
BOT_DFA_NUM_SCALES=20          # Numero de escalas
```

---

## 5. Metricas de Performance del Backtester

El backtester calcula estas metricas para evaluar la estrategia:

| Metrica | Que mide |
|---------|----------|
| **Sharpe Ratio** | Retorno ajustado por riesgo (> 1.0 es bueno, > 2.0 excelente) |
| **Sortino Ratio** | Como Sharpe pero solo penaliza volatilidad a la baja |
| **Calmar Ratio** | CAGR / Max Drawdown |
| **Max Drawdown** | Caida maxima peak-to-trough (objetivo: < 15%) |
| **Win Rate** | % de trades ganadoras |
| **Profit Factor** | Ganancias brutas / Perdidas brutas (> 1.5 es bueno) |
| **CAGR** | Retorno anualizado compuesto |

El Monte Carlo anade:
- Percentiles de retorno (p5, p25, p50, p75, p95)
- Percentiles de drawdown
- **Probabilidad de ruina** (equity < 50% del capital inicial)

El Walk-Forward anade:
- **Degradacion IS vs OOS**: cuanto peor rinde fuera de muestra vs dentro
- Si degradacion > 50%, la estrategia probablemente esta overfitted

---

## 6. Objetivos del Proyecto (Roadmap)

### Fase 1 - Core Engine (COMPLETADO)
- [x] MF-DFA y R/S Analysis
- [x] Regime Detector con hysteresis y debounce
- [x] Signal Generator (regimen + SMA crossover)
- [x] Kelly Criterion con safety constraints
- [x] Position Sizer con Bayesian blending
- [x] Trade Manager (state machine)
- [x] Risk guards (drawdown + volatility)
- [x] Event-driven backtester
- [x] Monte Carlo con q-Gaussiana
- [x] Walk-Forward validation
- [x] SQLite persistence layer
- [x] FastAPI con endpoints para backtest/MC/WF
- [x] Frontend Next.js con dashboard y paginas de analisis

### Fase 2 - Validacion y Robustez (PENDIENTE)
- [ ] Ejecutar backtests extensivos en multiples pares y timeframes
- [ ] Validar que los umbrales de H (0.40/0.45/0.55/0.60) son optimos para crypto
- [ ] Comparar rendimiento MF-DFA vs R/S en distintas condiciones de mercado
- [ ] Tests de estres: eventos cisne negro (crash COVID, Luna/UST, FTX)
- [ ] Verificar que el Half-Kelly cap es adecuado o si 1/3 Kelly es mejor para cuentas pequenas
- [ ] Optimizar el tamano de ventana (1024 velas puede ser mucho o poco)
- [ ] Validar Walk-Forward con ventanas de distintos tamanos
- [ ] Unit tests completos (cobertura > 80%)
- [ ] Integration tests end-to-end del pipeline completo

### Fase 3 - Trading en Vivo (PENDIENTE)
- [ ] WebSocket feed en tiempo real de Binance
- [ ] Loop de trading autonomo (recalcular H cada N velas, generar senales, ejecutar)
- [ ] Paper trading mode funcional (simula ordenes sin dinero real)
- [ ] Testnet trading (ordenes reales en testnet de Binance)
- [ ] Logging exhaustivo de cada decision (H calculado, regimen detectado, senal generada, posicion tomada)
- [ ] Alertas (Telegram/Discord) para cambios de regimen y trades ejecutados
- [ ] Manejo de reconexiones, rate limits, y errores de API
- [ ] Graceful shutdown sin perder estado

### Fase 4 - Dashboard en Tiempo Real (PENDIENTE)
- [ ] WebSocket/SSE desde backend al frontend para datos live
- [ ] Grafico de precio con overlay del exponente de Hurst en tiempo real
- [ ] Indicador visual del regimen actual (color-coded)
- [ ] Fraccion de Kelly actual y tamano de posicion sugerido
- [ ] Equity curve en tiempo real
- [ ] Historial de trades con detalles de cada operacion
- [ ] Metricas de performance actualizadas en vivo
- [ ] Panel de configuracion interactivo (cambiar umbrales sin reiniciar)

### Fase 5 - Mejoras Avanzadas (FUTURO)
- [ ] Soporte multi-par (BTCUSDT, ETHUSDT, etc.) con correlacion cruzada
- [ ] Soporte multi-timeframe (combinar H de 1m, 5m, 1h, 4h)
- [ ] Optimizacion bayesiana de hiperparametros (en lugar de grid search)
- [ ] Machine learning para refinar umbrales de regimen dinamicamente
- [ ] Analisis de sentimiento como input adicional al regime detector
- [ ] Portfolio-level Kelly (Thorp Seccion 8.4) para multiples posiciones
- [ ] Soporte para otros exchanges (Bybit, OKX, Kraken)
- [ ] Docker compose para deploy facil
- [ ] CI/CD pipeline con tests automaticos

---

## 7. Decisiones de Diseno Importantes

### Por que MF-DFA como estimador primario y no R/S
- Tang et al. (2024) demuestran que R/S es susceptible a outliers en datos de alta frecuencia de crypto
- MF-DFA maneja series no estacionarias (crypto lo es)
- MF-DFA da el espectro completo h(q), no solo un H escalar
- R/S se mantiene como cross-validation (si ambos coinciden, mas confianza en la senal)

### Por que Half-Kelly y no Kelly completo
- Thorp (Seccion 7.3) recomienda explicitamente fracciones de Kelly
- Kelly completo tiene drawdowns extremos (~50% es normal)
- Half-Kelly da ~75% del crecimiento con ~50% de la varianza
- Para cuentas pequenas (100-500 EUR), las comisiones erosionan el edge y Kelly lo captura automaticamente

### Por que q-Gaussiana para Monte Carlo y no Gaussiana
- Tang et al. (2024) demuestran que retornos de Bitcoin siguen q-Gaussiana con q > 1
- Una simulacion gaussiana subestimaria la probabilidad de eventos extremos
- La q-Gaussiana captura las colas pesadas observadas empiricamente
- Esto hace que la estimacion de riesgo (probabilidad de ruina, max drawdown) sea mas realista

### Por que Walk-Forward y no solo backtesting
- Un backtest puro puede estar overfitted a datos historicos
- Walk-Forward simula como funcionaria la estrategia "en produccion": optimiza con datos pasados, testea con datos futuros
- La metrica de degradacion IS vs OOS es la mejor medida de robustez
- Si el Sharpe in-sample es 2.0 pero el out-of-sample es 0.5, la estrategia no es confiable

### Hysteresis y debounce en Regime Detector
- Sin hysteresis, el regimen "flapping" (cambiar constantemente entre estados) generaria senales falsas y overtrading
- La banda de hysteresis (+/- 0.02 alrededor de cada umbral) crea una zona muerta
- El debounce (3 lecturas consecutivas) asegura que un cambio de regimen es real y no ruido

### Bayesian blending en Position Sizer
- Con pocas trades (< 30), la estimacion de win_rate y win/loss ratio es poco confiable
- Se mezcla un prior uniforme (50% win rate, 1:1 ratio) con los datos observados
- A medida que se acumulan trades, el peso de los datos crece y el prior se desvanece
- Esto evita apuestas agresivas basadas en 3-4 trades de suerte

---

## 8. Consideraciones para Cuentas Pequenas

Este bot esta disenado para funcionar con cuentas desde ~100 EUR. Consideraciones especiales:

1. **Comisiones de Binance** (0.1% maker/taker): En una cuenta de 100 EUR, una posicion del 20% (20 EUR) paga ~0.04 EUR en comisiones. El edge debe superar esto.
2. **Minimo de Binance**: $6 por operacion. El position sizer nunca sugiere menos de esto.
3. **Kelly naturalmente se ajusta**: Con menos edge (comisiones erosionan), Kelly reduce la fraccion automaticamente. No hace falta logica especial para cuentas pequenas.
4. **Bootstrap phase**: Las primeras trades usan 5% fijo del equity mientras se acumulan datos para Kelly.

---

## 9. API Endpoints Existentes

| Metodo | Ruta | Descripcion |
|--------|------|-------------|
| GET | `/api/health` | Health check del servidor |
| GET | `/api/config` | Obtener configuracion actual |
| PUT | `/api/config` | Actualizar configuracion |
| POST | `/api/backtest/run` | Lanzar backtest (background task) |
| GET | `/api/backtest/{run_id}` | Obtener resultado de backtest |
| GET | `/api/backtest/list` | Listar todos los backtests |
| POST | `/api/montecarlo/run` | Lanzar simulacion Monte Carlo |
| GET | `/api/montecarlo/{run_id}` | Obtener resultado de Monte Carlo |
| POST | `/api/walkforward/run` | Lanzar Walk-Forward validation |
| GET | `/api/walkforward/{run_id}` | Obtener resultado de Walk-Forward |

---

## 10. Instrucciones para Agentes de IA

### Principios
1. **Toda decision de trading debe estar respaldada por los papers.** No inventar indicadores o reglas arbitrarias. Si se anade algo nuevo, debe tener justificacion academica o empirica.
2. **Mantener el pipeline limpio.** Cada componente tiene una responsabilidad clara. No mezclar logica de fractal con logica de Kelly.
3. **Tests primero.** Cualquier cambio en el core engine debe tener tests que verifiquen el comportamiento correcto.
4. **No romper el backtester.** El backtester usa los mismos componentes que el trading live. Si cambias un componente, verifica que el backtester sigue funcionando.
5. **Respetar los safety constraints.** Nunca eliminar o debilitar los guards de riesgo (max drawdown, Kelly cap, min edge). Estos existen por una razon.

### Contexto de codigo
- El backend esta en Python, el frontend en TypeScript/React
- La base de datos es SQLite (simple, local, sin servidor externo)
- La comunicacion es REST API + SSE (no GraphQL)
- El exchange objetivo es Binance (CCXT como wrapper)
- Los tres PDFs en la raiz del proyecto son la biblia del sistema

### Que NO hacer
- No cambiar los umbrales de Hurst sin justificacion empirica
- No eliminar el Half-Kelly cap
- No usar distribucion gaussiana donde se deberia usar q-Gaussiana
- No simplificar el regime detector eliminando hysteresis o debounce
- No agregar dependencias pesadas sin necesidad (el stack es intencionalmente ligero)
