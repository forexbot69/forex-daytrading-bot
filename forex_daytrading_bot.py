"""
==================================================
  BOT DE SEÑALES FOREX — DAY TRADING (15 minutos)
==================================================
  Pares:       EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD
  Timeframe principal: 15 minutos
  Filtro de tendencia: 4 horas
  Indicadores: EMA20/50, RSI, MACD, Bollinger Bands, Stochastic, ADX
  Intervalo de revisión: cada 15 minutos
==================================================

LÓGICA:
  1. Revisa la tendencia en 4H (alcista / bajista / lateral)
  2. Solo busca señales en 15 min A FAVOR de esa tendencia
  3. Requiere ADX > 20 (tendencia con fuerza real, no mercado plano)
  4. Requiere mínimo 3 de 5 indicadores de 15 min coincidiendo

REQUISITOS:
  pip install requests pandas ta schedule
"""

import schedule
import time
import requests
import pandas as pd
from datetime import datetime
import ta

# ==================================================
#   ⚙️  CONFIGURACIÓN
# ==================================================

PARES = ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD"]

SIMBOLOS_YAHOO = {
    "EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X", "USD/CAD": "USDCAD=X"
}

RSI_SOBREVENTA  = 30
RSI_SOBRECOMPRA = 70
STOCH_SOBREVENTA  = 20
STOCH_SOBRECOMPRA = 80
ADX_MINIMO = 20              # Por debajo de esto, se considera mercado sin tendencia clara
MINIMO_CONFIRMACIONES = 3    # De 5 indicadores en 15 min

# ==================================================
#   📊  OBTENER DATOS
# ==================================================

def obtener_datos(par, interval, rango):
    simbolo = SIMBOLOS_YAHOO[par]
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{simbolo}?interval={interval}&range={rango}"
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=10)
        data = r.json()
        quote = data["chart"]["result"][0]["indicators"]["quote"][0]
        timestamps = data["chart"]["result"][0]["timestamp"]
        df = pd.DataFrame({
            "high":  quote["high"],
            "low":   quote["low"],
            "close": quote["close"]
        }, index=pd.to_datetime(timestamps, unit="s"))
        df.dropna(inplace=True)
        return df
    except Exception as e:
        print(f"[ERROR] {par} ({interval}): {e}")
        return None

# ==================================================
#   📈  FILTRO 1 — TENDENCIA EN 4 HORAS
# ==================================================

def obtener_tendencia_4h(par):
    """Devuelve 'ALCISTA', 'BAJISTA' o 'LATERAL' según EMA20 vs EMA50 en 4H."""
    df = obtener_datos(par, "1h", "60d")  # usamos 1h y agrupamos a 4h
    if df is None or len(df) < 220:
        return None, None

    df_4h = df.resample("4h").agg({"high": "max", "low": "min", "close": "last"}).dropna()

    if len(df_4h) < 55:
        return None, None

    df_4h["ema20"] = ta.trend.EMAIndicator(df_4h["close"], window=20).ema_indicator()
    df_4h["ema50"] = ta.trend.EMAIndicator(df_4h["close"], window=50).ema_indicator()
    df_4h["adx"]   = ta.trend.ADXIndicator(df_4h["high"], df_4h["low"], df_4h["close"], window=14).adx()

    u = df_4h.iloc[-1]

    if u["ema20"] > u["ema50"]:
        tendencia = "ALCISTA"
    elif u["ema20"] < u["ema50"]:
        tendencia = "BAJISTA"
    else:
        tendencia = "LATERAL"

    return tendencia, round(u["adx"], 2)

# ==================================================
#   📈  FILTRO 2 — INDICADORES EN 15 MINUTOS
# ==================================================

def analizar_15m(par, tendencia_4h):
    df = obtener_datos(par, "15m", "5d")
    if df is None or len(df) < 60:
        return None

    df["ema20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()
    df["ema50"] = ta.trend.EMAIndicator(df["close"], window=50).ema_indicator()
    df["rsi"]   = ta.momentum.RSIIndicator(df["close"], window=14).rsi()

    macd = ta.trend.MACD(df["close"], window_slow=26, window_fast=12, window_sign=9)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()

    bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
    df["bb_high"] = bb.bollinger_hband()
    df["bb_low"]  = bb.bollinger_lband()

    stoch = ta.momentum.StochasticOscillator(df["high"], df["low"], df["close"], window=14, smooth_window=3)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    df["adx"] = ta.trend.ADXIndicator(df["high"], df["low"], df["close"], window=14).adx()

    u  = df.iloc[-1]
    up = df.iloc[-2]

    puntos_compra = 0
    puntos_venta  = 0
    razones = []

    if u["ema20"] > u["ema50"]:
        puntos_compra += 1
        razones.append("EMA20 > EMA50")
    elif u["ema20"] < u["ema50"]:
        puntos_venta += 1
        razones.append("EMA20 < EMA50")

    if u["rsi"] < RSI_SOBREVENTA:
        puntos_compra += 1
        razones.append("RSI sobreventa")
    elif u["rsi"] > RSI_SOBRECOMPRA:
        puntos_venta += 1
        razones.append("RSI sobrecompra")

    if u["macd"] > u["macd_signal"] and up["macd"] <= up["macd_signal"]:
        puntos_compra += 1
        razones.append("MACD cruce alcista")
    elif u["macd"] < u["macd_signal"] and up["macd"] >= up["macd_signal"]:
        puntos_venta += 1
        razones.append("MACD cruce bajista")

    if u["close"] <= u["bb_low"]:
        puntos_compra += 1
        razones.append("Toca banda inferior BB")
    elif u["close"] >= u["bb_high"]:
        puntos_venta += 1
        razones.append("Toca banda superior BB")

    if u["stoch_k"] < STOCH_SOBREVENTA and u["stoch_k"] > u["stoch_d"]:
        puntos_compra += 1
        razones.append("Stochastic sobreventa + cruce")
    elif u["stoch_k"] > STOCH_SOBRECOMPRA and u["stoch_k"] < u["stoch_d"]:
        puntos_venta += 1
        razones.append("Stochastic sobrecompra + cruce")

    adx_15m = round(u["adx"], 2)

    # ==================================================
    #   DECISIÓN FINAL — combinando los 3 filtros
    # ==================================================
    senal     = "NEUTRAL ⚪"
    confianza = "-"

    adx_ok = adx_15m >= ADX_MINIMO

    if tendencia_4h == "ALCISTA" and puntos_compra >= MINIMO_CONFIRMACIONES and adx_ok:
        senal     = "COMPRA 🟢"
        confianza = "Alta" if puntos_compra >= 4 else "Media"
    elif tendencia_4h == "BAJISTA" and puntos_venta >= MINIMO_CONFIRMACIONES and adx_ok:
        senal     = "VENTA 🔴"
        confianza = "Alta" if puntos_venta >= 4 else "Media"

    return {
        "par": par,
        "precio": round(u["close"], 5),
        "senal": senal,
        "confianza": confianza,
        "rsi": round(u["rsi"], 2),
        "adx_15m": adx_15m,
        "puntos_compra": puntos_compra,
        "puntos_venta": puntos_venta,
        "razones": razones
    }

# ==================================================
#   🔄  CICLO PRINCIPAL
# ==================================================

def ejecutar():
    print(f"\n{'='*70}")
    print(f"📊 SEÑALES DAY TRADING (15 min + filtro 4H) — {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    print(f"{'='*70}")

    for par in PARES:
        tendencia_4h, adx_4h = obtener_tendencia_4h(par)

        if tendencia_4h is None:
            print(f"\n{par}: Error al obtener tendencia 4H")
            continue

        print(f"\n--- {par} ---")
        print(f"   Tendencia 4H: {tendencia_4h} (ADX 4H: {adx_4h})")

        if tendencia_4h == "LATERAL":
            print(f"   ⏸  Mercado sin tendencia clara en 4H — se ignora este par")
            continue

        r = analizar_15m(par, tendencia_4h)
        if not r:
            print(f"   Error al obtener datos de 15 min")
            continue

        if r["senal"] != "NEUTRAL ⚪":
            print(f"   🔔 SEÑAL: {r['senal']}")
            print(f"   Precio:     {r['precio']}")
            print(f"   Confianza:  {r['confianza']}")
            print(f"   RSI 15m:    {r['rsi']}")
            print(f"   ADX 15m:    {r['adx_15m']}")
            print(f"   Razones:    {', '.join(r['razones'])}")
        else:
            print(f"   Sin señal (puntos compra: {r['puntos_compra']}, venta: {r['puntos_venta']}, ADX: {r['adx_15m']})")

if __name__ == "__main__":
    print("="*70)
    print("  📊 BOT DE DAY TRADING FOREX INICIADO")
    print("  📈 Pares: EUR/USD | GBP/USD | USD/JPY | AUD/USD | USD/CAD")
    print("  ⏰ Revisión cada 15 minutos")
    print("  🎯 Filtro de tendencia 4H + ADX + 5 indicadores en 15 min")
    print("="*70)

    ejecutar()
    schedule.every(15).minutes.do(ejecutar)

    while True:
        schedule.run_pending()
        time.sleep(1)
