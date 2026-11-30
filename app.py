import os
import json
import time
import threading
import urllib.request
import numpy as np
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_FILE = os.path.join(BASE_DIR, "paper_account.json")
INDEX_HTML_PATH = os.path.join(BASE_DIR, "index.html")

DEFAULT_COINS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "TRXUSDT", "HYPEUSDT", "ZECUSDT",
    "LINKUSDT", "ADAUSDT", "XLMUSDT", "BCHUSDT", "NEARUSDT", "LTCUSDT", "UNIUSDT", "AVAXUSDT",
    "GRAMUSDT", "SUIUSDT", "HBARUSDT", "TAOUSDT", "QNTUSDT", "AAVEUSDT", "ASTERUSDT", "ONDOUSDT",
    "ENAUSDT", "JSTUSDT", "SKYUSDT", "DOTUSDT", "ICPUSDT", "MORPHOUSDT", "WLDUSDT", "ETCUSDT",
    "NIGHTUSDT", "ZROUSDT", "JUPUSDT", "POLUSDT", "ARBUSDT", "RENDERUSDT", "KASUSDT", "MNTUSDT",
    "CROUSDT", "OKBUSDT", "LEOUSDT", "XMRUSDT", "BGBUSDT", "KCSUSDT", "GTUSDT", "CCUSDT", "VVVUSDT", "PIEVERSEUSDT"
]

def load_paper_account():
    if os.path.exists(PAPER_FILE):
        try:
            with open(PAPER_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "balance": 1000.0,
        "open_trades": [],
        "history_trades": []
    }

def save_paper_account(acc):
    try:
        with open(PAPER_FILE, "w") as f:
            json.dump(acc, f, indent=2)
    except Exception as e:
        print(f"Error saving account: {e}")

def fetch_klines(symbol, interval, limit=55):
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode())

def get_ticker_24h(symbol):
    url = f"https://api.binance.com/api/v3/ticker/24hr?symbol={symbol}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode())

def calc_ema(closes, period):
    if len(closes) < period:
        return None
    alpha = 2 / (period + 1)
    ema = [closes[0]]
    for price in closes[1:]:
        ema.append(alpha * price + (1 - alpha) * ema[-1])
    return ema

def calc_rsi(closes, period=14):
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    rsis = []
    if avg_loss == 0:
        rsis.append(100)
    else:
        rs = avg_gain / avg_loss
        rsis.append(100 - (100 / (1 + rs)))
    for i in range(period, len(deltas)):
        gain = gains[i]
        loss = losses[i]
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1)) / period
        if avg_loss == 0:
            rsis.append(100)
        else:
            rs = avg_gain / avg_loss
            rsis.append(100 - (100 / (1 + rs)))
    return rsis[-1]

def analyze_trend(candles):
    closes = [float(c[4]) for c in candles]
    curr_price = closes[-1]
    ema20 = calc_ema(closes, 20)[-1]
    ema50 = calc_ema(closes, 50)[-1]
    rsi = calc_rsi(closes, 14)

    bull_pts = 0
    bear_pts = 0

    if curr_price > ema20 > ema50:
        bull_pts += 2
    elif curr_price < ema20 < ema50:
        bear_pts += 2
    elif curr_price > ema20:
        bull_pts += 0.5
    elif curr_price < ema20:
        bear_pts += 0.5

    slope10 = (curr_price - closes[-10]) / closes[-10] * 100
    if slope10 > 0.4:
        bull_pts += 1
    elif slope10 < -0.4:
        bear_pts += 1

    if rsi > 55:
        bull_pts += 0.5
    elif rsi < 45:
        bear_pts += 0.5

    if bull_pts >= 2.5 and bear_pts <= 0.5:
        return "Uptrend", "bull", rsi
    elif bear_pts >= 2.5 and bull_pts <= 0.5:
        return "Downtrend", "bear", rsi
    else:
        return "Sideways", "sideways", rsi

def evaluate_fib_strategy(k5m, t1h, t15m):
    highs = [float(c[2]) for c in k5m]  # wick top
    lows = [float(c[3]) for c in k5m]   # wick bottom
    closes = [float(c[4]) for c in k5m]
    curr_price = closes[-1]

    search_len = min(45, len(highs))
    sub_highs = highs[-search_len:]
    max_val = max(sub_highs)
    max_rel_idx = len(sub_highs) - 1 - sub_highs[::-1].index(max_val)
    max_idx = len(highs) - search_len + max_rel_idx

    pre_lows = lows[max(0, max_idx - 30):max_idx + 1]
    if not pre_lows:
        return None
    min_val = min(pre_lows)

    swing_high = max_val
    swing_low = min_val
    rng = swing_high - swing_low

    if rng <= 0 or (rng / swing_low) < 0.004:
        return None

    fib50 = swing_high - 0.50 * rng   # Golden Zone Top
    fib618 = swing_high - 0.618 * rng # Golden Zone Bottom

    post_lows = lows[max_idx:]
    lowest_since_high = min(post_lows) if post_lows else curr_price

    touched_gz = lowest_since_high <= fib50
    # Core rule: Close ABOVE entire Golden Zone (>= 0.50)
    closed_above_entire_gz = curr_price >= fib50
    broke_swing_low = lowest_since_high < swing_low

    risk = curr_price - swing_low
    reward = swing_high - curr_price
    rr = reward / risk if risk > 0 else 0
    risk_pct = (risk / curr_price) * 100
    reward_pct = (reward / curr_price) * 100

    match_score = 0
    if t15m == "bull" or t1h == "bull":
        match_score += 25

    status = "INVALID"
    status_text = "Invalid"
    if broke_swing_low:
        status_text = "Broke Swing Low"
    elif not touched_gz:
        status = "PULLBACK_FORMING"
        status_text = "Waiting for Pullback"
        match_score += 15
    elif rr < 1.0:
        status_text = f"Poor R:R ({rr:.2f} < 1.0)"
    elif touched_gz and not closed_above_entire_gz:
        status = "IN_ZONE"
        status_text = "In Golden Zone (Waiting for Close ≥ 0.50)"
        match_score += 55
    elif touched_gz and closed_above_entire_gz:
        match_score += 45
        if rr >= 1.2:
            match_score += 15
        elif rr >= 1.0:
            match_score += 10
        status = "READY"
        status_text = "🚀 READY TO ENTER"

    return {
        "status": status,
        "status_text": status_text,
        "match_score": min(98, match_score),
        "swing_low": swing_low,
        "swing_high": swing_high,
        "fib618": fib618,
        "fib50": fib50,
        "entry": curr_price,
        "stop_loss": swing_low,
        "take_profit": swing_high,
        "rr": rr,
        "risk_pct": risk_pct,
        "reward_pct": reward_pct
    }

def scan_symbol(coin):
    symbol = coin if coin.endswith("USDT") else f"{coin}USDT"
    try:
        ticker = get_ticker_24h(symbol)
        price = float(ticker["lastPrice"])
        change24 = float(ticker["priceChangePercent"])

        k1h = fetch_klines(symbol, "1h", 55)
        k15m = fetch_klines(symbol, "15m", 55)
        k5m = fetch_klines(symbol, "5m", 55)

        t1h, s1h, rsi1h = analyze_trend(k1h)
        t15m, s15m, rsi15m = analyze_trend(k15m)
        t5m, s5m, rsi5m = analyze_trend(k5m)

        fib = evaluate_fib_strategy(k5m, s1h, s15m)

        return {
            "symbol": symbol,
            "clean": symbol.replace("USDT", ""),
            "price": price,
            "change24": change24,
            "t1h": t1h, "s1h": s1h, "rsi1h": round(rsi1h, 1),
            "t15m": t15m, "s15m": s15m, "rsi15m": round(rsi15m, 1),
            "t5m": t5m, "s5m": s5m, "rsi5m": round(rsi5m, 1),
            "fib": fib
        }
    except Exception as e:
        return {"symbol": symbol, "error": str(e)}

def execute_scan_cycle():
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    time_str = datetime.now().strftime("%H:%M:%S")
    print(f"\n[SERVER SCANNER {now_str}] Running 5-minute automated trading cycle...")

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(scan_symbol, DEFAULT_COINS))

    valid = [r for r in results if "error" not in r and r.get("fib")]
    account = load_paper_account()

    remaining_open = []
    for trade in account["open_trades"]:
        c_data = next((r for r in valid if r["symbol"] == trade["symbol"]), None)
        if not c_data:
            remaining_open.append(trade)
            continue

        curr_p = c_data["price"]
        if curr_p <= trade["stop_loss"]:
            pnl_usd = -trade["risk_usd"]
            account["balance"] += (trade["position_size_usd"] + pnl_usd)
            account["history_trades"].insert(0, {
                "symbol": trade["symbol"],
                "entry_time": trade["entry_time"],
                "exit_time": time_str,
                "entry_price": trade["entry_price"],
                "exit_price": trade["stop_loss"],
                "exit_reason": "Stop Loss 🛑",
                "pnl_usd": round(pnl_usd, 2),
                "rr": trade["rr"]
            })
            print(f"🛑 [STOP LOSS] {trade['symbol']} hit SL. PnL: -${trade['risk_usd']:.2f}")
        elif curr_p >= trade["take_profit"]:
            pnl_usd = trade["risk_usd"] * trade["rr"]
            account["balance"] += (trade["position_size_usd"] + pnl_usd)
            account["history_trades"].insert(0, {
                "symbol": trade["symbol"],
                "entry_time": trade["entry_time"],
                "exit_time": time_str,
                "entry_price": trade["entry_price"],
                "exit_price": trade["take_profit"],
                "exit_reason": "Take Profit 🏆",
                "pnl_usd": round(pnl_usd, 2),
                "rr": trade["rr"]
            })
            print(f"🏆 [TAKE PROFIT] {trade['symbol']} hit TP! PnL: +${pnl_usd:.2f}")
        else:
            remaining_open.append(trade)

    account["open_trades"] = remaining_open

    # Check for new ready setups
    ready_setups = [r for r in valid if r["fib"]["status"] == "READY"]
    for r in ready_setups:
        if len(account["open_trades"]) >= 5:
            break
        already_open = any(t["symbol"] == r["symbol"] for t in account["open_trades"])
        if not already_open:
            f = r["fib"]
            risk_usd = account["balance"] * 0.01
            sl_pct = (f["entry"] - f["stop_loss"]) / f["entry"]
            if sl_pct > 0:
                pos_size = risk_usd / sl_pct
                account["open_trades"].append({
                    "symbol": r["symbol"],
                    "entry_time": time_str,
                    "entry_price": f["entry"],
                    "stop_loss": f["stop_loss"],
                    "take_profit": f["take_profit"],
                    "position_size_usd": round(pos_size, 2),
                    "rr": round(f["rr"], 2),
                    "risk_usd": round(risk_usd, 2)
                })
                print(f"🚀 [AUTO-BUY] {r['clean']} | Risk: ${risk_usd:.2f} | Pos: ${pos_size:.2f}")

    save_paper_account(account)
    print(f"[SERVER] Cycle complete. Balance: ${account['balance']:,.2f}")

def background_daemon():
    print("🤖 24/7 Server Daemon Started.")
    while True:
        try:
            execute_scan_cycle()
        except Exception as e:
            print(f"Daemon error: {e}")
        time.sleep(300) # 5 minutes

# Start background trading thread on server startup
daemon_thread = threading.Thread(target=background_daemon, daemon=True)
daemon_thread.start()

# Load Dashboard HTML
html_content = ""
if os.path.exists(INDEX_HTML_PATH):
    with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
        html_content = f.read()
else:
    html_content = "<h2>index.html not found</h2>"

# Gradio Free App
with gr.Blocks(title="24/7 Crypto Fibonacci Auto-Trader", css="footer {display: none !important;} .gradio-container {padding: 0 !important; max-width: 100% !important; background-color: #090c13 !important;}") as demo:
    gr.HTML(html_content)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
