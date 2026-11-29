"""Хмарний запуск агента: Yahoo Finance -> signal_agent -> Telegram. Ордерів не надсилає.

Змінні середовища: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID (обов'язково для відправки),
MIN_GRADE (B|A|A+, за замовчуванням A), COOLDOWN_HOURS (за замовчуванням 4).
Аргументи: --dry-run (лише друк), --test (тестове повідомлення в Telegram).
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import pandas as pd
import signal_core as sc
from signal_agent import analyze_symbol, fmt

ROOT = Path(__file__).parent
ORDER = {"B": 1, "A": 2, "A+": 3}
CLOSED_AFTER_SEC = 3 * 3600  # ринок закритий, якщо остання M15 свічка старша за 3 год


def fetch(ticker: str, interval: str, period: str):
    import yfinance as yf
    for attempt in range(3):
        try:
            df = yf.download(ticker, interval=interval, period=period, auto_adjust=False,
                             progress=False, threads=False)
            if df is not None and not df.empty:
                return df
        except Exception as e:  # мережа/ліміти Yahoo
            print(f"  retry {ticker} {interval}: {e}")
        time.sleep(2 * (attempt + 1))
    return None


def to_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Yahoo-DataFrame -> формат signal_core (time=epoch сек, open/high/low/close)."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy(); df.columns = df.columns.get_level_values(0)
    idx = df.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    t = (idx - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    out = pd.DataFrame({"time": t.astype("int64"), "open": df["Open"].to_numpy(float),
                        "high": df["High"].to_numpy(float), "low": df["Low"].to_numpy(float),
                        "close": df["Close"].to_numpy(float)})
    return out.dropna().drop_duplicates("time").sort_values("time").reset_index(drop=True)


def resample_h4(h1: pd.DataFrame) -> pd.DataFrame:
    x = h1.copy(); x.index = pd.to_datetime(x["time"], unit="s", utc=True)
    r = x.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    r["time"] = (r.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    return r.reset_index(drop=True)[["time", "open", "high", "low", "close"]].astype({"time": "int64"})


def get_frames(ticker: str):
    m15 = fetch(ticker, "15m", "30d"); h1 = fetch(ticker, "1h", "60d"); d1 = fetch(ticker, "1d", "1y")
    if m15 is None or h1 is None or d1 is None:
        return None
    h1f = to_frame(h1)
    return {"M15": to_frame(m15), "H1": h1f, "H4": resample_h4(h1f), "D1": to_frame(d1)}


def message(r: dict, ticker: str) -> str:
    icon = "🟢" if r["signal"] == "LONG" else "🔴"
    tp = "  /  ".join(fmt(x) for x in r["tps"])
    return (f"{icon} {r['signal']} {r['grade']} — {r['symbol']}\n"
            f"Entry: {fmt(r['entry'])}\nSL: {fmt(r['sl'])}\nTP1 / TP2: {tp}\n"
            f"Score: {r['score']} | {r['reason']}\n"
            f"⚠️ Ціни Yahoo ({ticker}) можуть відрізнятися від брокера — звір з графіком, спред, новини, ризик ≤1%.")


def send_telegram(text: str) -> bool:
    import requests
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID не задані — пропускаю відправку"); return False
    resp = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                         data={"chat_id": chat, "text": text}, timeout=20)
    print("telegram:", resp.status_code)
    return resp.ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        send_telegram("✅ Signal agent підключено. Сигнали A/A+ приходитимуть сюди."); return 0

    min_grade = os.environ.get("MIN_GRADE", "A")
    cooldown = float(os.environ.get("COOLDOWN_HOURS", "4")) * 3600
    symbols = json.loads((ROOT / "symbols.json").read_text(encoding="utf-8"))
    state_path = ROOT / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    now = time.time()
    for name, cfg in symbols.items():
        frames = get_frames(cfg["ticker"])
        if not frames:
            print(f"{name}: немає даних"); continue
        latest = int(frames["M15"]["time"].iloc[-1])
        if now - latest > CLOSED_AFTER_SEC:
            print(f"{name}: ринок закритий (остання свічка {(now - latest) / 3600:.1f} год тому)"); continue
        r = analyze_symbol(name, cfg["category"], frames, latest, sc.RR_DEFAULT)
        print(f"{name}: {r['signal']} {r.get('grade', '')} | {r.get('reason', '')}")
        if r["signal"] not in ("LONG", "SHORT") or ORDER[r["grade"]] < ORDER[min_grade]:
            continue
        key = f"{name}|{r['signal']}"
        if now - state.get(key, 0) < cooldown:
            continue
        text = message(r, cfg["ticker"])
        if a.dry_run:
            print(text)
        elif send_telegram(text):
            state[key] = now
    if not a.dry_run:
        state_path.write_text(json.dumps(state, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
