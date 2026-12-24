"""Хмарний запуск агента: Yahoo Finance -> signal_agent -> Telegram. Ордерів не надсилає.

Змінні середовища: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID (обов'язково для відправки),
MIN_GRADE (B|A|A+, за замовчуванням A), COOLDOWN_HOURS (4), ENTRY_MODE (market|retest|fib50, market),
VOL_MIN (поріг ATR відносно медіани, 0 = вимкнено), EXT_MAX (1.5; 0 = вимкнено), TP_MODE (liq | liqF | struct | fixed12).
Аргументи: --dry-run (лише друк), --test (тестове повідомлення в Telegram).
"""
from __future__ import annotations
import argparse, json, os, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import signal_core as sc
import tracker
import cot
import macro
import gotobi
import strategy2
import strategies_ext as sx
from signal_agent import analyze_symbol, fmt

ROOT = Path(__file__).parent
ORDER = {"B": 1, "A": 2, "A+": 3}
CLOSED_AFTER_SEC = 3 * 3600  # ринок закритий, якщо остання M15 свічка старша за 3 год
CAL_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
NEWS_BEFORE, NEWS_AFTER = 30 * 60, 15 * 60   # не торгувати за 30 хв до і 15 хв після важливої новини
LOG_KEEP = 300
STRAT_NAME = {"S2": strategy2.NAME, **sx.NAMES}
EXTRA_COOLDOWN_H = {"S2": 8, "S3": 4, "S4": 8, "S5": 4}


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
    if "Volume" in df.columns:
        out["volume"] = df["Volume"].fillna(0).to_numpy(float)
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


def update_log(log: list, name: str, m15: pd.DataFrame, dry: bool) -> None:
    """Перевіряє відкриті сигнали по символу на нових M15-свічках; при завершенні — запис і повідомлення."""
    for x in log:
        if x.get("symbol") != name or "R" in x or x.get("order") == "LIMIT":
            continue
        bar_t = x.get("bar_t") or (int(x["t"]) // 900) * 900
        sub = m15[m15["time"] >= bar_t]
        bars = list(zip(sub["time"].astype(int), sub["high"], sub["low"], sub["close"]))
        res = tracker.resolve(x, bars)
        if not res:
            continue
        x.update(res); x["done_t"] = int(time.time())
        st = tracker.stats(log, x.get('strat', 'S1'))
        icon = "✅" if res["R"] > 0 else "❌"
        tag = f"[{x['strat']} експеримент] " if x.get("strat", "S1") != "S1" else ""
        text = (f"{icon} {tag}{name} {x['side']} {x.get('grade', '')}: {res['res']} ({res['R']:+.2f}R)\n"
                f"Зведено{' ' + x['strat'] if tag else ''}: {st['n']} угод, win {st['win']}%, середній R {st['avgR']:+.2f}, сума {st['sumR']:+.2f}R, "
                f"відкритих {st['open']}\n(без спреду/комісії; беззбиток після TP1 враховано)")
        print("  результат:", text.replace("\n", " | "))
        if not dry:
            send_telegram(text)


def load_calendar():
    """Важливі (High impact) події тижня: [(unix_ts, 'USD', 'CPI y/y'), ...] або None, якщо не вдалося."""
    import requests
    try:
        r = requests.get(CAL_URL, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        out = []
        for e in r.json():
            if str(e.get("impact", "")).lower() != "high":
                continue
            try:
                out.append((datetime.fromisoformat(e["date"]).timestamp(),
                            str(e.get("country", "")).upper(), str(e.get("title", ""))))
            except Exception:
                continue
        return out
    except Exception as ex:
        print("календар новин недоступний:", ex)
        return None


def news_status(calendar, currencies, now, horizon=2 * 3600):
    """('block', назва) якщо зараз вікно новини; ('soon', назва, хв) якщо новина в межах horizon; (None,)."""
    if not calendar:
        return (None,)
    for ts, cur, title in sorted(calendar):
        if cur not in currencies:
            continue
        if ts - NEWS_BEFORE <= now <= ts + NEWS_AFTER:
            return ("block", title)
    for ts, cur, title in sorted(calendar):
        if cur in currencies and now < ts <= now + horizon:
            return ("soon", title, int((ts - now) / 60))
    return (None,)


def message(r: dict, ticker: str, news=(None,), calendar_ok=True, cot_line=None, macro_line=None) -> str:
    icon = "🟢" if r["signal"] == "LONG" else "🔴"
    risk = r["risk"]
    rr1, rr2 = r["rr"]
    order = ("Лімітний ордер, діє ~2 год; скасуй, якщо ціна дійде до TP1 без входу"
             if r.get("order") == "LIMIT" else "Вхід за ринком (закриття M15)")
    lab = r.get("tp_labels") or [None, None]
    single = bool(r.get("single"))
    t1 = f"TP1: {fmt(r['tps'][0])}  (+{rr1:.1f}R" + (f", {lab[0]})" if lab[0] else ")")
    t1 += " — закрити всю позицію (єдина ціль)" if single else " — закрити 50% і SL у беззбиток"
    head = f"🧪 {r['grade']} експериментальна ({STRAT_NAME.get(r['grade'], '')}) " if r.get("grade") in STRAT_NAME else ""
    lines = [f"{head}{icon} {r['signal']} {r['grade']} — {r['symbol']}",
             f"Entry: {fmt(r['entry'])}  ({order})",
             f"SL: {fmt(r['sl'])}  (ризик {fmt(risk)})", t1]
    if not single:
        lines.append(f"TP2: {fmt(r['tps'][1])}  (+{rr2:.1f}R" + (f", {lab[1]})" if lab[1] else ")") + " — решта")
    if r.get("grade") in STRAT_NAME:
        lines += [f"{r['reason']}",
                  "Бектест цієї стратегії: ≈0R після витрат (переваги не доведено) — ризик ≤0.5%."]
    else:
        lines += [f"Score: {r['score']} | {r['reason']}",
                  f"Розтягнутість: {r['ext_atr']:.1f} ATR(H1) від SMA20 | позиція в діапазоні H4: {r['range_pos'] * 100:.0f}%"]
    if news and news[0] == "soon":
        lines.append(f"⚠️ Важлива новина через {news[2]} хв: {news[1]} — угоду краще не тримати через неї.")
    if macro_line:
        lines.append(macro_line)
    if cot_line:
        lines.append(cot_line)
    if not calendar_ok:
        lines.append("⚠️ Календар новин недоступний — перевір новини вручну.")
    lines.append(f"Ціни Yahoo ({ticker}) відрізняються від брокера — звір з графіком, спред, ризик ≤1%.")
    return "\n".join(lines)


def send_telegram(text: str) -> bool:
    import requests
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID не задані — пропускаю відправку"); return False
    resp = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                         data={"chat_id": chat, "text": text}, timeout=20)
    print("telegram:", resp.status_code)
    return resp.ok


COT_CACHE = ROOT / "cot_cache.json"


def cot_line_for(cache, name, side):
    try:
        return cot.signal_line(cache, name, side)
    except Exception as ex:
        print("COT рядок недоступний:", ex)
        return None


def run_cot(dry: bool, force: bool) -> int:
    """Оновлює кеш COT і шле огляд у Telegram, якщо вийшов новий звіт (або --force). Нічого не ламає при помилці."""
    old = cot.load_cache(COT_CACHE)
    try:
        new = cot.build_cache()
    except Exception as ex:
        print("COT: збій оновлення:", ex); return 0
    if not new.get("contracts"):
        print("COT: CFTC не віддав даних — кеш не змінено"); return 0
    text = cot.digest(new)
    print(text)
    fresh = new["report_date"] != old.get("report_date")
    if dry:
        return 0
    cot.save_cache(COT_CACHE, new)
    if fresh or force:
        send_telegram(text)
    else:
        print(f"COT: звіт {new['report_date']} уже був — огляд не повторюю (--force щоб надіслати)")
    return 0


MACRO_CACHE = ROOT / "macro_cache.json"


def macro_line_for(cache, name, side, category):
    try:
        line = macro.signal_line(cache, name, side, category)
        if name == "USDJPY":
            note = gotobi.signal_note()
            if note:
                line = f"{line}\n{note}" if line else note
        return line
    except Exception as ex:
        print("макро-рядок недоступний:", ex)
        return None


GOTOBI_LOG = ROOT / "gotobi_log.json"


def run_gotobi(dry: bool, force: bool) -> int:
    """Паперовий форвард-тест Готобі: дописує нові дні в журнал і шле підсумок. Збій не ламає агента."""
    try:
        log, text, new = gotobi.run(GOTOBI_LOG, force=force)
    except Exception as ex:
        print("gotobi: збій:", ex); return 0
    if not text:
        print("gotobi: нових днів Готобі немає"); return 0
    print(text)
    if dry:
        return 0
    gotobi.save_log(GOTOBI_LOG, log)
    send_telegram(text)
    return 0


def run_macro(dry: bool, force: bool) -> int:
    """Оновлює макро-кеш і шле ранковий огляд. При збої даних нічого не ламає."""
    try:
        new = macro.build_cache()
    except Exception as ex:
        print("макро: збій оновлення:", ex); return 0
    if not new:
        print("макро: даних немає — кеш не змінено"); return 0
    try:
        extra = gotobi.digest_note()
    except Exception as ex:
        print("gotobi: нагадування недоступне:", ex); extra = None
    text = macro.digest(new, extra=extra)
    print(text)
    if dry:
        return 0
    macro.save_cache(MACRO_CACHE, new)
    send_telegram(text)
    return 0


def run_extra(name, cfg, frames, latest, now, calendar, state, log, dry, enabled, cot_cache=None, macro_cache=None):
    """Додаткові стратегії S2–S5 (окремі cooldown-ключі, журнал і статистика, мітка «експериментальна»)."""
    ctx = None
    for strat in enabled:
        try:
            if strat == "S2":
                r = strategy2.analyze_s2(name, cfg["category"], frames, latest)
                if r["signal"] not in ("LONG", "SHORT"):
                    print(f"{name} [S2]: {r['signal']} | {r.get('reason', '')}"); continue
                atr_ref = r["atr_h1"]; lo, hi = 0.5, 3.0; hold = 192; rr = strategy2.RR
            else:
                if ctx is None:
                    ctx = sx.Ctx(frames)
                if strat == "S4" and not ctx.has_vol:
                    continue
                i = sc.completed_count(ctx.s15, "M15", now) - 1
                i1, i4 = ctx.map_tf(now)
                if i < 80 or i1 < 60 or i4 < 60:
                    continue
                sg = sx.signal(strat, ctx, i, i1, i4)
                if not sg:
                    print(f"{name} [{strat}]: немає сетапу"); continue
                if cfg.get("session") and not sc.in_session(float(now)):
                    print(f"{name} [{strat}]: поза сесією"); continue
                r = {"symbol": name, "signal": sg["side"], "grade": strat, "entry": sg["entry"], "sl": sg["sl"],
                     "risk": sg["risk"], "reason": sg["reason"]}
                atr_ref = sg["atr15"]; lo, hi = 0.5, 4.5; hold = 96; rr = sx.RR[strat]
            print(f"{name} [{strat}]: {r['signal']} | {r.get('reason', '')}")
            key = f"{strat}|{name}|{r['signal']}"
            if now - state.get(key, 0) < EXTRA_COOLDOWN_H[strat] * 3600:
                continue
            d = 1 if r["signal"] == "LONG" else -1
            entry = float(frames["M15"]["close"].iloc[-1])             # ринковий вхід за останньою ціною
            risk = (entry - r["sl"]) * d
            if risk <= 0 or risk < lo * atr_ref or risk > hi * atr_ref:
                print(f"  {name} [{strat}]: ціна вже пішла — ризик поза межами"); continue
            r.update(entry=entry, risk=risk, tps=[entry + d * rr * risk] * 2, rr=[rr, rr], tp_labels=[f"{rr:g}R лімітом", None],
                     single=True, order="MARKET", score=0, ext_atr=0.0, range_pos=0.0)
            news = news_status(calendar, set(cfg.get("currencies", ["USD"])), now)
            if news[0] == "block":
                print(f"  {name} [{strat}]: пропущено — вікно новини ({news[1]})"); continue
            text = message(r, cfg["ticker"], news, calendar_ok=calendar is not None,
                           cot_line=cot_line_for(cot_cache, name, r["signal"]),
                           macro_line=macro_line_for(macro_cache, name, r["signal"], cfg.get("category")))
            if dry:
                print(text)
            elif send_telegram(text):
                state[key] = now
                log.append({"t": int(now), "strat": strat, "symbol": name, "side": r["signal"], "grade": strat, "order": "MARKET",
                            "bar_t": latest, "score": 0, "ext": 0, "pos": 0, "entry": round(entry, 5), "sl": round(r["sl"], 5),
                            "tp1": round(r["tps"][0], 5), "tp2": None, "single": True, "hold": hold})
                del log[:-LOG_KEEP]
        except Exception as ex:
            print(f"  {name} [{strat}] помилка: {ex}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--cot", action="store_true", help="оновити COT (CFTC) і надіслати огляд")
    ap.add_argument("--gotobi", action="store_true", help="паперовий тест Готобі: оновити журнал і надіслати підсумок")
    ap.add_argument("--macro", action="store_true", help="оновити макро-кеш і надіслати ранковий огляд")
    ap.add_argument("--force", action="store_true", help="з --cot: надіслати огляд, навіть якщо звіт уже був")
    a = ap.parse_args()
    if a.test:
        send_telegram("✅ Signal agent підключено. Сигнали A/A+ приходитимуть сюди."); return 0
    if a.cot:
        return run_cot(a.dry_run, a.force)
    if a.macro:
        return run_macro(a.dry_run, a.force)
    if a.gotobi:
        return run_gotobi(a.dry_run, a.force)
    cot_cache = cot.load_cache(COT_CACHE)
    macro_cache = macro.load_cache(MACRO_CACHE)

    min_grade = os.environ.get("MIN_GRADE", "A")
    cooldown = float(os.environ.get("COOLDOWN_HOURS", "4")) * 3600
    symbols = json.loads((ROOT / "symbols.json").read_text(encoding="utf-8"))
    state_path = ROOT / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    now = time.time()
    calendar = load_calendar()
    entry_mode = os.environ.get("ENTRY_MODE", "market")      # market | retest | fib50 (market краще за бектестом)
    vol_min = float(os.environ.get("VOL_MIN", "0"))          # 0 = вимкнено
    tp_mode = os.environ.get("TP_MODE", "liq")                # liq (зони ліквідності, строго) | liqF | struct | fixed12
    ext_max = float(os.environ.get("EXT_MAX", "1.5"))        # макс. розтягнутість від SMA20 H1 в ATR; 0 = вимкнено
    log = state.setdefault("_log", [])
    enabled = [x.strip() for x in os.environ.get("EXTRA_STRATS", "S2,S3,S4,S5").split(",") if x.strip() in STRAT_NAME]
    for name, cfg in symbols.items():
        frames = get_frames(cfg["ticker"])
        if not frames:
            print(f"{name}: немає даних"); continue
        update_log(log, name, frames["M15"], a.dry_run)
        latest = int(frames["M15"]["time"].iloc[-1])
        if now - latest > CLOSED_AFTER_SEC:
            print(f"{name}: ринок закритий (остання свічка {(now - latest) / 3600:.1f} год тому)"); continue
        if enabled:
            run_extra(name, cfg, frames, latest, now, calendar, state, log, a.dry_run, enabled, cot_cache, macro_cache)
        opts = {"entry_mode": entry_mode, "tp_mode": tp_mode, "vol_min": vol_min, "ext_max": ext_max,
                "session": bool(cfg.get("session", False))}
        r = analyze_symbol(name, cfg["category"], frames, latest, sc.RR_DEFAULT, opts)
        print(f"{name}: {r['signal']} {r.get('grade', '')} | {r.get('reason', '')}")
        if r["signal"] not in ("LONG", "SHORT") or ORDER[r["grade"]] < ORDER[min_grade]:
            continue
        key = f"{name}|{r['signal']}"
        if now - state.get(key, 0) < cooldown:
            continue
        news = news_status(calendar, set(cfg.get("currencies", ["USD"])), now)
        if news[0] == "block":
            print(f"  {name}: сигнал пропущено — вікно важливої новини ({news[1]})"); continue
        text = message(r, cfg["ticker"], news, calendar_ok=calendar is not None,
                       cot_line=cot_line_for(cot_cache, name, r["signal"]),
                       macro_line=macro_line_for(macro_cache, name, r["signal"], cfg.get("category")))
        if a.dry_run:
            print(text)
        elif send_telegram(text):
            state[key] = now
            log.append({"t": int(now), "symbol": name, "side": r["signal"], "grade": r["grade"],
                        "order": r.get("order"), "bar_t": latest, "score": r["score"],
                        "ext": round(float(r["ext_atr"]), 2), "pos": round(float(r["range_pos"]), 2),
                        "entry": round(r["entry"], 5), "sl": round(r["sl"], 5),
                        "tp1": round(r["tps"][0], 5),
                        "tp2": None if r.get("single") else round(r["tps"][1], 5), "single": bool(r.get("single"))})
            del log[:-LOG_KEEP]
    if not a.dry_run:
        state_path.write_text(json.dumps(state, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
