"""Агент сигналів: сканує CSV (D1/H4/H1/M15) і видає LONG/SHORT з Entry / SL / TP.

READ-ONLY: не підключається до MT5 і не відправляє ордери. Це інструмент підбору кандидатів,
а не гарантія прибутку — перед входом перевір графік, спред, новини і ризик.

Приклади:
  python signal_agent.py                              # топ-кандидати по FOREX,METALS,CRYPTO,INDICES,ENERGY
  python signal_agent.py --symbol XAUUSD --category METALS   # детальний розбір одного інструмента
  python signal_agent.py --min-grade B --top 20
"""
from __future__ import annotations
import argparse, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import signal_core as sc

LBL = {1: "BULLISH", -1: "BEARISH", 0: "—"}
DEFAULT_CATS = "FOREX,METALS,CRYPTO,INDICES,ENERGY"
STALE_SYMBOL_SEC = 86400  # символ, чия остання M15 свічка старша за категорію на >1 день, пропускається


def fmt(x: float) -> str:
    a = abs(x)
    return f"{x:.5f}" if a < 10 else f"{x:.3f}" if a < 1000 else f"{x:.2f}"


def ts(t: int) -> str:
    return datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


DEFAULT_OPTS = {"entry_mode": "market", "tp_mode": "liq", "session": False, "vol_min": 0.0, "ext_max": 0.0,
                "to_utc": lambda t: t}


def analyze_symbol(sym, cat, frames, t_ref, rr, opts=None):
    """frames: {'D1','H4','H1','M15'} -> DataFrame. Повертає dict з рішенням.
    opts: entry_mode (market|retest|fib50), tp_mode (struct|fixed), session (bool), vol_min, to_utc(t)."""
    o = {**DEFAULT_OPTS, **(opts or {})}
    S = {tf: sc.build_state(df) for tf, df in frames.items()}
    idx = {}
    for tf, st in S.items():
        n = len(st.t) if t_ref is None else sc.completed_count(st, tf, t_ref)
        if n < 60:
            return {"symbol": sym, "category": cat, "signal": "NO DATA", "reason": f"{tf}: <60 закритих свічок"}
        idx[tf] = n - 1
    s15, i15 = S["M15"], idx["M15"]
    price = float(s15.c[i15])
    row = {"symbol": sym, "category": cat, "price": price, "time": ts(s15.t[i15]),
           "bias": {tf: LBL[int(S[tf].bias[idx[tf]])] for tf in S},
           "ma": {tf: LBL[int(S[tf].ma[idx[tf]])] for tf in S}}

    # Напрямок: H4 bias (строго, як у рушії); без нього — NO TRADE
    d = int(S["H4"].bias[idx["H4"]])
    if d == 0:
        row.update(signal="NO TRADE", grade="-", score=0, reason="H4 без підтвердженого напрямку (структура ≠ MA)")
        return row
    h1_ok = int(S["H1"].bias[idx["H1"]]) == d
    h1_ma = int(S["H1"].ma[idx["H1"]]) == d
    d1_ok = int(S["D1"].ma[idx["D1"]]) == d
    m15_ma = int(s15.ma[i15]) == d
    # свіжий BOS: подія на останній або передостанній закритій M15 свічці
    fresh = any(s15.bos[i] == d and s15.bos[i - 1] != d for i in (i15, i15 - 1))
    opposite = int(s15.bos[i15]) == -d

    score = 30 + (25 if h1_ok else 10 if h1_ma else 0) + (15 if d1_ok else 0) \
        + (10 if m15_ma else 0) + (15 if fresh else 0) + (5 if not opposite else 0)
    row["score"] = score
    side = "LONG" if d > 0 else "SHORT"

    if not (h1_ok or h1_ma):
        row.update(signal="NO TRADE", grade="-", reason="H1 не підтверджує напрямок H4")
        return row
    if opposite:
        row.update(signal="NO TRADE", grade="-", reason="M15 BOS проти напрямку H4")
        return row
    if not fresh:
        lvl = s15.last_hi[i15] if d > 0 else s15.last_lo[i15]
        row.update(signal=f"WAIT {side}", grade="-",
                   reason=f"напрямок {LBL[d]} узгоджений, чекаємо M15 BOS: закриття "
                          f"{'вище' if d > 0 else 'нижче'} {fmt(float(lvl))}" if np.isfinite(lvl) else "чекаємо M15 BOS",
                   trigger_level=float(lvl) if np.isfinite(lvl) else None)
        return row

    ev = i15 if (s15.bos[i15] == d and s15.bos[i15 - 1] != d) else i15 - 1
    if o["session"] and cat in sc.SESSION_CATEGORIES and not sc.in_session(o["to_utc"](float(s15.t[i15]) + 900)):
        row.update(signal="NO TRADE", grade="-", reason="поза сесією Лондон/Нью-Йорк (07–20 UTC)")
        return row
    if o["vol_min"] and not (np.isfinite(s15.atr_rel[i15]) and s15.atr_rel[i15] >= o["vol_min"]):
        row.update(signal="NO TRADE", grade="-", reason="низька волатильність (ATR M15 нижче порогу)")
        return row

    # розтягнутість: на скільки ATR(H1) ціна відійшла від SMA20(H1) у бік сигналу; позиція в діапазоні H4
    h1s, h4s_ = S["H1"], S["H4"]
    sma20 = float(h1s.c[max(0, idx["H1"] - 19):idx["H1"] + 1].mean()); atr1 = float(h1s.atr[idx["H1"]])
    ext = (price - sma20) * d / atr1 if np.isfinite(atr1) and atr1 > 0 else float("nan")
    r_hi = float(h4s_.h[max(0, idx["H4"] - 59):idx["H4"] + 1].max()); r_lo = float(h4s_.l[max(0, idx["H4"] - 59):idx["H4"] + 1].min())
    range_pos = (price - r_lo) / (r_hi - r_lo) if r_hi > r_lo else float("nan")
    if o["ext_max"] and np.isfinite(ext) and ext > o["ext_max"]:
        row.update(signal="NO TRADE", grade="-", ext_atr=ext, range_pos=range_pos,
                   reason=f"ціна розтягнута: {ext:.1f} ATR(H1) від SMA20 (ліміт {o['ext_max']}) — вхід був би запізнілий")
        return row

    L = sc.pullback_entry(o["entry_mode"], d, s15, ev, i15)
    limit = L is not None and ((L < price) if d > 0 else (L > price))
    entry = L if limit else price
    lv = sc.trade_levels(d, entry, s15, ev, rr=rr)
    if lv is None:
        row.update(signal="NO TRADE", grade="-", reason="ризик (SL) поза допустимим діапазоном 1–3 ATR(M15)")
        return row
    if o["tp_mode"] in ("liq", "liqF"):
        levels = sc.liquidity_levels(d, entry, S["H1"], idx["H1"], S["H4"], idx["H4"], S["D1"], idx["D1"])
        tg = sc.liquidity_targets(d, entry, lv["risk"], float(S["H1"].atr[idx["H1"]]), levels,
                                  strict=(o["tp_mode"] == "liq"))
        if tg is None:
            row.update(signal="NO TRADE", grade="-", ext_atr=ext, range_pos=range_pos,
                       reason="мало простору: найближча зона ліквідності ближче 1R (або її немає) — вхід під самою ціллю")
            return row
        sc.set_liq_targets(lv, tg)
    elif o["tp_mode"] == "struct":
        R1, R2 = sc.structural_targets(d, entry, lv["risk"], S["H1"], idx["H1"], S["H4"], idx["H4"])
        sc.set_targets(lv, d, R1, R2)
    elif o["tp_mode"] == "fixed12":      # вищий вінрейт, менший R на угоду: TP1 = 1R, TP2 = 2R
        sc.set_targets(lv, d, 1.0, 2.0)
    if limit:
        ran = float(s15.h[ev:i15 + 1].max()) >= lv["tps"][0] if d > 0 else float(s15.l[ev:i15 + 1].min()) <= lv["tps"][0]
        if ran:
            row.update(signal="NO TRADE", grade="-", reason="рух до TP1 уже відбувся без відкату")
            return row
    grade = "A+" if (h1_ok and d1_ok) else "A" if h1_ok else "B"
    row.update(signal=side, grade=grade, entry=lv["entry"], sl=lv["sl"], tps=lv["tps"],
               risk=lv["risk"], atr_m15=lv["atr"], rr=lv["rr"], tp_labels=lv.get("tp_labels"), single=lv.get("single", False), ext_atr=ext, range_pos=range_pos, order="LIMIT" if limit else "MARKET",
               valid_bars=sc.LIMIT_VALID_BARS if limit else 0,
               reason=("H4+H1" if h1_ok else "H4 + H1(MA)") + (" + D1" if d1_ok else "") + " + свіжий M15 BOS")
    return row


def scan(data_dir, cats, rr, only_symbol=None):
    out = []
    for cat in cats:
        data = {tf: sc.load_category(data_dir, cat, tf) for tf in ("D1", "H4", "H1", "M15")}
        if not data["M15"]:
            continue
        latest = max(int(df.time.iloc[-1]) for df in data["M15"].values())
        # дані старі (вихідні/давно знято) → вважаємо всі свічки закритими; інакше остання (формується) ігнорується
        stale_data = (time.time() - latest) > 6 * 3600
        t_ref = None if stale_data else latest
        for sym, m15 in data["M15"].items():
            if only_symbol and sym != only_symbol.upper():
                continue
            if not all(sym in data[tf] for tf in ("D1", "H4", "H1")):
                continue
            if latest - int(m15.time.iloc[-1]) > STALE_SYMBOL_SEC:
                continue
            frames = {tf: data[tf][sym] for tf in ("D1", "H4", "H1", "M15")}
            r = analyze_symbol(sym, cat, frames, t_ref, rr,
                               {"session": True, "ext_max": 1.5, "to_utc": sc.server_to_utc})  # CSV з MT5: час сервера -> UTC
            r["data_end"] = ts(latest)
            r["stale_data"] = stale_data
            out.append(r)
    return out


def line(r):
    if r["signal"] in ("LONG", "SHORT"):
        tp = " / ".join(fmt(x) for x in r["tps"])
        return (f"| **{r['signal']}** {r['grade']} {r.get('order', '')} | {r['symbol']} ({r['category']}) | {fmt(r['entry'])} | {fmt(r['sl'])} | "
                f"{tp} | {r['score']} | {r['reason']} |")
    return f"| {r['signal']} | {r['symbol']} ({r['category']}) | — | — | — | {r.get('score', 0)} | {r.get('reason', '')} |"


def main():
    ap = argparse.ArgumentParser(description="Read-only агент сигналів (D1/H4/H1/M15)")
    ap.add_argument("--data-dir", default="market_data_full")
    ap.add_argument("--category", default=None, help="одна категорія (для --symbol)")
    ap.add_argument("--categories", default=DEFAULT_CATS)
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--min-grade", default="B", choices=["B", "A", "A+"])
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--tp1", type=float, default=sc.RR_DEFAULT[0])
    ap.add_argument("--tp2", type=float, default=sc.RR_DEFAULT[1])
    ap.add_argument("--output-dir", default="reports")
    a = ap.parse_args()
    rr = (a.tp1, a.tp2)
    cats = [a.category.upper()] if a.category else a.categories.split(",")
    rows = scan(a.data_dir, cats, rr, a.symbol)
    if not rows:
        print("Немає даних для аналізу (перевір --data-dir/--category/--symbol)."); return 1

    order = {"B": 1, "A": 2, "A+": 3}
    sig = [r for r in rows if r["signal"] in ("LONG", "SHORT") and order[r["grade"]] >= order[a.min_grade]]
    sig.sort(key=lambda r: (-order[r["grade"]], -r["score"]))
    wait = sorted([r for r in rows if r["signal"].startswith("WAIT")], key=lambda r: -r["score"])
    data_end, stale = rows[0]["data_end"], rows[0]["stale_data"]

    L = [f"# SIGNAL AGENT — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
         f"- Проаналізовано інструментів: {len(rows)}; останні дані: {data_end} (час сервера MT5)"]
    if stale:
        L.append("- ⚠️ ДАНІ НЕ СВІЖІ (старші за 6 год) — ціни/сигнали можуть бути неактуальні. Онови CSV через market_scanner.py.")
    L += ["", f"## Сигнали ({len(sig)})",
          "| Сигнал | Інструмент | Entry | SL | TP1 / TP2 | Score | Основа |", "|---|---|---|---|---|---|---|"]
    L += [line(r) for r in sig[:a.top]] or ["| — | немає сигналів за поточними правилами | | | | | |"]
    if a.symbol:
        L += ["", "## Розбір"]
        for r in rows:
            L += [f"- Рішення: **{r['signal']}** — {r.get('reason', '')}",
                  f"- Bias (структура+MA): {r.get('bias')}; MA: {r.get('ma')}"]
            if "entry" in r:
                L += [f"- Ризик на 1 лот-одиницю: {fmt(r['risk'])} (≈{r['risk'] / r['atr_m15']:.1f} ATR M15)"]
    else:
        L += ["", f"## Чекаємо M15 BOS (напрямок вже узгоджений) — топ {min(len(wait), 10)}",
              "| Стан | Інструмент | | | | Score | Умова |", "|---|---|---|---|---|---|---|"]
        L += [line(r) for r in wait[:10]]
    L += ["", "## Обмеження",
          "- Аналіз без відправки ордерів. Score — внутрішній бал правил, не ймовірність прибутку.",
          "- SL = за останнім M15 swing ± 0.2 ATR (в межах 1–3 ATR M15); TP1/TP2 за найближчими H1/H4 swing (запасні 1.5R/3R); 50% закрити на TP1 і SL у беззбиток.",
          "- Спред/комісія, новини, ліквідність та ризик-менеджмент (≤1% на угоду) — на тобі.",
          "- Бектест (backtest_agent.py) охоплює лише ~1–2 тижні історії в CSV — статистично слабкий."]
    report = "\n".join(L) + "\n"
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    name = f"{a.symbol.upper()}_signal" if a.symbol else "SIGNALS_latest"
    (out / f"{name}.md").write_text(report, encoding="utf-8")
    (out / f"{name}.json").write_text(json.dumps(sig if not a.symbol else rows, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(report)
    print(f"Збережено: {out / (name + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
