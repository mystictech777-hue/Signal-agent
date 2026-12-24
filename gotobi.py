"""Готобі (五十日) для агента: паперовий форвард-тест і нагадування. Ордерів не надсилає.

Гіпотеза (з радника GotobiDayEA): у дні розрахунків Японії (5, 10, 15, 20, 25, 30 число; вихідні й свята
переносяться на попередній робочий день) USDJPY росте до фіксингу 09:55 JST і слабшає після нього.
  * покупка 08:00 JST -> закриття 09:55, SL 15 піпсів
  * продаж  09:55 JST -> закриття 11:30, SL 10 піпсів
Агент бачить лише 15-хвилинні свічки Yahoo, тому ціна фіксингу 09:55 оцінюється як середина свічки 09:45
(похибка в межах 5-10 хв), SL перевіряється по high/low свічок. Витрати: GOTOBI_COST піпсів на угоду
(за замовчуванням 1.4: спред ≈0.3 + комісія ≈1.1). Результат орієнтовний, точні числа дасть радник на демо.

  python cloud_run.py --gotobi            (дописати нові дні Готобі в журнал і надіслати підсумок)
  python cloud_run.py --gotobi --dry-run  (лише друк)
"""
from __future__ import annotations
import calendar, json, math, os, statistics as st
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path

JST = timezone(timedelta(hours=9))
PIP = 0.01
LONG_SL, SELL_SL = 15, 10
BACKFILL_DAYS = 28


# ───────────── календар ─────────────
def _bank_holiday(d: date) -> bool:
    return (d.month, d.day) in ((12, 31), (1, 2), (1, 3))


def _jp_holidays(years):
    try:
        import holidays
        return holidays.Japan(years=years)
    except Exception as ex:
        print("gotobi: пакет holidays недоступний, враховую лише вихідні й банківські дні:", ex)
        return {}


def is_business_day(d: date, jp=None) -> bool:
    jp = jp if jp is not None else _jp_holidays([d.year])
    return d.weekday() < 5 and d not in jp and not _bank_holiday(d)


def gotobi_dates(y0: int, y1: int) -> set:
    jp = _jp_holidays(range(y0 - 1, y1 + 2))
    out = set()
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            for dd in (5, 10, 15, 20, 25, min(30, last)):
                d = date(y, m, dd)
                while not is_business_day(d, jp):
                    d -= timedelta(days=1)
                out.add(d)
    return out


def jst_now(now: datetime | None = None) -> datetime:
    return (now or datetime.now(timezone.utc)).astimezone(JST)


# ───────────── нагадування ─────────────
def digest_note(now: datetime | None = None) -> str | None:
    """Рядок для ранкового огляду: найближчий ранок Готобі за Токіо (сьогодні або завтра)."""
    j = jst_now(now)
    G = gotobi_dates(j.year, j.year + 1)
    for add, word in ((0, "Сьогодні"), (1, "Завтра")):
        d = j.date() + timedelta(days=add)
        if d in G and not (add == 0 and j.hour >= 12):
            return (f"🗾 {word} ({d.strftime('%d.%m')}) день Готобі за Токіо: японські імпортери купують долари до фіксингу 09:55 JST "
                    f"(≈ 01:55 за Прагою взимку). Токіо-ранок USDJPY може бути різким, ліквідність аномальна. Статистику див. у «Готобі»-підсумках.")
    return None


def signal_note(now: datetime | None = None) -> str | None:
    """Попередження для сигналів по USDJPY під час токійського ранку Готобі."""
    j = jst_now(now)
    if j.date() in gotobi_dates(j.year, j.year) and 7 <= j.hour < 12:
        return "⚠️ Токійський ранок дня Готобі: фіксинг 09:55 JST, можливі різкі рухи USDJPY."
    return None


# ───────────── симуляція ─────────────
def fetch_m15():
    import pandas as pd, yfinance as yf
    df = yf.download("USDJPY=X", interval="15m", period="30d", auto_adjust=False, progress=False, threads=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    idx = df.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df = df.copy(); df.index = idx.tz_convert(JST)
    return df[["Open", "High", "Low", "Close"]].dropna().astype(float)


def _at(df, d: date, hh: int, mm: int):
    ts = datetime.combine(d, dtime(hh, mm), tzinfo=JST)
    try:
        return df.loc[ts]
    except KeyError:
        return None


def simulate(df, d: date, cost: float) -> dict | None:
    """{'long': піпси після витрат, 'sell': ..., 'long_exit': 'fix|SL', 'sell_exit': 'fix|SL'} або None, якщо бракує даних."""
    a = _at(df, d, 8, 0); b = _at(df, d, 9, 45); x = _at(df, d, 11, 30)
    if a is None or b is None or x is None:
        return None
    entry_long = float(a["Open"])
    fix = (float(b["Open"]) + float(b["Close"])) / 2
    # покупка: свічки 08:00..09:30 перевіряємо на SL
    long_exit = "fix"; long_pips = (fix - entry_long) / PIP
    t = datetime.combine(d, dtime(8, 0), tzinfo=JST)
    while t < datetime.combine(d, dtime(9, 45), tzinfo=JST):
        bar = _at(df, d, t.hour, t.minute)
        if bar is not None and float(bar["Low"]) <= entry_long - LONG_SL * PIP:
            long_pips, long_exit = -LONG_SL, "SL"; break
        t += timedelta(minutes=15)
    # продаж: від свічки 10:00 до 11:15
    sell_exit = "fix"; sell_pips = (fix - float(x["Open"])) / PIP
    t = datetime.combine(d, dtime(10, 0), tzinfo=JST)
    while t < datetime.combine(d, dtime(11, 30), tzinfo=JST):
        bar = _at(df, d, t.hour, t.minute)
        if bar is not None and float(bar["High"]) >= fix + SELL_SL * PIP:
            sell_pips, sell_exit = -SELL_SL, "SL"; break
        t += timedelta(minutes=15)
    return {"long": round(long_pips - cost, 2), "sell": round(sell_pips - cost, 2),
            "long_exit": long_exit, "sell_exit": sell_exit}


# ───────────── журнал і текст ─────────────
def load_log(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {"days": {}}


def save_log(path, log) -> None:
    Path(path).write_text(json.dumps(log, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def pending_days(log: dict, now: datetime | None = None) -> list:
    """Дні Готобі за останні BACKFILL_DAYS, яких ще немає в журналі й чий токійський ранок уже завершився."""
    j = jst_now(now)
    G = gotobi_dates(j.year - 1, j.year)
    out = []
    for d in sorted(G):
        if d > j.date() or (j.date() - d).days > BACKFILL_DAYS:
            continue
        if d == j.date() and (j.hour, j.minute) < (11, 40):
            continue
        if d.isoformat() not in log["days"]:
            out.append(d)
    return out


def stats(log: dict) -> dict:
    rows = list(log["days"].values())
    res = {"n": len(rows)}
    for leg in ("long", "sell", "both"):
        v = [r["long"] + r["sell"] for r in rows] if leg == "both" else [r[leg] for r in rows]
        if not v:
            continue
        res[leg] = {"mean": st.mean(v), "win": sum(1 for x in v if x > 0) / len(v) * 100, "sum": sum(v),
                    "t": (st.mean(v) / (st.stdev(v) / math.sqrt(len(v)))) if len(v) >= 10 and st.stdev(v) > 0 else None}
    return res


def message(new_days: dict, log: dict, cost: float) -> str:
    lines = [f"🗾 Готобі: паперовий тест USDJPY (M15 Yahoo, після витрат {cost:g} піпса)"]
    for k in sorted(new_days):
        r = new_days[k]
        d = date.fromisoformat(k).strftime("%d.%m")
        lines.append(f"{d}: покупка {r['long']:+.1f}{' (SL)' if r['long_exit'] == 'SL' else ''}, "
                     f"продаж {r['sell']:+.1f}{' (SL)' if r['sell_exit'] == 'SL' else ''}")
    s = stats(log)
    lines += ["", f"Зведено, {s['n']} днів:"]
    names = {"long": "покупка", "sell": "продаж", "both": "обидві ноги"}
    for leg in ("long", "sell", "both"):
        if leg in s:
            q = s[leg]; t = "" if q["t"] is None else f", t={q['t']:+.1f}"
            lines.append(f"• {names[leg]}: середнє {q['mean']:+.1f} піпса, win {q['win']:.0f}%, сума {q['sum']:+.1f}{t}")
    lines += ["", "Це форвард-тест гіпотези: ціна фіксингу оцінена за 15-хвилинною свічкою (±5-10 хв), витрати орієнтовні. "
              + ("Висновки робити рано: потрібно 30+ днів (≈5 місяців)." if s["n"] < 30 else "Є 30+ днів: дивіться на t (|t|>2 = ознака ефекту).")]
    return "\n".join(lines)


def run(log_path, df=None, now: datetime | None = None, cost: float | None = None, force=False):
    """Повертає (оновлений журнал, текст або None, нові дні)."""
    cost = float(os.environ.get("GOTOBI_COST", "1.4")) if cost is None else cost
    log = load_log(log_path); log.setdefault("days", {})
    todo = pending_days(log, now)
    if not todo and not force:
        return log, None, {}
    if df is None:
        df = fetch_m15()
    if df is None:
        print("gotobi: даних M15 немає"); return log, None, {}
    new = {}
    for d in todo:
        r = simulate(df, d, cost)
        if r:
            new[d.isoformat()] = r
    log["days"].update(new); log["cost"] = cost
    if not new and not force:
        return log, None, {}
    return log, message(new, log, cost), new
