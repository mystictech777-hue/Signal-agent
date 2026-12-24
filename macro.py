"""Макро-контекст для агента: ранковий огляд + рядок у сигналах. Лише інформація, сигнали не фільтруються.

Дані: Yahoo Finance (DXY, VIX, VIX3M, S&P 500, золото, BTC, EURUSD, USDJPY) і FRED без ключа
(10Y, 2Y, реальна 10Y). Усе правилами, без ШІ. Пороги наші, у бектесті не перевірені.

  python cloud_run.py --macro            (оновити кеш і надіслати ранковий огляд)
  python cloud_run.py --macro --dry-run  (лише друк)
"""
from __future__ import annotations
import io, json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("Europe/Prague")
except Exception:  # без tzdata
    TZ = timezone(timedelta(hours=1))

YF = {"DXY": "DX-Y.NYB", "VIX": "^VIX", "VIX3M": "^VIX3M", "SPX": "^GSPC", "GOLD": "GC=F",
      "BTC": "BTC-USD", "EURUSD": "EURUSD=X", "USDJPY": "USDJPY=X"}
FRED = {"US10Y": "DGS10", "US2Y": "DGS2", "REAL10": "DFII10"}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}&cosd={since}"

# символ агента -> актив макро-блоку
SYMBOL_ASSET = {"XAUUSD": "GOLD", "XAUEUR": "GOLD", "XAGUSD": "GOLD",
                "EURUSD": "EURUSD", "GBPUSD": "EURUSD", "AUDUSD": "EURUSD", "NZDUSD": "EURUSD",
                "USDJPY": "USDJPY", "USDCHF": "DOLLAR", "USDCAD": "DOLLAR",
                "US500": "STOCKS", "US100": "STOCKS", "US30": "STOCKS",
                "BTCUSD": "CRYPTO", "ETHUSD": "CRYPTO"}
NAMES = {"STOCKS": "Акції", "GOLD": "Золото", "DOLLAR": "Долар", "CRYPTO": "Крипта",
         "BONDS": "Облігації США", "EURUSD": "EURUSD", "USDJPY": "USDJPY"}
ORDER = ["STOCKS", "GOLD", "DOLLAR", "CRYPTO", "BONDS", "EURUSD", "USDJPY"]
# мінімальний рух ціни за 20 днів, щоб казати «за макро / проти макро»
MIN_MOVE = {"STOCKS": 1.0, "GOLD": 1.0, "DOLLAR": 1.0, "CRYPTO": 3.0, "EURUSD": 0.7, "USDJPY": 0.7, "BONDS": 8.0}


# ───────────── дані ─────────────
def fetch_yahoo(ticker: str):
    import pandas as pd, yfinance as yf
    df = yf.download(ticker, period="6mo", interval="1d", auto_adjust=False, progress=False, threads=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna().astype(float)


def fetch_fred(series_id: str, since: str):
    import pandas as pd, requests
    r = requests.get(FRED_URL.format(id=series_id, since=since), timeout=30, headers={"User-Agent": "signal-agent/1.0"})
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "v"]
    df["v"] = pd.to_numeric(df["v"], errors="coerce")
    df = df.dropna()
    return df.set_index(pd.to_datetime(df["date"]))["v"].astype(float)


def load_data(now: datetime | None = None, yahoo=fetch_yahoo, fred=fetch_fred) -> dict:
    now = now or datetime.now(timezone.utc)
    since = (now - timedelta(days=200)).strftime("%Y-%m-%d")
    out = {}
    for k, t in YF.items():
        try:
            s = yahoo(t)
            if s is not None and len(s) > 25:
                out[k] = s
        except Exception as ex:
            print(f"macro: {k} ({t}) недоступно: {ex}")
    for k, sid in FRED.items():
        try:
            s = fred(sid, since)
            if s is not None and len(s) > 25:
                out[k] = s
        except Exception as ex:
            print(f"macro: {k} ({sid}) недоступно: {ex}")
    if "US10Y" not in out:      # запасний варіант для 10Y: Yahoo ^TNX
        try:
            s = yahoo("^TNX")
            if s is not None and len(s) > 25:
                out["US10Y"] = s / 10 if float(s.iloc[-1]) > 20 else s
        except Exception as ex:
            print("macro: ^TNX недоступно:", ex)
    return out


# ───────────── показники ─────────────
def pct(s, n):
    return None if s is None or len(s) <= n else (float(s.iloc[-1]) / float(s.iloc[-1 - n]) - 1) * 100


def bp(s, n):
    return None if s is None or len(s) <= n else (float(s.iloc[-1]) - float(s.iloc[-1 - n])) * 100


def last(s):
    return None if s is None or len(s) == 0 else float(s.iloc[-1])


def metrics(d: dict) -> dict:
    g = d.get
    m = {"US10Y": last(g("US10Y")), "US10Y_5": bp(g("US10Y"), 5), "US10Y_20": bp(g("US10Y"), 20),
         "US2Y_20": bp(g("US2Y"), 20),
         "REAL10": last(g("REAL10")), "REAL10_5": bp(g("REAL10"), 5), "REAL10_20": bp(g("REAL10"), 20),
         "DXY": last(g("DXY")), "DXY_5": pct(g("DXY"), 5), "DXY_20": pct(g("DXY"), 20),
         "VIX": last(g("VIX")), "VIX_5": pct(g("VIX"), 5),
         "GOLD": last(g("GOLD")), "GOLD_5": pct(g("GOLD"), 5), "GOLD_20": pct(g("GOLD"), 20),
         "BTC": last(g("BTC")), "BTC_5": pct(g("BTC"), 5), "BTC_20": pct(g("BTC"), 20),
         "SPX_20": pct(g("SPX"), 20), "EURUSD_20": pct(g("EURUSD"), 20), "USDJPY_20": pct(g("USDJPY"), 20)}
    if g("VIX") is not None and g("VIX3M") is not None:
        m["VIXRATIO"] = last(g("VIX")) / last(g("VIX3M"))
    spx = g("SPX")
    m["SPX_BELOW_SMA50"] = None if spx is None or len(spx) < 50 else bool(float(spx.iloc[-1]) < float(spx.iloc[-50:].mean()))
    return m


def _has(m, *keys):
    return all(m.get(k) is not None for k in keys)


# ───────────── правила напрямку ─────────────
def label(score: float) -> str:
    if score >= 1.5: return "сильно вгору"
    if score >= 0.5: return "вгору"
    if score <= -1.5: return "сильно вниз"
    if score <= -0.5: return "вниз"
    return "нейтрально"


def direction(m: dict) -> dict:
    """{актив: {score, label, reasons[], move20, vs}}. Порожні фактори (немає даних) просто пропускаються."""
    res = {}

    def add(asset, score, reasons):
        res[asset] = {"score": round(score, 1), "label": label(score), "reasons": reasons}

    dxy, real, vix, y10, y2 = m.get("DXY_20"), m.get("REAL10_20"), m.get("VIX"), m.get("US10Y_20"), m.get("US2Y_20")
    vix5, ratio = m.get("VIX_5"), m.get("VIXRATIO")

    # Золото
    s, r = 0.0, []
    if dxy is not None:
        if dxy >= 1.5: s -= 1; r.append("долар росте")
        elif dxy <= -1.5: s += 1; r.append("долар слабшає")
    if real is not None:
        if real >= 10: s -= 1; r.append("реальна ставка росте")
        elif real <= -10: s += 1; r.append("реальна ставка падає")
    if vix5 is not None:
        if vix5 >= 10: s += 1; r.append("попит на захист росте")
        elif vix5 <= -10: s -= 1; r.append("попит на захист спадає")
    if m.get("REAL10") is not None and m["REAL10"] >= 2.0:
        s -= 0.5; r.append(f"фон: реальна ставка {m['REAL10']:.2f}% висока")
    add("GOLD", s, r)

    # Акції
    s, r = 0.0, []
    if real is not None:
        if real >= 10: s -= 1; r.append("реальна ставка росте")
        elif real <= -10: s += 1; r.append("реальна ставка падає")
    if y10 is not None and y10 >= 25: s -= 0.5; r.append("10Y різко росте")
    if vix is not None:
        if vix > 25: s -= 1.5; r.append(f"VIX {vix:.0f}: стрес")
        elif vix < 18: s += 0.5; r.append("страх низький")
    if vix5 is not None:
        if vix5 <= -10: s += 0.5; r.append("страх спадає")
        elif vix5 >= 15: s -= 0.5; r.append("страх росте")
    if ratio is not None and ratio > 1.0: s -= 1; r.append("VIX вище VIX3M (інверсія)")
    add("STOCKS", s, r)
    stocks_score = s

    # Долар
    s, r = 0.0, []
    if y2 is not None:
        if y2 >= 10: s += 1; r.append("2-річна ставка США росте")
        elif y2 <= -10: s -= 1; r.append("2-річна ставка США падає")
    if real is not None:
        if real >= 10: s += 0.5; r.append("реальна ставка росте")
        elif real <= -10: s -= 0.5; r.append("реальна ставка падає")
    if vix5 is not None and vix5 >= 15: s += 0.5; r.append("попит на захист росте")
    add("DOLLAR", s, r)
    dollar_score = s

    # EURUSD = дзеркало долара
    add("EURUSD", -dollar_score, [("долар " + ("підтримують ставки" if dollar_score > 0 else "слабшає на ставках"))] if dollar_score else [])

    # Крипта
    s, r = 0.0, []
    if stocks_score >= 0.5: s += 0.5; r.append("макро для акцій підтримує")
    elif stocks_score <= -0.5: s -= 0.5; r.append("макро для акцій тисне")
    if dxy is not None:
        if dxy >= 1.5: s -= 1; r.append("долар росте")
        elif dxy <= -1.5: s += 1; r.append("долар слабшає")
    if vix is not None and vix < 18: s += 0.5; r.append("страх низький")
    elif vix is not None and vix > 25: s -= 1; r.append("стрес на ринку")
    add("CRYPTO", s, r)

    # Облігації США (ціна падає, коли дохідність росте)
    s, r = 0.0, []
    if y10 is not None:
        if y10 >= 20: s -= 2; r.append(f"дохідність 10Y за 20 днів {y10:+.0f} б.п.")
        elif y10 >= 10: s -= 1; r.append(f"дохідність 10Y за 20 днів {y10:+.0f} б.п.")
        elif y10 <= -20: s += 2; r.append(f"дохідність 10Y за 20 днів {y10:+.0f} б.п.")
        elif y10 <= -10: s += 1; r.append(f"дохідність 10Y за 20 днів {y10:+.0f} б.п.")
    add("BONDS", s, r)

    # USDJPY
    s, r = 0.0, []
    if y10 is not None:
        if y10 >= 10: s += 1; r.append("10-річна ставка США росте")
        elif y10 <= -10: s -= 1; r.append("10-річна ставка США падає")
    if vix is not None and vix > 25: s -= 1; r.append("risk-off підтримує єну")
    add("USDJPY", s, r)

    # Чи ціна йде за макро
    move = {"STOCKS": m.get("SPX_20"), "GOLD": m.get("GOLD_20"), "DOLLAR": m.get("DXY_20"), "CRYPTO": m.get("BTC_20"),
            "BONDS": None if y10 is None else -y10, "EURUSD": m.get("EURUSD_20"), "USDJPY": m.get("USDJPY_20")}
    for a, v in res.items():
        mv = move.get(a)
        v["move20"] = None if mv is None else round(mv, 1)
        sc = v["score"]
        if mv is None or abs(sc) < 0.5 or abs(mv) < MIN_MOVE[a]:
            v["vs"] = "нейтрально"
        else:
            v["vs"] = "за макро" if (sc > 0) == (mv > 0) else "проти макро"
    return res


def regime(m: dict) -> dict:
    vix, ratio = m.get("VIX"), m.get("VIXRATIO")
    y10, real, dxy = m.get("US10Y_20"), m.get("REAL10_20"), m.get("DXY_20")
    stress = (vix is not None and vix > 25) or (ratio is not None and ratio > 1.05)
    rates_up = (y10 is not None and y10 >= 25) or (real is not None and real >= 15) or \
               (y10 is not None and y10 >= 10 and m.get("REAL10") is not None and m["REAL10"] >= 2.0 and (real or 0) > 0)
    rates_down = (y10 is not None and y10 <= -25) or (real is not None and real <= -15)
    if stress:
        name, text = "Risk-off, стрес", "Ринок у стресі: волатильність висока, обережно з ризикованими активами."
    elif rates_up:
        name, text = "Тиск високих ставок", "Паніки немає, але гроші дорожчають: ставки тиснуть на золото, ростові акції та крипту."
    elif rates_down:
        name, text = "Пом'якшення ставок", "Ставки знижуються: це зазвичай підтримує золото, акції та крипту."
    else:
        name, text = "Звичайний ринок", "Сильних макро-перекосів немає."
    parts = {}
    if vix is not None:
        parts["Волатильність"] = "Стрес" if vix > 25 else "Підвищена" if vix >= 18 else "Спокійно"
    if m.get("SPX_BELOW_SMA50") is not None:
        parts["Акції"] = "Тренд зламано" if m["SPX_BELOW_SMA50"] and (m.get("SPX_20") or 0) < 0 else \
                         "Під SMA50" if m["SPX_BELOW_SMA50"] else "Тренд росте"
    if y10 is not None:
        parts["Ставки"] = "Сильний тиск" if rates_up else "Знижуються" if rates_down else "Стабільно"
    if dxy is not None:
        parts["Долар"] = "Швидко дорожчає" if dxy >= 2 else "Слабшає" if dxy <= -2 else "Стабільний"
    return {"name": name, "text": text, "parts": parts}


# ───────────── торгова готовність (свята) ─────────────
def _nth(y, mo, wd, n):
    d = date(y, mo, 1)
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last(y, mo, wd):
    d = date(y, mo + 1, 1) - timedelta(days=1) if mo < 12 else date(y, 12, 31)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def _easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    mm = (a + 11 * h + 22 * l) // 451
    mo = (h + l - 7 * mm + 114) // 31
    return date(y, mo, ((h + l - 7 * mm + 114) % 31) + 1)


def _obs_us(d):
    return d - timedelta(days=1) if d.weekday() == 5 else d + timedelta(days=1) if d.weekday() == 6 else d


def us_holidays(y):
    e = _easter(y)
    return {_obs_us(date(y, 1, 1)): "Новий рік", _nth(y, 1, 0, 3): "День Мартіна Лютера Кінга",
            _nth(y, 2, 0, 3): "День президентів", e - timedelta(days=2): "Страсна пʼятниця",
            _last(y, 5, 0): "Memorial Day", _obs_us(date(y, 6, 19)): "Juneteenth", _obs_us(date(y, 7, 4)): "День незалежності",
            _nth(y, 9, 0, 1): "Labor Day", _nth(y, 11, 3, 4): "День подяки", _obs_us(date(y, 12, 25)): "Різдво"}


def uk_holidays(y):
    e = _easter(y)
    out = {e - timedelta(days=2): "Страсна пʼятниця", e + timedelta(days=1): "Великодній понеділок",
           _nth(y, 5, 0, 1): "Early May bank holiday", _last(y, 5, 0): "Spring bank holiday",
           _last(y, 8, 0): "Summer bank holiday"}
    ny = date(y, 1, 1)
    while ny.weekday() >= 5 or ny in out:
        ny += timedelta(days=1)
    out[ny] = "Новий рік"
    for nm, d in (("Різдво", date(y, 12, 25)), ("Boxing Day", date(y, 12, 26))):
        while d.weekday() >= 5 or d in out:
            d += timedelta(days=1)
        out[d] = nm
    return out


def readiness(d: date) -> dict:
    """{'level': 'thin'|'normal', 'title', 'text'} для календарного дня."""
    us = us_holidays(d.year); uk = uk_holidays(d.year)
    notes, thin = [], False
    if d.weekday() >= 5:
        return {"level": "closed", "title": "Вихідний", "text": "Традиційні ринки закриті, працює лише крипта."}
    if d in us:
        notes.append(f"США закрито ({us[d]})"); thin = True
    if d in uk:
        notes.append(f"Лондон закрито ({uk[d]})"); thin = True
    if d.month == 12 and d.day == 24 and d.weekday() < 5 and d not in us:
        notes.append("США скорочений день (до 13:00 ET), Лондон до 12:30 GMT"); thin = True
    if d == _nth(d.year, 11, 3, 4) + timedelta(days=1):
        notes.append("США скорочений день (після Дня подяки)"); thin = True
    if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 2):
        thin = True; notes.append("різдвяно-новорічний період, ліквідність низька")
    if thin:
        return {"level": "thin", "title": "Святковий тонкий ринок", "text": "; ".join(notes) + ". Обережно з ручними входами, спреди ширші."}
    return {"level": "normal", "title": "Звичайний ринок", "text": "Свят немає, ліквідність нормальна."}


def outlook(d: date, days=14):
    """Перший день у найближчі `days`, коли ринок знову звичайний (якщо сьогодні тонкий)."""
    for i in range(1, days + 1):
        x = d + timedelta(days=i)
        if readiness(x)["level"] == "normal":
            return x
    return None


# ───────────── збірка, кеш, текст ─────────────
def build_cache(now: datetime | None = None, loader=load_data) -> dict:
    now = now or datetime.now(timezone.utc)
    d = loader(now)
    m = metrics(d)
    if m.get("DXY") is None and m.get("US10Y") is None and m.get("GOLD") is None:
        return {}
    return {"updated": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "date": now.astimezone(TZ).strftime("%Y-%m-%d"),
            "metrics": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()},
            "regime": regime(m), "assets": direction(m)}


def load_cache(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_cache(path, cache) -> None:
    Path(path).write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")


def _f(v, fmt):
    return "н/д" if v is None else format(v, fmt)


def digest(c: dict, today: date | None = None, extra: str | None = None) -> str:
    today = today or datetime.now(TZ).date()
    m, rg, assets = c["metrics"], c["regime"], c["assets"]
    rd = readiness(today)
    icon = {"thin": "🔴", "normal": "🟢", "closed": "⚪"}[rd["level"]]
    wd = ["пн", "вт", "ср", "чт", "пт", "сб", "нд"][today.weekday()]
    lines = [f"🌅 Макро-ранок, {wd} {today.strftime('%d.%m')}", "",
             f"{icon} Торгова готовність: {rd['title']}", rd["text"]]
    if rd["level"] != "normal":
        nx = outlook(today)
        if nx:
            lines.append(f"Звичайний ринок знову: {nx.strftime('%d.%m')}.")
    if extra:
        lines += ["", extra]
    lines += ["", f"🧭 Режим ринку: {rg['name']}", rg["text"]]
    if rg["parts"]:
        lines.append(" · ".join(f"{k}: {v}" for k, v in rg["parts"].items()))
    lines += ["",
              f"US10Y {_f(m.get('US10Y'), '.2f')}% (5D {_f(m.get('US10Y_5'), '+.0f')} б.п., 20D {_f(m.get('US10Y_20'), '+.0f')})",
              f"Real10Y {_f(m.get('REAL10'), '.2f')}% (5D {_f(m.get('REAL10_5'), '+.0f')} б.п., 20D {_f(m.get('REAL10_20'), '+.0f')})",
              f"DXY {_f(m.get('DXY'), '.2f')} (5D {_f(m.get('DXY_5'), '+.1f')}%, 20D {_f(m.get('DXY_20'), '+.1f')}%)",
              f"VIX {_f(m.get('VIX'), '.1f')}" + (f", VIX/VIX3M {m['VIXRATIO']:.2f}" if m.get("VIXRATIO") is not None else "") +
              f" (5D {_f(m.get('VIX_5'), '+.1f')}%)",
              f"Золото ${_f(m.get('GOLD'), ',.0f')} (5D {_f(m.get('GOLD_5'), '+.1f')}%) · BTC ${_f(m.get('BTC'), ',.0f')} (5D {_f(m.get('BTC_5'), '+.1f')}%)",
              "", "Напрямок за макро:"]
    for a in ORDER:
        v = assets.get(a)
        if not v:
            continue
        ic = "▲" if v["score"] >= 0.5 else "▼" if v["score"] <= -0.5 else "▫️"
        mv = "" if v.get("move20") is None or a == "BONDS" else f", 20D {v['move20']:+.1f}%"
        why = ("; ".join(v["reasons"]) or "факторів немає")
        lines.append(f"{ic} {NAMES[a]}: {v['label']} ({why}) — {v['vs']}{mv if v['vs'] != 'нейтрально' else ''}")
    lines += ["", "Це контекст і гіпотези, а не торговий сигнал: пороги наші й у бектесті не перевірені. «Проти макро» часто означає, що рухом керує щось інше."]
    return "\n".join(lines)


def signal_line(cache: dict, symbol: str, side: str | None, category: str | None = None, today: date | None = None) -> str | None:
    """Рядок для сигналу: свято/тонкий ринок + напрямок макро для активу."""
    today = today or datetime.now(TZ).date()
    parts = []
    rd = readiness(today)
    if rd["level"] == "thin" and category != "CRYPTO":
        parts.append(f"⚠️ {rd['title']}: {rd['text'].split('. ')[0].rstrip('.')}.")
    a = SYMBOL_ASSET.get(symbol)
    v = (cache or {}).get("assets", {}).get(a) if a else None
    if v and cache.get("date"):
        try:
            age = (today - datetime.fromisoformat(cache["date"]).date()).days
        except Exception:
            age = 99
        if age <= 3:
            why = ", ".join(v["reasons"][:2])
            nm = "долар навпаки" if (a == "EURUSD" and symbol != "EURUSD") else NAMES[a]
            txt = f"Макро ({nm}): {v['label']}" + (f" ({why})" if why else "") + (f", ціна {v['vs']}" if v["vs"] != "нейтрально" else "")
            if side and abs(v["score"]) >= 1.5 and ((side == "LONG") != (v["score"] > 0)):
                txt += ". ⚠️ сигнал проти макро"
            parts.append(txt + ".")
    return "\n".join(parts) if parts else None
