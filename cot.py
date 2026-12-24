"""COT (Commitments of Traders, CFTC) для агента: лише інформація, сигнали не фільтруються.

CFTC публікує звіти двічі на тиждень (з 16.12.2026): середа й п'ятниця 15:30 за ET
(середа = позиції станом на понеділок, п'ятниця = станом на середу).

Що робить:
  * build_cache()  - завантажує історію позицій спекулянтів із публічного API CFTC, рахує для кожного
                     контракту чисту позицію, COT Index (перцентиль за 3 роки, 0-100) і зміну за тиждень;
  * digest()       - текст огляду для Telegram;
  * signal_line()  - один рядок для повідомлення сигналу.
Усе в try/except: якщо CFTC недоступний, агент працює як раніше (просто без рядка COT).

Запуск:  python cloud_run.py --cot          (оновити кеш + надіслати огляд, якщо вийшов новий звіт)
         python cloud_run.py --cot --force  (надіслати огляд навіть без нового звіту)
         python cloud_run.py --cot --dry-run (лише друк, без Telegram і без запису кешу)
"""
from __future__ import annotations
import json, re
from datetime import datetime, timedelta, timezone
from pathlib import Path

API = "https://publicreporting.cftc.gov/resource/{ds}.json"
# Socrata-набори CFTC (Futures Only)
DS = {"disagg": "72hh-3qpy",   # Disaggregated: Managed Money (товари)
      "tff": "gpe5-46if",      # Traders in Financial Futures: Leveraged Funds (валюти, індекси, крипта)
      "legacy": "6dca-aqww"}   # Legacy: Non-Commercial (запасний варіант)
YEARS = 3
CROWDED_HI, CROWDED_LO = 80, 20

# контракт -> (код CFTC, набір, назва)
CONTRACTS = {
    "GOLD":   ("088691", "disagg", "Золото"),
    "SILVER": ("084691", "disagg", "Срібло"),
    "COPPER": ("085692", "disagg", "Мідь"),
    "WTI":    ("067651", "disagg", "Нафта WTI"),
    "EUR":    ("099741", "tff", "Євро"),
    "GBP":    ("096742", "tff", "Фунт"),
    "JPY":    ("097741", "tff", "Єна"),
    "CHF":    ("092741", "tff", "Франк"),
    "CAD":    ("090741", "tff", "CAD"),
    "AUD":    ("232741", "tff", "AUD"),
    "NZD":    ("112741", "tff", "NZD"),
    "ES":     ("13874A", "tff", "S&P 500 E-mini"),
    "NQ":     ("209742", "tff", "Nasdaq E-mini"),
    "YM":     ("124603", "tff", "Dow E-mini"),
    "BTC":    ("133741", "tff", "Bitcoin CME"),
    "ETH":    ("146021", "tff", "Ether CME"),
}
# символ агента -> (контракт, інверсія). Інверсія: ф'ючерс на валюту проти USD, а пара має USD першою.
SYMBOL_MAP = {
    "XAUUSD": ("GOLD", False), "XAUEUR": ("GOLD", False), "XAGUSD": ("SILVER", False),
    "XCUUSD": ("COPPER", False), "USOIL": ("WTI", False),
    "EURUSD": ("EUR", False), "GBPUSD": ("GBP", False), "AUDUSD": ("AUD", False), "NZDUSD": ("NZD", False),
    "USDJPY": ("JPY", True), "USDCHF": ("CHF", True), "USDCAD": ("CAD", True),
    "US500": ("ES", False), "US100": ("NQ", False), "US30": ("YM", False),
    "BTCUSD": ("BTC", False), "ETHUSD": ("ETH", False),
}
# які поля брати: (long, short) - шукаємо колонки за шаблоном, бо назви в наборах відрізняються
FIELDS = {"disagg": (r"^m_money_positions_long", r"^m_money_positions_short"),
          "tff": (r"^lev_money_positions_long", r"^lev_money_positions_short"),
          "legacy": (r"^noncomm_positions_long", r"^noncomm_positions_short")}
WHO = {"disagg": "Managed Money", "tff": "Leveraged Funds", "legacy": "Non-Commercial"}


def _col(row: dict, pattern: str):
    for k in row:
        if re.search(pattern, k):
            return k
    return None


def fetch_rows(dataset: str, code: str, since: str, timeout=30) -> list[dict]:
    import requests
    params = {"cftc_contract_market_code": code,
              "$where": f"report_date_as_yyyy_mm_dd >= '{since}T00:00:00.000'",
              "$order": "report_date_as_yyyy_mm_dd ASC", "$limit": "2000"}
    r = requests.get(API.format(ds=DS[dataset]), params=params, timeout=timeout,
                     headers={"User-Agent": "signal-agent/1.0"})
    r.raise_for_status()
    return r.json()


def series(rows: list[dict], kind: str):
    """[(date 'YYYY-MM-DD', net)] за зростанням дати; None, якщо потрібних колонок немає."""
    if not rows:
        return None
    pl, ps = FIELDS[kind]
    cl, cs = _col(rows[0], pl), _col(rows[0], ps)
    if not cl or not cs:
        return None
    out = {}
    for x in rows:
        try:
            out[str(x["report_date_as_yyyy_mm_dd"])[:10]] = float(x[cl]) - float(x[cs])
        except (KeyError, ValueError, TypeError):
            continue
    return sorted(out.items())


def metrics(ser: list) -> dict | None:
    """COT Index (перцентиль чистої позиції за вікно), зміна за ~тиждень в п.п. індексу та в контрактах."""
    if not ser or len(ser) < 30:
        return None
    last_date, net = ser[-1]
    vals = [v for _, v in ser]
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return None
    idx = (net - lo) / (hi - lo) * 100
    d_last = datetime.fromisoformat(last_date)
    prev = None
    for d, v in reversed(ser[:-1]):
        if (d_last - datetime.fromisoformat(d)).days >= 6:
            prev = (d, v); break
    d_idx = d_net = None
    if prev:
        d_idx = idx - (prev[1] - lo) / (hi - lo) * 100
        d_net = net - prev[1]
    return {"date": last_date, "net": net, "index": round(idx, 1),
            "d_index": None if d_idx is None else round(d_idx, 1),
            "d_net": None if d_net is None else round(d_net), "n": len(ser)}


def label(idx: float) -> str:
    if idx >= CROWDED_HI:
        return "переповнені лонги"
    if idx <= CROWDED_LO:
        return "переповнені шорти"
    return "нейтрально"


def build_cache(now: datetime | None = None, fetcher=fetch_rows) -> dict:
    """{'updated': ISO, 'report_date': 'YYYY-MM-DD', 'contracts': {GOLD: {...}}} ; контракти без даних пропускаються."""
    now = now or datetime.now(timezone.utc)
    since = (now - timedelta(days=365 * YEARS + 10)).strftime("%Y-%m-%d")
    res, errors = {}, []
    for key, (code, kind, name) in CONTRACTS.items():
        m, used = None, kind
        for ds in (kind, "legacy") if kind != "legacy" else ("legacy",):
            try:
                ser = series(fetcher(ds, code, since), ds)
            except Exception as ex:
                errors.append(f"{key}/{ds}: {ex}"); continue
            m = metrics(ser)
            if m:
                used = ds; break
        if not m:
            print(f"COT: немає даних для {key} ({code})"); continue
        m.update(name=name, who=WHO[used], code=code)
        res[key] = m
    for e in errors[:6]:
        print("COT помилка:", e)
    rd = max((v["date"] for v in res.values()), default=None)
    return {"updated": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "report_date": rd, "contracts": res}


def load_cache(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_cache(path: Path, cache: dict) -> None:
    Path(path).write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")


def for_symbol(cache: dict, symbol: str) -> dict | None:
    """Метрики для символу агента, орієнтовані на саму пару (для USD-першої пари інвертовані)."""
    if not cache or symbol not in SYMBOL_MAP:
        return None
    key, inv = SYMBOL_MAP[symbol]
    m = (cache.get("contracts") or {}).get(key)
    if not m:
        return None
    m = dict(m)
    if inv:
        m["net"] = -m["net"]; m["index"] = round(100 - m["index"], 1)
        if m.get("d_index") is not None:
            m["d_index"] = -m["d_index"]
        if m.get("d_net") is not None:
            m["d_net"] = -m["d_net"]
    m["contract"] = key; m["inverted"] = inv
    return m


def signal_line(cache: dict, symbol: str, side: str | None = None) -> str | None:
    """Один рядок для повідомлення сигналу. Лише факти, без вердикту."""
    m = for_symbol(cache, symbol)
    if not m:
        return None
    age = (datetime.now(timezone.utc).date() - datetime.fromisoformat(m["date"]).date()).days
    if age > 10:
        return None   # застарілі дані не показуємо
    dirn = "net long" if m["net"] > 0 else "net short"
    ch = "" if m.get("d_index") is None else f", за тиждень {m['d_index']:+.0f} пп"
    inv = " (інверсія ф'ючерса)" if m["inverted"] else ""
    warn = ""
    if side == "LONG" and m["index"] >= CROWDED_HI:
        warn = " ⚠️ натовп уже в лонгах"
    elif side == "SHORT" and m["index"] <= CROWDED_LO:
        warn = " ⚠️ натовп уже в шортах"
    return (f"COT {m['name']}{inv}: {m['who']} {dirn}, індекс {m['index']:.0f}/100 "
            f"({label(m['index'])}{ch}), дані на {m['date']}.{warn}")


def digest(cache: dict) -> str:
    cs = cache.get("contracts") or {}
    if not cs:
        return "COT: даних немає."
    rows = sorted(cs.values(), key=lambda m: abs(m["index"] - 50), reverse=True)
    lines = [f"📊 COT (CFTC), позиції станом на {cache.get('report_date')}",
             "Індекс 0-100 = де чиста позиція спекулянтів у діапазоні за 3 роки. >80 переповнені лонги, <20 переповнені шорти.", ""]
    for m in rows:
        icon = "🔺" if m["index"] >= CROWDED_HI else "🔻" if m["index"] <= CROWDED_LO else "▫️"
        ch = "" if m.get("d_index") is None else f" ({m['d_index']:+.0f})"
        lines.append(f"{icon} {m['name']}: {m['index']:.0f}{ch} — {'long' if m['net'] > 0 else 'short'} {abs(m['net']):,.0f}".replace(",", " "))
    lines += ["", "Це контекст, а не сигнал: звіт запізнюється на 2 дні, на M15 входів не дає."]
    return "\n".join(lines)
