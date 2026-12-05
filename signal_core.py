"""Спільне ядро агента: стан ринку по кожній свічці (без lookahead), ATR, Entry/SL/TP.

Логіка структури/BOS/MA-bias повторює multi_timeframe_engine.py (swing n=3, SMA20/50),
але рахується одразу для всіх свічок, тому її можна і для живого сигналу, і для бектесту.
READ-ONLY: ордери не надсилаються.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

TF_SEC = {"D1": 86400, "H4": 14400, "H1": 3600, "M15": 900}
COLS = ["symbol", "time", "open", "high", "low", "close", "spread"]
SWING_N = 3
ATR_N = 14

# Параметри угоди
SL_BUFFER_ATR = 0.2   # буфер за swing
MIN_RISK_ATR = 1.0    # мінімальний ризик в ATR(M15)
MAX_RISK_ATR = 3.0    # якщо більше — сигнал пропускаємо
RR_DEFAULT = (1.5, 3.0)  # TP1, TP2 у R


@dataclass
class TFState:
    t: np.ndarray        # час відкриття свічки
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    bias: np.ndarray     # +1 / -1 / 0  (структура == MA, як у рушії)
    struct: np.ndarray   # +1 / -1 / 0
    ma: np.ndarray       # +1 / -1 / 0
    bos: np.ndarray      # +1 / -1 / 0  (close за останнім swing)
    last_hi: np.ndarray  # останній підтверджений swing high (NaN якщо нема)
    last_lo: np.ndarray
    atr: np.ndarray
    atr_rel: np.ndarray   # ATR / медіана ATR за 200 свічок (відносна волатильність)
    hi_conf: np.ndarray   # індекс свічки, на якій swing high підтверджено
    hi_px: np.ndarray
    lo_conf: np.ndarray
    lo_px: np.ndarray


def load_category(data_dir: str | Path, category: str, timeframe: str) -> dict[str, pd.DataFrame]:
    """Читає CSV один раз і повертає {symbol: df}."""
    path = Path(data_dir) / "prices" / category.upper() / f"{timeframe}.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=lambda c: c in COLS)
    df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
    for c in ("time", "open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["time", "open", "high", "low", "close"])
    out = {}
    for sym, g in df.groupby("symbol", sort=False):
        g = g.sort_values("time").drop_duplicates("time").reset_index(drop=True)
        if len(g) >= 60:
            out[sym] = g
    return out


def build_state(df: pd.DataFrame, n: int = SWING_N) -> TFState:
    t = df["time"].to_numpy(dtype=np.int64)
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    N = len(df)
    hs, ls = pd.Series(h), pd.Series(l)
    prev_hmax = hs.rolling(n).max().shift(1)
    next_hmax = hs[::-1].rolling(n).max()[::-1].shift(-1)
    prev_lmin = ls.rolling(n).min().shift(1)
    next_lmin = ls[::-1].rolling(n).min()[::-1].shift(-1)
    hi_flag = ((hs > prev_hmax) & (hs >= next_hmax)).to_numpy()
    lo_flag = ((ls < prev_lmin) & (ls <= next_lmin)).to_numpy()

    cs = pd.Series(c)
    sma20 = cs.rolling(20).mean().to_numpy()
    sma50 = cs.rolling(50).mean().to_numpy()
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
    atr = pd.Series(tr).rolling(ATR_N).mean().to_numpy()
    atr_med = pd.Series(atr).rolling(200, min_periods=50).median().to_numpy()
    atr_rel = atr / atr_med

    bias = np.zeros(N, dtype=np.int8); struct = np.zeros(N, dtype=np.int8)
    ma = np.zeros(N, dtype=np.int8); bos = np.zeros(N, dtype=np.int8)
    last_hi = np.full(N, np.nan); last_lo = np.full(N, np.nan)
    highs: list[float] = []; lows: list[float] = []
    hi_conf: list[int] = []; lo_conf: list[int] = []
    for i in range(N):
        k = i - n  # swing на k підтверджений лише коли є n свічок після нього
        if k >= n:
            if hi_flag[k]: highs.append(h[k]); hi_conf.append(i)
            if lo_flag[k]: lows.append(l[k]); lo_conf.append(i)
        if len(highs) >= 2 and len(lows) >= 2:
            if highs[-1] > highs[-2] and lows[-1] > lows[-2]: struct[i] = 1
            elif highs[-1] < highs[-2] and lows[-1] < lows[-2]: struct[i] = -1
        if highs:
            last_hi[i] = highs[-1]
            if c[i] > highs[-1]: bos[i] = 1
        if lows:
            last_lo[i] = lows[-1]
            if bos[i] == 0 and c[i] < lows[-1]: bos[i] = -1
        if not np.isnan(sma50[i]):
            ma[i] = 1 if sma20[i] > sma50[i] else -1 if sma20[i] < sma50[i] else 0
        bias[i] = struct[i] if struct[i] != 0 and struct[i] == ma[i] else 0
    return TFState(t, o, h, l, c, bias, struct, ma, bos, last_hi, last_lo, atr, atr_rel,
                   np.array(hi_conf, dtype=np.int64), np.array(highs, dtype=float),
                   np.array(lo_conf, dtype=np.int64), np.array(lows, dtype=float))


def completed_count(st: TFState, tf: str, t_ref: float) -> int:
    """Скільки свічок повністю закрито до моменту t_ref (індекс останньої закритої = count-1)."""
    ends = st.t + TF_SEC[tf]
    return int(np.searchsorted(ends, t_ref, side="right"))


def trade_levels(direction: int, entry: float, st15: TFState, i: int,
                 rr=RR_DEFAULT):
    """Entry/SL/TP за M15: SL за останнім swing ± буфер ATR, у межах [MIN,MAX] ATR."""
    atr = st15.atr[i]
    if not np.isfinite(atr) or atr <= 0:
        return None
    if direction > 0:
        swing = st15.last_lo[i]
        if not np.isfinite(swing): return None
        sl = swing - SL_BUFFER_ATR * atr
        risk = entry - sl
    else:
        swing = st15.last_hi[i]
        if not np.isfinite(swing): return None
        sl = swing + SL_BUFFER_ATR * atr
        risk = sl - entry
    if risk < MIN_RISK_ATR * atr:
        risk = MIN_RISK_ATR * atr
        sl = entry - direction * risk
    if risk > MAX_RISK_ATR * atr or risk <= 0:
        return None
    tps = [entry + direction * risk * r for r in rr]
    return {"entry": entry, "sl": sl, "tps": tps, "risk": risk, "atr": atr, "rr": list(rr)}


# ---- Нові модулі: відкат, сесії, TP за структурою ---------------------------
SESSION_START_UTC, SESSION_END_UTC = 7, 20   # Лондон + Нью-Йорк (UTC)
SESSION_CATEGORIES = {"FOREX", "METALS"}
VOL_MIN_DEFAULT = 0.8                        # ATR M15 не менше 80% від медіани
LIMIT_VALID_BARS = 8                         # лімітний ордер діє 8 свічок M15 (~2 год)

try:
    from zoneinfo import ZoneInfo
    _NY = ZoneInfo("America/New_York")
except Exception:  # немає tzdata
    _NY = None


def server_to_utc(t: float) -> float:
    """Час сервера MT5 (= Нью-Йорк + 7 год: UTC+2 взимку, UTC+3 влітку) -> справжній UTC."""
    if _NY is None:
        return t - 2 * 3600
    off = datetime.fromtimestamp(t - 2 * 3600, timezone.utc).astimezone(_NY).utcoffset().total_seconds()
    return t - (7 * 3600 + off)


def in_session(t_utc: float) -> bool:
    d = datetime.fromtimestamp(t_utc, timezone.utc)
    return d.weekday() < 5 and SESSION_START_UTC <= d.hour < SESSION_END_UTC


def pullback_entry(mode: str, d: int, st15: TFState, ev: int, i_now: int):
    """Лімітна ціна входу на відкаті після BOS (ev — свічка BOS) або None для входу за ринком.
    retest — повернення до пробитого рівня; fib50 — 50% імпульсу від останнього swing до екстремуму."""
    if mode == "market":
        return None
    if d > 0:
        level, other = st15.last_hi[ev], st15.last_lo[ev]
        top = float(st15.h[ev:i_now + 1].max())
        L = level if mode == "retest" else top - 0.5 * (top - other)
    else:
        level, other = st15.last_lo[ev], st15.last_hi[ev]
        bot = float(st15.l[ev:i_now + 1].min())
        L = level if mode == "retest" else bot + 0.5 * (other - bot)
    return float(L) if np.isfinite(L) else None


def swing_levels(st: TFState, i: int, kind: str, last: int = 40):
    conf, px = (st.hi_conf, st.hi_px) if kind == "hi" else (st.lo_conf, st.lo_px)
    k = int(np.searchsorted(conf, i, side="right"))
    return px[max(0, k - last):k]


def structural_targets(d: int, entry: float, risk: float, s1: TFState, i1: int, s4: TFState, i4: int,
                       min_r1=1.0, cap_r1=3.0, cap_r2=6.0):
    """TP1 — найближчий H1 swing за напрямком (≥1R, не далі 3R); TP2 — наступний H4/H1 swing
    (≥ TP1+0.5R, не далі 6R). Немає рівня — запасні 1.5R / max(3R, TP1+1.5R). Повертає (R1, R2)."""
    kind = "hi" if d > 0 else "lo"

    def cands(st, i):
        r = (swing_levels(st, i, kind) - entry) * d / risk
        return sorted(float(x) for x in r if x > 0)

    c1 = [r for r in cands(s1, i1) if r >= min_r1]
    R1 = min(c1[0], cap_r1) if c1 else 1.5
    c2 = [r for r in cands(s4, i4) + cands(s1, i1) if r >= R1 + 0.5]
    R2 = min(min(c2), cap_r2) if c2 else max(3.0, R1 + 1.5)
    return R1, R2


def set_targets(lv: dict, d: int, R1: float, R2: float) -> dict:
    lv["rr"] = [R1, R2]
    lv["tps"] = [lv["entry"] + d * lv["risk"] * R1, lv["entry"] + d * lv["risk"] * R2]
    return lv


def liquidity_levels(d: int, entry: float, s1: TFState, i1: int, s4: TFState, i4: int,
                     sd: TFState, idd: int):
    """Зони ліквідності за напрямком угоди (вище входу для лонга, нижче для шорта), від найближчої:
    хай/лоу вчорашнього дня, хай/лоу 5 днів, swing H4, рівні рівних максимумів/мінімумів H1 (EQH/EQL)."""
    atr1 = float(s1.atr[i1])
    if not np.isfinite(atr1) or atr1 <= 0:
        return []
    kind = "hi" if d > 0 else "lo"
    lv = []
    if idd >= 5:
        if d > 0:
            lv += [(float(sd.h[idd]), "PDH (хай вчора)"), (float(sd.h[idd - 4:idd + 1].max()), "хай 5 днів")]
        else:
            lv += [(float(sd.l[idd]), "PDL (лоу вчора)"), (float(sd.l[idd - 4:idd + 1].min()), "лоу 5 днів")]
    lv += [(float(p), "swing H4") for p in swing_levels(s4, i4, kind, 30)]
    px = np.sort(swing_levels(s1, i1, kind, 40))
    tol, a = 0.15 * atr1, 0
    while a < len(px):
        b = a
        while b + 1 < len(px) and px[b + 1] - px[b] <= tol:
            b += 1
        if b > a:
            lv.append((float(px[b] if d > 0 else px[a]), "EQH H1" if d > 0 else "EQL H1"))
        a = b + 1
    lv = sorted(((p, l) for p, l in lv if (p - entry) * d > 0), key=lambda x: (x[0] - entry) * d)
    out = []
    for p, l in lv:                     # зливаємо рівні ближче 0.1 ATR(H1)
        if out and abs(p - out[-1][0]) < 0.1 * atr1:
            if l.startswith(("PD", "хай 5", "лоу 5")) and not out[-1][1].startswith(("PD", "хай 5", "лоу 5")):
                out[-1] = (out[-1][0], l)
            continue
        out.append((p, l))
    return out


def liquidity_targets(d: int, entry: float, risk: float, atr1: float, levels: list,
                      min_room=1.0, cap_r=8.0, strict=True):
    """TP1 — найближча зона ліквідності з простором ≥ min_room·R (TP трохи ДО рівня, 0.1 ATR H1);
    strict: якщо найближча зона ближче min_room — угоди немає (мало простору). TP2 — наступна зона
    ≥ TP1+0.5R і ≤ cap_r; якщо немає — єдина ціль. Повертає dict або None."""
    buf = 0.1 * atr1
    cand = sorted((((p - entry) * d - buf) / risk, p - d * buf, l) for p, l in levels if (p - entry) * d - buf > 0)
    if not cand:
        return None
    if strict and cand[0][0] < min_room:
        return None
    ok = [c for c in cand if c[0] >= min_room]
    if not ok:
        return None
    t1 = ok[0]
    rest = [c for c in cand if c[0] >= t1[0] + 0.5 and c[0] <= cap_r]
    t2 = rest[0] if rest else None
    return {"R1": t1[0], "tp1": t1[1], "l1": t1[2],
            "R2": t2[0] if t2 else t1[0], "tp2": t2[1] if t2 else t1[1], "l2": t2[2] if t2 else None}


def set_liq_targets(lv: dict, tg: dict) -> dict:
    lv["rr"] = [tg["R1"], tg["R2"]]
    lv["tps"] = [tg["tp1"], tg["tp2"]]
    lv["tp_labels"] = [tg["l1"], tg["l2"]]
    lv["single"] = tg["l2"] is None
    return lv


# ---- Набір правил (варіанти фільтрів) ---------------------------------------
def rule_ok(rule: str, d: int, d1, h4, h1, m15) -> bool:
    """d1/h4/h1/m15 = (state, idx). d — напрямок +1/-1. M15 BOS перевіряється окремо."""
    (sd, i_d), (s4, i4), (s1, i1), (s15, i15) = d1, h4, h1, m15
    if rule == "A":   # строго як рушій: H4 bias = H1 bias = d
        return s4.bias[i4] == d and s1.bias[i1] == d
    if rule == "B":   # H4 bias = d, H1 за MA
        return s4.bias[i4] == d and s1.ma[i1] == d
    if rule == "C":   # чисте MA-узгодження H4/H1/M15
        return s4.ma[i4] == d and s1.ma[i1] == d and s15.ma[i15] == d
    if rule == "D":   # A + D1 за MA
        return s4.bias[i4] == d and s1.bias[i1] == d and sd.ma[i_d] == d
    if rule == "E":   # структура H4 = d і H1 за MA
        return s4.struct[i4] == d and s1.ma[i1] == d
    raise ValueError(rule)
