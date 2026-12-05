"""Додаткові стратегії S3/S4/S5 (лише за OHLCV; ордери не надсилаються).

S3  Liquidity Sweep: зняття ліквідності (прокол swing low/high і повернення) -> MSS із сильним імпульсом ->
    вхід на першому ретесті FVG (гепу імпульсу); SL за екстремумом зняття.
S4  VWAP + Order Flow (ПРОКСІ): напрям відносно VWAP, відкат до VWAP, підтвердження обсягом і «дельтою».
    Справжня delta (bid/ask тики) недоступна — використовується проксі: об'єм * (позиція закриття у свічці),
    тому працює лише для інструментів, де є об'єм (крипта, ф'ючерси; на спот-форексі Yahoo об'єму немає).
S5  Trend + Pullback: тренд H4+H1 (структура = MA), відкат до SMA20 H1, підтвердження BOS на M15; SL за low відкату.

Усі функції працюють у «лонговій» системі координат; для шорта ціни інвертуються (o'=-o, h'=-l, l'=-h, c'=-c).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import signal_core as sc

RR = {"S3": 2.0, "S4": 1.5, "S5": 2.0}
NAMES = {"S3": "Liquidity Sweep (MSS+FVG)", "S4": "VWAP + Order Flow (проксі)", "S5": "Trend + Pullback"}


class Ctx:
    """Усе потрібне для оцінки на закритій M15-свічці: стани TF + VWAP + об'єм + SMA20 H1."""
    def __init__(self, frames: dict):
        self.s15 = sc.build_state(frames["M15"])
        self.s1 = sc.build_state(frames["H1"])
        self.s4 = sc.build_state(frames["H4"])
        m = frames["M15"]
        self.vol = m["volume"].to_numpy(float) if "volume" in m.columns else np.zeros(len(m))
        self.has_vol = bool(np.nansum(self.vol[-300:]) > 0)
        self.vwap = self._vwap(self.s15, self.vol) if self.has_vol else np.full(len(m), np.nan)
        self.sma1 = pd.Series(self.s1.c).rolling(20).mean().to_numpy()

    @staticmethod
    def _vwap(s, v):
        tp = (s.h + s.l + s.c) / 3.0
        day = s.t // 86400
        out = np.full(len(tp), np.nan)
        cpv = cv = 0.0; cur = -1
        for k in range(len(tp)):
            if day[k] != cur:
                cur, cpv, cv = day[k], 0.0, 0.0
            cpv += tp[k] * v[k]; cv += v[k]
            if cv > 0:
                out[k] = cpv / cv
        return out

    def map_tf(self, t_end: float):
        """Індекси останніх повністю закритих H1/H4 свічок на момент t_end."""
        return (sc.completed_count(self.s1, "H1", t_end) - 1, sc.completed_count(self.s4, "H4", t_end) - 1)


def _flip(a):
    return None if a is None else -a


def _s3_long(o, h, l, c, lhi, llo, atr, i):
    for k in range(i - 2, max(i - 14, 5), -1):                 # k — свічка зняття ліквідності
        lvl, H = llo[k - 1], lhi[k]
        if not (np.isfinite(lvl) and np.isfinite(H)) or not (l[k] < lvl <= c[k]):
            continue
        m = None
        for j in range(k + 1, min(k + 9, i)):                  # MSS: закриття над swing high з імпульсом
            if l[j] < l[k]:
                break
            if c[j] > H and (c[j] - o[j]) >= 0.9 * atr[j]:
                m = j; break
        if m is None:
            continue
        zone = None
        for j in (m, m - 1):                                   # FVG імпульсу: gap між h[j-2] і l[j]
            if j - 2 >= k and l[j] > h[j - 2]:
                zone = (h[j - 2], l[j]); break
        if zone is None:
            continue
        bot, top = zone
        after = slice(m + 1, i + 1)
        touched = np.flatnonzero(l[after] <= top)
        if len(touched) == 0 or m + 1 + touched[0] != i:       # перший ретест саме на цій свічці
            continue
        if np.min(c[m + 1:i + 1]) < bot or l[i] <= l[k]:
            continue
        sl = l[k] - 0.1 * atr[i]
        entry = c[i]; risk = entry - sl
        if 0.5 * atr[i] <= risk <= 4.0 * atr[i]:
            return sl, f"зняття @ {abs(lvl):.5g} → MSS з імпульсом → ретест FVG"
    return None


def _s5_long(ctx, d, i, i1, i4):
    s, s1, s4 = ctx.s15, ctx.s1, ctx.s4
    if i1 < 60 or i4 < 60 or s4.bias[i4] != d or s1.bias[i1] != d:
        return None
    sma, atr1, atr = ctx.sma1[i1], s1.atr[i1], s.atr[i]
    if not (np.isfinite(sma) and np.isfinite(atr1) and np.isfinite(atr)):
        return None
    sl_ = slice(i - 7, i + 1)
    if d > 0:
        pulled = np.min(s.l[sl_]) <= sma + 0.25 * atr1
    else:
        pulled = np.max(s.h[sl_]) >= sma - 0.25 * atr1
    fresh = (s.bos[i] == d and s.bos[i - 1] != d) or (s.bos[i - 1] == d and s.bos[i - 2] != d and s.bos[i] == d)
    if not (pulled and fresh):
        return None
    ext = slice(i - 12, i + 1)
    sl = (np.min(s.l[ext]) - 0.2 * atr) if d > 0 else (np.max(s.h[ext]) + 0.2 * atr)
    risk = (s.c[i] - sl) * d
    if 0.7 * atr <= risk <= 4.0 * atr:
        return sl, "тренд H4+H1, відкат до SMA20 H1, BOS на M15"
    return None


def _s4_long(o, h, l, c, v, vwap, atr, i, bias4, bias1):
    if not np.isfinite(vwap[i]) or i < 30 or bias4 < 0:
        return None
    if not (c[i] > vwap[i] and c[i] > o[i]):
        return None
    if np.min(l[i - 6:i]) > vwap[i] + 0.2 * atr[i]:            # був відкат до VWAP
        return None
    avg = np.mean(v[i - 20:i])
    if avg <= 0 or v[i] < 1.2 * avg:
        return None
    rng = np.maximum(h[i - 4:i + 1] - l[i - 4:i + 1], 1e-12)
    delta = np.sum(v[i - 4:i + 1] * (2 * (c[i - 4:i + 1] - l[i - 4:i + 1]) / rng - 1))
    if delta <= 0:
        return None
    sl = np.min(l[i - 6:i + 1]) - 0.1 * atr[i]
    risk = c[i] - sl
    if 0.5 * atr[i] <= risk <= 3.5 * atr[i]:
        return sl, "над VWAP, відкат до VWAP, об'єм↑ і delta(проксі)>0"
    return None


def signal(strat: str, ctx: Ctx, i: int, i1: int, i4: int):
    """Сигнал стратегії на закритій M15-свічці i. Повертає dict(side,d,entry,sl,risk,tp,reason,atr15) або None."""
    s = ctx.s15
    if i < 60 or not np.isfinite(s.atr[i]):
        return None
    for d in (1, -1):
        if d > 0:
            o, h, l, c, lhi, llo = s.o, s.h, s.l, s.c, s.last_hi, s.last_lo
            vw = ctx.vwap
        else:
            o, h, l, c, lhi, llo = -s.o, -s.l, -s.h, -s.c, -s.last_lo, -s.last_hi
            vw = -ctx.vwap
        r = None
        if strat == "S3":
            if d > 0 or True:
                r = _s3_long(o, h, l, c, lhi, llo, s.atr, i)
                if r and ctx.s4.bias[i4] == -d:
                    r = None                                    # не проти H4
                if r: r = (r[0] * d if d > 0 else -r[0], r[1])
        elif strat == "S4" and ctx.has_vol:
            r = _s4_long(o, h, l, c, ctx.vol, vw, s.atr, i, d * ctx.s4.bias[i4] if i4 >= 0 else 0, 0)
            if r: r = (r[0] if d > 0 else -r[0], r[1])
        elif strat == "S5":
            r = _s5_long(ctx, d, i, i1, i4)
        if r:
            sl, why = r
            why = why.replace("@", "low" if d > 0 else "high")
            entry = float(s.c[i]); risk = (entry - sl) * d
            if risk <= 0:
                continue
            return {"side": "LONG" if d > 0 else "SHORT", "d": d, "entry": entry, "sl": float(sl), "risk": float(risk),
                    "tp": entry + d * RR[strat] * risk, "reason": why, "atr15": float(s.atr[i])}
    return None
