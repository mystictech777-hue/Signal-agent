"""Стратегія 2 («Expansion + злам структури H1»), за описом відео, у частині, яку можна формалізувати.

Правила (моя інтерпретація опису — звір з відео):
1. Напрям задає остання ЗАКРИТА денна свічка розширення (Expansion Candle): діапазон ≥ ATR(14) D1 і закриття
   за екстремумом попередньої свічки (вгору — вище її хая, вниз — нижче її лоу), тіло у бік закриття.
2. Вхід: свіжий злам структури H1 (BOS: закриття за останнім swing) у напрямку денної свічки, на одній з двох
   останніх закритих H1-свічок. Вхід за ринком (закриття H1).
3. SL: за останнім структурним swing H1 (мінімум для лонга / максимум для шорта) ± 0.1 ATR(H1);
   ризик має бути в межах 0.5–3 ATR(H1), інакше сигналу немає.
4. TP: єдина ціль на 2R (лімітом).
Не реалізовано: HTF-модель «накопичення ліквідності → імпульс → повернення → тест», SMT, ручний контекст.
"""
from __future__ import annotations
import numpy as np
import signal_core as sc

SL_BUF_ATR = 0.1
MIN_RISK_ATR, MAX_RISK_ATR = 0.5, 3.0
RR = 2.0
NAME = "S2: Expansion D1 + злам H1"


def expansion_bias(sd: sc.TFState, idd: int) -> int:
    """+1 / -1 / 0 — денна свічка розширення на барі idd (закритому)."""
    if idd < 20:
        return 0
    o, h, l, c = sd.o[idd], sd.h[idd], sd.l[idd], sd.c[idd]
    atr = sd.atr[idd]
    if not np.isfinite(atr) or atr <= 0 or (h - l) < atr:
        return 0
    if c > o and c > sd.h[idd - 1]:
        return 1
    if c < o and c < sd.l[idd - 1]:
        return -1
    return 0


def signal_at(s1: sc.TFState, i1: int, sd: sc.TFState, idd: int):
    """Сигнал S2 на закритій H1-свічці i1 (денний бар idd — останній закритий) або None."""
    d = expansion_bias(sd, idd)
    if d == 0 or i1 < 60:
        return None
    ev = None
    for i in (i1, i1 - 1):
        if s1.bos[i] == d and s1.bos[i - 1] != d:
            ev = i
            break
    if ev is None or s1.bos[i1] == -d:
        return None
    atr = s1.atr[ev]
    sw = s1.last_lo[ev] if d > 0 else s1.last_hi[ev]
    if not (np.isfinite(atr) and atr > 0 and np.isfinite(sw)):
        return None
    entry = float(s1.c[i1])
    sl = sw - d * SL_BUF_ATR * atr
    risk = (entry - sl) * d
    if risk < MIN_RISK_ATR * atr or risk > MAX_RISK_ATR * atr:
        return None
    return {"side": "LONG" if d > 0 else "SHORT", "d": d, "entry": entry, "sl": float(sl), "risk": float(risk),
            "tp": entry + d * RR * risk, "atr1": float(atr), "ev": ev}


def analyze_s2(sym: str, cat: str, frames: dict, t_ref=None) -> dict:
    """Те саме, що analyze_symbol, але для S2. frames: D1/H1 (+M15 для часу). t_ref=None — усі свічки закриті."""
    s1, sd = sc.build_state(frames["H1"]), sc.build_state(frames["D1"])
    n1 = len(s1.t) if t_ref is None else sc.completed_count(s1, "H1", t_ref)
    nd = len(sd.t) if t_ref is None else sc.completed_count(sd, "D1", t_ref)
    row = {"symbol": sym, "category": cat, "strategy": NAME}
    if n1 < 80 or nd < 25:
        return {**row, "signal": "NO DATA", "reason": "замало даних H1/D1"}
    i1, idd = n1 - 1, nd - 1
    sg = signal_at(s1, i1, sd, idd)
    if sg is None:
        d = expansion_bias(sd, idd)
        return {**row, "signal": "NO TRADE", "grade": "-",
                "reason": "немає денної свічки розширення" if d == 0 else
                          f"денний напрям {'вгору' if d > 0 else 'вниз'}, чекаємо злам структури H1 або ризик поза межами"}
    return {**row, "signal": sg["side"], "grade": "S2", "entry": sg["entry"], "sl": sg["sl"], "tps": [sg["tp"], sg["tp"]],
            "risk": sg["risk"], "rr": [RR, RR], "tp_labels": ["2R лімітом", None], "single": True, "order": "MARKET",
            "score": 0, "ext_atr": 0.0, "range_pos": 0.0, "atr_h1": sg["atr1"],
            "reason": "денна свічка розширення + свіжий злам структури H1"}
