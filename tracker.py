"""Трекер результатів сигналів: перевіряє записи журналу по наступних M15-свічках.

Правила (песимістичні, як у бектесті): SL і TP в одній свічці -> SL; після TP1 половину закрито,
SL перенесено в беззбиток; решта — на TP2, у беззбитку або по закриттю після MAX_HOLD свічок.
R рахується без спреду/комісії.
"""
from __future__ import annotations

MAX_HOLD = 96  # 24 години M15


def resolve(entry: dict, bars: list) -> dict | None:
    """entry: запис журналу (side, entry, sl, tp1, tp2); bars: [(open_time, high, low, close), ...]
    — лише свічки після входу. Повертає {'res': ..., 'R': ...} або None, якщо угода ще відкрита."""
    d = 1 if entry["side"] == "LONG" else -1
    e, sl, tp1, tp2 = entry["entry"], entry["sl"], entry["tp1"], entry.get("tp2")
    single = bool(entry.get("single")) or tp2 is None     # єдина ціль: повний вихід на TP1
    risk = abs(e - sl)
    if risk <= 0:
        return None
    r1 = abs(tp1 - e) / risk
    r2 = r1 if single else abs(tp2 - e) / risk
    stage, slc = 0, sl
    hold = int(entry.get("hold", MAX_HOLD))
    window = bars[:hold]
    for _, hi, lo, cl in window:
        hit_sl = (lo <= slc) if d > 0 else (hi >= slc)
        if hit_sl:
            return ({"res": "SL", "R": -1.0} if stage == 0
                    else {"res": "TP1+беззбиток", "R": round(0.5 * r1, 2)})
        up1 = (hi >= tp1) if d > 0 else (lo <= tp1)
        up2 = False if single else ((hi >= tp2) if d > 0 else (lo <= tp2))
        if single and up1:
            return {"res": "TP1 (єдина ціль)", "R": round(r1, 2)}
        if stage == 0 and up1:
            stage, slc = 1, e      # TP2 у цій самій свічці не рахуємо (песимістично)
            continue
        if stage == 1 and up2:
            return {"res": "TP2", "R": round(0.5 * r1 + 0.5 * r2, 2)}
    if len(window) >= hold:    # час вичерпано: закриваємо по ринку
        pnl = d * (window[-1][3] - e) / risk
        r = 0.5 * r1 + 0.5 * pnl if stage == 1 else pnl
        return {"res": f"таймаут {hold // 4}г", "R": round(r, 2)}
    return None


def stats(log: list, strat: str = "S1") -> dict:
    log = [x for x in log if x.get("strat", "S1") == strat]
    done = [x for x in log if "R" in x]
    if not done:
        return {"n": 0}
    r = [x["R"] for x in done]
    return {"n": len(done), "win": round(sum(1 for v in r if v > 0) / len(r) * 100),
            "avgR": round(sum(r) / len(r), 2), "sumR": round(sum(r), 2),
            "open": sum(1 for x in log if "R" not in x)}
