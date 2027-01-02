"""Com va el mercat en general (S&P 500), per al filtre de compres i com a context per a la IA.

Mai llanca excepcions: si no hi ha dades, no es bloqueja res i la IA no rep context.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import data_fetcher

SYMBOL = "SPY"


@lru_cache(maxsize=1)
def state() -> Optional[Tuple[float, float, float]]:
    """(ultim preu, mitjana de 50 sessions, canvi en 20 sessions en %) o None. Un cop per execucio."""
    try:
        close = data_fetcher.fetch_ohlcv(SYMBOL)["Close"].dropna()
        if len(close) < 50:
            return None
        last = float(close.iloc[-1])
        return last, float(close.iloc[-50:].mean()), (last / float(close.iloc[-21]) - 1) * 100
    except Exception:  # noqa: BLE001
        return None


def is_falling() -> bool:
    s = state()
    return s is not None and s[0] < s[1]


def summary() -> Optional[str]:
    s = state()
    if s is None:
        return None
    last, sma, change = s
    text = (f"S&P 500 (SPY) {last:.2f}, {(last / sma - 1) * 100:+.1f}% vs its 50-day average, "
            f"{change:+.1f}% over 20 sessions.")
    headlines = data_fetcher.fetch_headlines(SYMBOL, limit=3)
    return text + (" Market headlines: " + " | ".join(headlines) if headlines else "")
