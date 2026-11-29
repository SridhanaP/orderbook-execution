"""Order book replay.

Uses the compiled C++ engine (`lobcore`) when it is installed and falls back to a
pure-Python implementation otherwise, so the research code and the website run
anywhere. Both produce identical output in LOBSTER orderbook layout:
ask_px, ask_sz, bid_px, bid_sz for each level.
"""
from __future__ import annotations

from bisect import bisect_left, insort

import numpy as np
import pandas as pd

DUMMY_ASK = 9_999_999_999
DUMMY_BID = -9_999_999_999

try:
    import lobcore as _cpp  # built from cpp/ by `pip install .`
    BACKEND = "C++ (lobcore)"
except ImportError:  # pragma: no cover - depends on the environment
    _cpp = None
    BACKEND = "Python fallback"


class PyOrderBook:
    """Price-level book in pure Python. Mirrors the C++ OrderBook behaviour."""

    def __init__(self) -> None:
        self.qty = {1: {}, -1: {}}      # side -> {price: qty}
        self.prices = {1: [], -1: []}   # side -> ascending sorted prices

    def _change(self, side: int, px: int, delta: int) -> None:
        levels = self.qty[side]
        if px not in levels:
            if delta <= 0:
                return
            levels[px] = delta
            insort(self.prices[side], px)
            return
        levels[px] += delta
        if levels[px] <= 0:
            del levels[px]
            arr = self.prices[side]
            arr.pop(bisect_left(arr, px))

    def set_level(self, side: int, px: int, qty: int) -> None:
        current = self.qty[side].get(px, 0)
        self._change(side, px, qty - current)

    def apply(self, type_: int, size: int, price: int, dir_: int) -> None:
        side = 1 if dir_ == 1 else -1
        if type_ == 1:
            self._change(side, price, size)
        elif type_ in (2, 3, 4):
            if price in self.qty[side]:
                self._change(side, price, -size)

    def write_row(self, levels: int, out: np.ndarray) -> None:
        asks = self.prices[-1]
        bids = self.prices[1]
        nb = len(bids)
        for i in range(levels):
            if i < len(asks):
                px = asks[i]
                out[4 * i] = px
                out[4 * i + 1] = self.qty[-1][px]
            else:
                out[4 * i] = DUMMY_ASK
                out[4 * i + 1] = 0
            if i < nb:
                px = bids[nb - 1 - i]
                out[4 * i + 2] = px
                out[4 * i + 3] = self.qty[1][px]
            else:
                out[4 * i + 2] = DUMMY_BID
                out[4 * i + 3] = 0


def py_replay(types, sizes, prices, dirs, seed_row, levels: int) -> np.ndarray:
    book = PyOrderBook()
    seed_row = np.asarray(seed_row, dtype=np.int64)
    for i in range(len(seed_row) // 4):
        ap, asz, bp, bsz = (int(v) for v in seed_row[4 * i: 4 * i + 4])
        if asz > 0 and ap != DUMMY_ASK:
            book.set_level(-1, ap, asz)
        if bsz > 0 and bp != DUMMY_BID:
            book.set_level(1, bp, bsz)
    n = len(types)
    out = np.empty((n, 4 * levels), dtype=np.int64)
    t, s, p, d = (np.asarray(a).tolist() for a in (types, sizes, prices, dirs))
    for k in range(n):
        book.apply(t[k], s[k], p[k], d[k])
        book.write_row(levels, out[k])
    return out


def replay(messages: pd.DataFrame, seed_row=None, levels: int = 10,
           force_python: bool = False) -> np.ndarray:
    """Replay LOBSTER-format messages; returns an (n, 4*levels) int64 array.

    `messages` needs columns type, id, size, price, dir.
    `seed_row` is the book state before the first message (LOBSTER orderbook row).
    """
    seed = np.asarray([] if seed_row is None else seed_row, dtype=np.int64)
    cols = [messages[c].to_numpy(np.int64) for c in ("type", "id", "size", "price", "dir")]
    if _cpp is not None and not force_python:
        return _cpp.replay(*cols, seed, levels)
    return py_replay(cols[0], cols[2], cols[3], cols[4], seed, levels)
