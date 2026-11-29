"""How well does message-only reconstruction match LOBSTER's orderbook file?"""
from __future__ import annotations

import time

import pandas as pd

from . import engine
from .data import Dataset


def validate(ds: Dataset) -> dict:
    """Seed the engine with orderbook row 0, replay messages 1..n-1 and compare."""
    msgs = ds.messages.iloc[1:]
    t0 = time.perf_counter()
    out = engine.replay(msgs, ds.book[0], ds.levels)
    elapsed = time.perf_counter() - t0
    truth = ds.book[1:]
    rows = []
    for lvl in range(ds.levels):
        cols = slice(4 * lvl, 4 * lvl + 4)
        rows.append({"level": lvl + 1,
                     "match_rate": float((out[:, cols] == truth[:, cols]).all(axis=1).mean())})
    first_bad = (out != truth).any(axis=1)
    return {"backend": engine.BACKEND, "messages": len(msgs), "seconds": elapsed,
            "per_level": pd.DataFrame(rows),
            "first_mismatch_row": int(first_bad.argmax()) + 1 if first_bad.any() else None}
