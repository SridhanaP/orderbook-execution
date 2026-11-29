"""Synthetic LOBSTER-format order flow, used ONLY by the automated tests.

The research and the website use real LOBSTER data exclusively. Tests need small,
fully controlled inputs, so they generate them here.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from lob.data import MESSAGE_COLS, Dataset


def generate_synthetic(n_events: int = 40_000, seed: int = 7, tick: int = 100,
                       start_price: int = 1_000_000, event_rate: float = 20.0,
                       levels: int = 10) -> Dataset:
    """Zero-intelligence order flow in LOBSTER message format.

    Limit orders arrive near the touch, cancellations scale with the number of
    resting orders, and market orders walk the book FIFO, emitting one type-4
    execution per resting order hit.
    """
    rng = np.random.default_rng(seed)
    book: dict[int, dict[int, deque]] = {1: {}, -1: {}}
    orders: dict[int, list] = {}
    live_ids: list[int] = []
    pos: dict[int, int] = {}
    rows: list[tuple] = []
    state = {"t": 34_200.0, "next_id": 1}
    lot_sizes = np.array([100, 100, 100, 200, 200, 300, 400, 500])

    def best(side: int):
        lv = book[side]
        if not lv:
            return None
        return max(lv) if side == 1 else min(lv)

    def add(side: int, px: int, sz: int) -> None:
        oid = state["next_id"]
        state["next_id"] += 1
        orders[oid] = [side, px, sz]
        book[side].setdefault(px, deque()).append(oid)
        pos[oid] = len(live_ids)
        live_ids.append(oid)
        rows.append((state["t"], 1, oid, sz, px, side))

    def remove(oid: int, q: int, typ: int) -> None:
        side, px, sz = orders[oid]
        rows.append((state["t"], typ, oid, q, px, side))
        sz -= q
        if sz > 0:
            orders[oid][2] = sz
            return
        del orders[oid]
        level = book[side][px]
        level.remove(oid)
        if not level:
            del book[side][px]
        i = pos.pop(oid)
        last = live_ids.pop()
        if last != oid:
            live_ids[i] = last
            pos[last] = i

    for k in range(1, levels + 1):
        for _ in range(int(rng.integers(1, 4))):
            add(1, start_price - tick * k, int(rng.choice(lot_sizes)))
            add(-1, start_price + tick * k, int(rng.choice(lot_sizes)))

    lam_limit, lam_market, theta_cancel = 1.0, 0.16, 0.012
    last_mid = start_price
    while len(rows) < n_events:
        state["t"] += rng.exponential(1.0 / event_rate)
        bb, ba = best(1), best(-1)
        if bb is None or ba is None:
            if bb is None:
                add(1, (ba if ba else last_mid) - tick, int(rng.choice(lot_sizes)))
            if ba is None:
                add(-1, (bb if bb else last_mid) + tick, int(rng.choice(lot_sizes)))
            continue
        last_mid = (bb + ba) // 2
        lam_cancel = theta_cancel * len(live_ids)
        total = lam_limit + lam_market + lam_cancel
        u = rng.random() * total
        if u < lam_limit:
            side = 1 if rng.random() < 0.5 else -1
            d = min(int(rng.geometric(0.35)) - 1, 15)
            px = ba - tick * (1 + d) if side == 1 else bb + tick * (1 + d)
            add(side, px, int(rng.choice(lot_sizes)))
        elif u < lam_limit + lam_cancel:
            oid = live_ids[int(rng.integers(len(live_ids)))]
            sz = orders[oid][2]
            if sz >= 200 and rng.random() < 0.2:
                remove(oid, (sz // 200) * 100, 2)
            else:
                remove(oid, sz, 3)
        else:
            resting = -1 if rng.random() < 0.5 else 1   # buy market order hits asks
            q = int(rng.choice(lot_sizes)) * int(rng.integers(1, 4))
            while q > 0 and book[resting]:
                px = best(resting)
                oid = book[resting][px][0]
                fill = min(q, orders[oid][2])
                remove(oid, fill, 4)
                q -= fill

    msg = pd.DataFrame(rows[:n_events], columns=MESSAGE_COLS)
    return Dataset(msg, None, levels, f"Synthetic (seed {seed})")
