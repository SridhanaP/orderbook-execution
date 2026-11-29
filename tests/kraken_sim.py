"""Kraken-format WebSocket messages built from generated order flow (tests only)."""
from __future__ import annotations

import numpy as np

from lob import engine
from lob.live import kraken_checksum
from synthetic_flow import generate_synthetic


def _levels(row, side):
    out = {}
    L = len(row) // 4
    for i in range(L):
        px, sz = (row[4 * i], row[4 * i + 1]) if side == "asks" else (row[4 * i + 2], row[4 * i + 3])
        if sz > 0:
            out[f"{px / 10000:.2f}"] = f"{sz / 100:.8f}"  # quantities as decimals, like crypto
    return out


def _checksum(asks, bids):
    a = sorted(asks.items(), key=lambda kv: float(kv[0]))
    b = sorted(bids.items(), key=lambda kv: -float(kv[0]))
    return str(kraken_checksum(a, b))


def kraken_messages(n_events=4000, depth=10, seed=5):
    ds = generate_synthetic(n_events=n_events, seed=seed, levels=depth)
    book = engine.replay(ds.messages, None, depth, force_python=True)
    msgs, t0 = [], 1_764_400_000.0
    prev_a, prev_b = {}, {}
    times = t0 + ds.messages.time.to_numpy() - ds.messages.time.iloc[0]
    for k in range(len(book)):
        a, b = _levels(book[k], "asks"), _levels(book[k], "bids")
        if not a or not b:
            continue
        if not prev_a:
            data = {"symbol": "BTC/USD", "asks": [{"price": p, "qty": q} for p, q in a.items()],
                    "bids": [{"price": p, "qty": q} for p, q in b.items()], "checksum": _checksum(a, b)}
            msgs.append(({"channel": "book", "type": "snapshot", "data": [data]}, times[k]))
        else:
            da = [{"price": p, "qty": q} for p, q in a.items() if prev_a.get(p) != q]
            da += [{"price": p, "qty": "0.00000000"} for p in prev_a if p not in a]
            db = [{"price": p, "qty": q} for p, q in b.items() if prev_b.get(p) != q]
            db += [{"price": p, "qty": "0.00000000"} for p in prev_b if p not in b]
            if da or db:
                data = {"symbol": "BTC/USD", "asks": da, "bids": db, "checksum": _checksum(a, b)}
                msgs.append(({"channel": "book", "type": "update", "data": [data]}, times[k]))
        if ds.messages.type.iloc[k] == 4:
            side = "sell" if ds.messages.dir.iloc[k] == 1 else "buy"
            trade = {"symbol": "BTC/USD", "side": side, "price": f"{ds.messages.price.iloc[k] / 10000:.2f}",
                     "qty": f"{ds.messages['size'].iloc[k] / 100:.8f}", "ord_type": "market", "trade_id": str(k)}
            msgs.append(({"channel": "trade", "type": "update", "data": [trade]}, times[k]))
        prev_a, prev_b = a, b
    return msgs
