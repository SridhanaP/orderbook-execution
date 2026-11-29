"""Microstructure features computed from replayed books.

Every function keeps rows aligned with the replayed messages, so row k is the
book after message k.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PRICE_SCALE


def split_book(book: np.ndarray):
    """Return ask_px, ask_sz, bid_px, bid_sz arrays of shape (n, levels)."""
    return book[:, 0::4], book[:, 1::4], book[:, 2::4], book[:, 3::4]


def infer_tick(book: np.ndarray) -> float:
    """Smallest price step seen at the best bid (0.01 for US stocks, 0.1 for BTC/USD...)."""
    _, _, bid_px, bid_sz = split_book(book)
    px = np.unique(np.round(bid_px[bid_sz[:, 0] > 0, 0] / PRICE_SCALE, 8))
    steps = np.diff(px)
    steps = steps[steps > 1e-9]
    return float(np.round(steps.min(), 8)) if len(steps) else 0.01


def compute_features(book: np.ndarray, times: np.ndarray, depth_levels: int = 5,
                     tick: float | None = None) -> pd.DataFrame:
    if tick is None:
        tick = infer_tick(book)
    ask_px, ask_sz, bid_px, bid_sz = split_book(book)
    L = min(depth_levels, ask_px.shape[1])
    valid = (ask_sz[:, 0] > 0) & (bid_sz[:, 0] > 0)

    a1 = np.where(valid, ask_px[:, 0] / PRICE_SCALE, np.nan)
    b1 = np.where(valid, bid_px[:, 0] / PRICE_SCALE, np.nan)
    qa = ask_sz[:, 0].astype(float)
    qb = bid_sz[:, 0].astype(float)

    df = pd.DataFrame({"time": times, "valid": valid, "ask": a1, "bid": b1,
                       "ask_sz": qa, "bid_sz": qb})
    df["mid"] = (df.ask + df.bid) / 2
    df["spread"] = df.ask - df.bid
    df["spread_ticks"] = df.spread / tick
    df["spread_bps"] = df.spread / df.mid * 1e4
    with np.errstate(invalid="ignore", divide="ignore"):
        df["microprice"] = (df.ask * qb + df.bid * qa) / (qa + qb)
        df["obi_1"] = (qb - qa) / (qb + qa)

        w = 1.0 / np.arange(1, L + 1)                    # weight 1, 1/2, 1/3, ...
        wb = (bid_sz[:, :L] * w).sum(axis=1)
        wa = (ask_sz[:, :L] * w).sum(axis=1)
        df["obi_w"] = (wb - wa) / (wb + wa)
    df["depth_bid"] = bid_sz[:, :L].sum(axis=1)
    df["depth_ask"] = ask_sz[:, :L].sum(axis=1)
    df["ofi"] = order_flow_imbalance(df.bid.values, df.ask.values, qb, qa)

    for c in ["ask", "bid", "mid", "spread", "spread_ticks", "spread_bps", "microprice"]:
        df[c] = df[c].ffill()
    df[["obi_1", "obi_w"]] = df[["obi_1", "obi_w"]].fillna(0.0)
    return df


def order_flow_imbalance(bid, ask, qb, qa) -> np.ndarray:
    """Per-event OFI of Cont, Kukanov & Stoikov (2014) at the best quotes."""
    bp, ap = np.roll(bid, 1), np.roll(ask, 1)
    qbp, qap = np.roll(qb, 1), np.roll(qa, 1)
    e = ((bid >= bp) * qb - (bid <= bp) * qbp
         - (ask <= ap) * qa + (ask >= ap) * qap)
    e = np.nan_to_num(e.astype(float))
    e[0] = 0.0
    return e


def extract_trades(messages: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Visible executions with trade sign and the mid just before each trade.

    In LOBSTER, `dir` on an execution is the side of the resting order, so a
    resting buy (dir = 1) being hit means a seller-initiated trade (sign = -1).
    """
    idx = np.flatnonzero(messages["type"].to_numpy() == 4)
    idx = idx[idx > 0]
    out = pd.DataFrame({
        "row": idx,
        "time": messages["time"].to_numpy()[idx],
        "price": messages["price"].to_numpy()[idx] / PRICE_SCALE,
        "size": messages["size"].to_numpy()[idx],
        "sign": -messages["dir"].to_numpy()[idx],
        "mid_before": feat["mid"].to_numpy()[idx - 1],
    })
    return out.dropna().reset_index(drop=True)


def add_future_moves(feat: pd.DataFrame, horizons=(10, 50, 100)) -> pd.DataFrame:
    """Future mid change in ticks over the next h events."""
    tick = (feat.spread / feat.spread_ticks).median()
    for h in horizons:
        feat[f"fwd_{h}"] = (feat.mid.shift(-h) - feat.mid) / tick
    return feat


def obi_decile_table(feat: pd.DataFrame, signal: str = "obi_w", horizon: int = 50) -> pd.DataFrame:
    """Average future mid move by imbalance decile: the core research chart."""
    col = f"fwd_{horizon}"
    d = feat[[signal, col]].dropna()
    d["bucket"] = pd.qcut(d[signal].rank(method="first"), 10, labels=False) + 1
    g = d.groupby("bucket").agg(signal_mean=(signal, "mean"),
                                fwd_mean=(col, "mean"),
                                fwd_se=(col, lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                                n=(col, "size"))
    return g.reset_index()
