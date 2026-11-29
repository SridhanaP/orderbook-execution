"""Execution schedules (TWAP, VWAP, Almgren-Chriss) and an event-level backtest.

Fills are simulated by walking the displayed book at the moment each child
order is sent. Our own orders do not alter the replayed book, so permanent
impact is not captured by the replay; Almgren-Chriss models it analytically.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import PRICE_SCALE
from .features import split_book


# ---------------------------------------------------------------- schedules
def twap_schedule(X: float, N: int) -> np.ndarray:
    return np.full(N, X / N)


def vwap_schedule(X: float, volume_profile: np.ndarray) -> np.ndarray:
    v = np.asarray(volume_profile, dtype=float)
    if v.sum() <= 0:
        return twap_schedule(X, len(v))
    return X * v / v.sum()


def almgren_chriss(X: float, T: float, N: int, sigma: float, eta: float,
                   gamma: float, lam: float):
    """Optimal liquidation trajectory (Almgren & Chriss, 2000).

    Returns holdings x_0..x_N and trade sizes n_1..n_N.
    sigma: price volatility ($ per sqrt(second)); eta: temporary impact
    ($ per share per (share/second)); gamma: permanent impact ($ per share);
    lam: risk aversion (1/$).
    """
    tau = T / N
    eta_t = eta - 0.5 * gamma * tau
    if eta_t <= 0:
        raise ValueError("eta must exceed gamma * tau / 2")
    t = np.arange(N + 1) * tau
    kappa_t2 = lam * sigma ** 2 / eta_t
    if kappa_t2 < 1e-14:
        x = X * (1 - t / T)  # risk-neutral limit: TWAP
    else:
        kappa = math.acosh(0.5 * kappa_t2 * tau ** 2 + 1) / tau
        x = X * np.sinh(kappa * (T - t)) / np.sinh(kappa * T)
    return x, -np.diff(x)


def lam_from_urgency(urgency: float, T: float, N: int, sigma: float,
                     eta: float, gamma: float) -> float:
    """Risk aversion that gives kappa * T = urgency (a dimensionless knob)."""
    tau = T / N
    kappa = urgency / T
    kappa_t2 = 2 * (math.cosh(kappa * tau) - 1) / tau ** 2
    return kappa_t2 * (eta - 0.5 * gamma * tau) / sigma ** 2


def ac_cost_moments(x: np.ndarray, n: np.ndarray, T: float, sigma: float,
                    eta: float, gamma: float, half_spread: float = 0.0):
    """Expected cost and variance of a trajectory under the AC model ($)."""
    N = len(n)
    tau = T / N
    X = x[0]
    eta_t = eta - 0.5 * gamma * tau
    E = 0.5 * gamma * X ** 2 + half_spread * np.abs(n).sum() + eta_t / tau * (n ** 2).sum()
    V = sigma ** 2 * tau * (x[1:] ** 2).sum()
    return float(E), float(V)


def efficient_frontier(X, T, N, sigma, eta, gamma, half_spread=0.0,
                       urgencies=np.linspace(0, 12, 40)) -> pd.DataFrame:
    rows = []
    for u in urgencies:
        lam = lam_from_urgency(u, T, N, sigma, eta, gamma)
        x, n = almgren_chriss(X, T, N, sigma, eta, gamma, lam)
        E, V = ac_cost_moments(x, n, T, sigma, eta, gamma, half_spread)
        rows.append({"urgency": u, "lambda": lam, "expected_cost": E, "std_cost": math.sqrt(V)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- calibration
def calibrate(feat: pd.DataFrame, T: float, N: int) -> dict:
    """Rough, data-driven AC parameters for the chosen horizon."""
    tau = T / N
    g = feat.groupby(np.floor(feat.time).astype(np.int64)).mid.last()
    sigma = float(g.diff().std()) if len(g) > 2 else 0.01
    half_spread = float(feat.spread.median()) / 2
    depth = float(feat.bid_sz.add(feat.ask_sz).median()) / 2
    eta = half_spread * tau / max(depth, 1.0)
    gamma = half_spread / max(10 * depth, 1.0)
    eta = max(eta, gamma * tau)  # keep eta - gamma*tau/2 positive
    return {"sigma": max(sigma, 1e-6), "eta": eta, "gamma": gamma,
            "half_spread": half_spread, "depth": depth}


# ---------------------------------------------------------------- backtest
def walk_book(px_levels: np.ndarray, sz_levels: np.ndarray, q: float, tick: float,
              worse: int) -> float:
    """Average fill price for a marketable order of size q.

    worse = +1 for buys (prices rise deeper), -1 for sells.
    Size beyond the displayed depth fills one tick past the last level.
    """
    remaining, cost = q, 0.0
    last = px_levels[0]
    for px, sz in zip(px_levels, sz_levels):
        if sz <= 0:
            break
        take = min(remaining, sz)
        cost += take * px
        remaining -= take
        last = px
        if remaining <= 0:
            break
    if remaining > 0:
        cost += remaining * (last + worse * tick)
    return cost / q


@dataclass
class Market:
    times: np.ndarray
    mid: np.ndarray
    signal: np.ndarray
    ask_px: np.ndarray
    ask_sz: np.ndarray
    bid_px: np.ndarray
    bid_sz: np.ndarray
    trade_times: np.ndarray
    trade_sizes: np.ndarray
    tick: float

    @classmethod
    def from_replay(cls, book, feat, trades, signal="obi_w"):
        ap, asz, bp, bsz = split_book(book)
        tick = float((feat.spread / feat.spread_ticks).median())
        return cls(feat.time.to_numpy(), feat.mid.to_numpy(), feat[signal].to_numpy(),
                   ap / PRICE_SCALE, asz.astype(float), bp / PRICE_SCALE, bsz.astype(float),
                   trades.time.to_numpy(), trades["size"].to_numpy().astype(float), tick)


def _next_quoted(m: Market, k: int, side: int) -> int:
    """First row at or after k where the side we trade against has a quote."""
    sz = m.ask_sz[:, 0] if side == 1 else m.bid_sz[:, 0]
    while k < len(sz) - 1 and sz[k] <= 0:
        k += 1
    return k


def _fill(m: Market, k: int, q: float, side: int) -> float:
    if side == 1:
        return walk_book(m.ask_px[k], m.ask_sz[k], q, m.tick, +1)
    return walk_book(m.bid_px[k], m.bid_sz[k], q, m.tick, -1)


def run_strategy(m: Market, start: int, side: int, X: float, T: float, N: int,
                 schedule: np.ndarray, obi_threshold: float | None = None) -> float:
    """Implementation shortfall in bps for one parent order.

    side = +1 buy, -1 sell. With obi_threshold set, each child order waits
    inside its slice until the imbalance signals the price is about to move
    against us (buy when OBI >= threshold, sell when OBI <= -threshold),
    otherwise it executes at the end of the slice.
    """
    t0 = m.times[start]
    m0 = m.mid[start]
    tau = T / N
    paid = 0.0
    for j in range(N):
        q = schedule[j]
        if q <= 0:
            continue
        lo = int(np.searchsorted(m.times, t0 + j * tau, side="left"))
        hi = int(np.searchsorted(m.times, t0 + (j + 1) * tau, side="left")) - 1
        lo = min(lo, len(m.times) - 1)
        hi = max(min(hi, len(m.times) - 1), lo)
        k = lo
        if obi_threshold is not None:
            window = m.signal[lo:hi + 1] * side
            hits = np.flatnonzero(window >= obi_threshold)
            k = lo + int(hits[0]) if len(hits) else hi
        k = _next_quoted(m, k, side)
        paid += q * _fill(m, k, q, side)
    avg = paid / X
    return float(side * (avg - m0) / m0 * 1e4)


def backtest(m: Market, side: int, X: float, T: float, N: int, ac_trades: np.ndarray,
             obi_threshold: float = 0.3, n_runs: int = 200, seed: int = 0) -> pd.DataFrame:
    """Compare TWAP, VWAP, Almgren-Chriss and AC + OBI timing on random start times."""
    rng = np.random.default_rng(seed)
    tau = T / N
    first = int(np.searchsorted(m.times, m.times[0] + T, side="left"))  # VWAP needs history
    last = int(np.searchsorted(m.times, m.times[-1] - T, side="left")) - 1
    if last <= first:
        raise ValueError("Horizon too long for this dataset.")
    starts = rng.integers(first, last, size=n_runs)
    twap = twap_schedule(X, N)
    rows = []
    for s in starts:
        t0 = m.times[s]
        edges = t0 - T + np.arange(N + 1) * tau  # previous window, no look-ahead
        vol = np.histogram(m.trade_times, bins=edges, weights=m.trade_sizes)[0]
        vwap = vwap_schedule(X, vol)
        rows.append({
            "start": int(s),
            "TWAP": run_strategy(m, s, side, X, T, N, twap),
            "VWAP": run_strategy(m, s, side, X, T, N, vwap),
            "Almgren-Chriss": run_strategy(m, s, side, X, T, N, ac_trades),
            "AC + OBI timing": run_strategy(m, s, side, X, T, N, ac_trades, obi_threshold),
        })
    return pd.DataFrame(rows)


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired t-test on cost differences (b - a); negative mean means b is cheaper."""
    d = np.asarray(b) - np.asarray(a)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    t = mean / se if se > 0 else float("nan")
    p = math.erfc(abs(t) / math.sqrt(2)) if not math.isnan(t) else float("nan")  # normal approx
    return {"mean_diff_bps": mean, "se_bps": se, "t_stat": t, "p_value": p, "n": n}
