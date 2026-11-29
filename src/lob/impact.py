"""Price impact and adverse selection."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ofi_regression(feat: pd.DataFrame, bucket_seconds: float = 1.0):
    """Regress mid changes on aggregated OFI per time bucket (Cont et al. 2014).

    Returns the bucketed data and a dict with slope (ticks per share), intercept
    and R-squared.
    """
    tick = (feat.spread / feat.spread_ticks).median()
    b = np.floor(feat.time / bucket_seconds).astype(np.int64)
    g = feat.groupby(b).agg(ofi=("ofi", "sum"), mid_last=("mid", "last"),
                            depth=("bid_sz", "mean"))
    g["dmid_ticks"] = g.mid_last.diff() / tick
    g = g.dropna()
    if len(g) < 3:
        return g, {"slope": np.nan, "intercept": np.nan, "r2": np.nan}
    slope, intercept = np.polyfit(g.ofi, g.dmid_ticks, 1)
    pred = slope * g.ofi + intercept
    ss_res = ((g.dmid_ticks - pred) ** 2).sum()
    ss_tot = ((g.dmid_ticks - g.dmid_ticks.mean()) ** 2).sum()
    return g.reset_index(drop=True), {"slope": slope, "intercept": intercept,
                                      "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan}


def _mid_at(feat: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    times = feat.time.to_numpy()
    idx = np.searchsorted(times, t, side="left")
    idx = np.clip(idx, 0, len(times) - 1)
    out = feat.mid.to_numpy()[idx]
    out[t > times[-1]] = np.nan
    return out


def spread_decomposition(trades: pd.DataFrame, feat: pd.DataFrame,
                         horizon_seconds: float = 5.0) -> dict:
    """Effective spread = realized spread + adverse selection (all in bps)."""
    m0 = trades.mid_before.to_numpy()
    mh = _mid_at(feat, trades.time.to_numpy() + horizon_seconds)
    s = trades.sign.to_numpy()
    p = trades.price.to_numpy()
    w = trades["size"].to_numpy().astype(float)
    eff = 2 * s * (p - m0) / m0 * 1e4
    real = 2 * s * (p - mh) / m0 * 1e4
    adv = 2 * s * (mh - m0) / m0 * 1e4
    ok = ~np.isnan(mh)
    wavg = lambda x: float(np.average(x[ok], weights=w[ok])) if ok.any() else np.nan
    return {"effective_bps": wavg(eff), "realized_bps": wavg(real),
            "adverse_selection_bps": wavg(adv), "n_trades": int(ok.sum())}


def markouts(trades: pd.DataFrame, feat: pd.DataFrame,
             horizons=(0.5, 1, 2, 5, 10, 30, 60)) -> pd.DataFrame:
    """Signed mid move after trades: how far price keeps going with the aggressor."""
    m0 = trades.mid_before.to_numpy()
    s = trades.sign.to_numpy()
    rows = []
    for h in horizons:
        mh = _mid_at(feat, trades.time.to_numpy() + h)
        x = s * (mh - m0) / m0 * 1e4
        x = x[~np.isnan(x)]
        rows.append({"horizon_s": h, "markout_bps": x.mean() if len(x) else np.nan,
                     "se": x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan})
    return pd.DataFrame(rows)
