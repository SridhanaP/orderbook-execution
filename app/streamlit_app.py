"""Order Book Lab: interactive website for the research project.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lob import data, engine, execution as ex, features, impact, live, predict, validation

BID = "#1F8A70"
ASK = "#B8483E"
INK = "#1C2733"
ACCENT = "#2F5D8A"
MUTED = "#8A96A3"
STRATEGY_COLORS = {"TWAP": MUTED, "VWAP": "#C9A227", "Almgren-Chriss": ACCENT,
                   "AC + OBI timing": BID}

st.set_page_config(page_title="Order Book Lab", page_icon="📖", layout="wide")


# ------------------------------------------------------------------ helpers
def style(fig: go.Figure, title: str = "", height: int = 380, xtitle: str = "",
          ytitle: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, title=dict(text=title, x=0, font=dict(size=15)),
        margin=dict(l=10, r=10, t=45 if title else 15, b=10),
        font=dict(color=INK), legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
        xaxis_title=xtitle, yaxis_title=ytitle,
    )
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True)


def clock(t) -> pd.Series:
    return pd.to_datetime(np.asarray(t), unit="s")


# ------------------------------------------------------------------ data
DATA_DIR = ROOT / "data" / "lobster"
LIVE_DIR = ROOT / "data" / "live"
MIN_LIVE_ROWS = 1500


def fmt_size(x: float) -> str:
    if x >= 100:
        return f"{x:,.0f}"
    if x >= 1:
        return f"{x:,.2f}"
    return f"{x:.4f}"


def _process_lobster(ds: data.Dataset) -> dict:
    """Book state comes from LOBSTER's orderbook file (the ground truth)."""
    feat = features.add_future_moves(features.compute_features(ds.book, ds.messages["time"].to_numpy()),
                                     horizons=(10, 50, 100))
    return {"name": ds.name, "kind": "lobster", "dataset": ds, "n_events": len(ds.messages),
            "book": ds.book, "feat": feat, "trades": features.extract_trades(ds.messages, feat),
            "levels": ds.levels, "units": "shares", "stats": {}}


def _process_live(snap: live.LiveSnapshot, kind: str) -> dict:
    feat = features.add_future_moves(features.compute_features(snap.book, snap.times),
                                     horizons=(10, 50, 100))
    return {"name": snap.symbol, "kind": kind, "n_events": len(snap.times), "book": snap.book,
            "feat": feat, "trades": live.trades_with_mid(snap.trades, feat), "levels": snap.levels,
            "units": snap.symbol.split("/")[0], "stats": snap.stats, "taken": time.time()}


@st.cache_resource(show_spinner="Connecting to Kraken…")
def get_feed(symbol: str) -> live.KrakenFeed:
    return live.KrakenFeed(symbol).start()


@st.cache_resource(show_spinner="Preparing the data…", max_entries=3)
def get_data(kind: str, ref: str, extra=None) -> dict:
    if kind == "bundled":
        return _process_lobster(data.load_lobster_zip(ref))
    if kind == "upload":
        return _process_lobster(data.load_lobster_zip(extra))
    if kind == "recording":
        return _process_live(live.load_recording(ref), "recording")
    return _process_live(get_feed(ref).snapshot(), "live")  # extra = analysis version


@st.cache_data(show_spinner="Training models…", max_entries=8)
def get_model(key: tuple, horizon: int) -> dict:
    return predict.train_and_evaluate(get_data(*key)["feat"], horizon=horizon)


@st.cache_data(show_spinner="Backtesting execution strategies…", max_entries=16)
def get_backtest(key: tuple, side: int, X: float, T: float, N: int, ac_trades: tuple,
                 threshold: float, runs: int) -> pd.DataFrame:
    d = get_data(*key)
    m = ex.Market.from_replay(d["book"], d["feat"], d["trades"])
    return ex.backtest(m, side, X, T, N, np.array(ac_trades), threshold, runs)


@st.cache_data(show_spinner="Replaying every message through the order book engine…", max_entries=4)
def get_validation(key: tuple) -> dict:
    return validation.validate(get_data(*key)["dataset"])


def depth_figure(row: np.ndarray, units: str, title: str) -> go.Figure:
    ap, asz, bp, bsz = row[0::4] / 1e4, row[1::4], row[2::4] / 1e4, row[3::4]
    ma, mb = asz > 0, bsz > 0
    fig = go.Figure()
    fig.add_bar(x=bp[mb], y=bsz[mb], name="Bids", marker_color=BID)
    fig.add_bar(x=ap[ma], y=asz[ma], name="Asks", marker_color=ASK)
    return style(fig, title, xtitle="Price ($)", ytitle=units.capitalize())


def live_panel(feed: live.KrakenFeed) -> None:
    """Refreshes itself every 2 seconds."""
    s = feed.stats
    c = st.columns(5)
    c[0].metric("Connection", "Live" if s["connected"] else "Connecting…")
    c[1].metric("Book updates collected", f"{feed.rows_recorded:,}")
    c[2].metric("Trades collected", f"{s['trades']:,}")
    checked = s["checksum_ok"] + s["checksum_failed"]
    c[3].metric("Updates verified by checksum", f"{s['checksum_ok'] / checked:.1%}" if checked else "–")
    c[4].metric("Collecting for", f"{(time.time() - s['started']) / 60:.0f} min")
    if s["error"] and not s["connected"]:
        st.warning(f"Connection problem: {s['error']}. Reconnecting automatically.")
    cur = feed.current_row()
    if cur is None:
        st.info("Waiting for the first order book from Kraken…")
        return
    t, row = cur
    a, b = row[0] / 1e4, row[2] / 1e4
    qa, qb = row[1], row[3]
    obi = (qb - qa) / (qb + qa) if qa + qb > 0 else 0.0
    title = (f"{feed.symbol} at {time.strftime('%H:%M:%S', time.gmtime(t))} UTC: "
             f"bid {b:,.2f}, ask {a:,.2f}, best-level imbalance {obi:+.2f}")
    show(depth_figure(row, feed.symbol.split("/")[0], title))


if hasattr(st, "fragment"):
    live_panel = st.fragment(run_every=2)(live_panel)


# ------------------------------------------------------------------ sidebar
feed = None
with st.sidebar:
    st.header("Market data")
    source = st.radio("Source", ["Live market (Kraken)", "Recorded live sessions",
                                 "Historical stocks (LOBSTER)"])
    if source.startswith("Live"):
        symbol = st.selectbox("Market", live.SYMBOLS)
        feed = get_feed(symbol)
        vkey = f"live_version_{symbol}"
        if vkey not in st.session_state:
            st.session_state[vkey] = 0
        if st.button("Analyse the latest data", type="primary"):
            st.session_state[vkey] += 1
        st.caption("Live data keeps arriving in the background. Press the button to rerun "
                   "the research on everything collected so far.")
        key = ("live", symbol, st.session_state[vkey])
    elif source.startswith("Recorded"):
        recs = live.find_recordings(LIVE_DIR)
        if not recs:
            st.info("No recordings yet. On GitHub, open the Actions tab, choose "
                    "\"Record live market data\" and press \"Run workflow\".")
            st.stop()
        choice = st.selectbox("Recording", list(recs))
        key = ("recording", str(recs[choice]), None)
    else:
        bundled = data.find_bundled(DATA_DIR)
        options = list(bundled) + ["Upload a LOBSTER zip file"]
        choice = st.selectbox("Stock and day", options)
        if choice in bundled:
            key = ("bundled", str(bundled[choice]), None)
        else:
            st.caption("Download a sample from lobsterdata.com (Samples page) and upload the "
                       "zip file exactly as downloaded. No need to unzip it.")
            up = st.file_uploader("LOBSTER zip file", type="zip")
            if up is None:
                st.info("Upload a zip file to start.")
                st.stop()
            key = ("upload", up.name, up.getvalue())
    st.divider()
    st.caption("Live data: Kraken public WebSocket API. Historical data: LOBSTER "
               "reconstruction of Nasdaq TotalView-ITCH.")
    st.caption(f"Order book engine: **{engine.BACKEND}**")

if feed is not None and feed.rows_recorded < MIN_LIVE_ROWS:
    st.title("Order book dynamics and optimal execution")
    st.subheader(f"Live: {feed.symbol}")
    live_panel(feed)
    st.info(f"Collecting live data: {feed.rows_recorded:,} of {MIN_LIVE_ROWS:,} book updates needed "
            "before the research tabs open. This usually takes a few minutes. Then press "
            "\"Analyse the latest data\" in the sidebar.")
    st.stop()

try:
    D = get_data(*key)
except (ValueError, OSError) as err:
    st.error(f"Could not load the data: {err}")
    st.stop()
if D["kind"] == "live" and D["n_events"] < MIN_LIVE_ROWS:
    st.session_state[vkey] += 1   # first snapshot was taken too early: take a fresh one
    st.rerun()

feat, book, trades = D["feat"], D["book"], D["trades"]
levels, units = D["levels"], D["units"]
l1 = float(feat.bid_sz.median())

# ------------------------------------------------------------------ header
st.title("Order book dynamics and optimal execution")
st.markdown("Can order book imbalance predict short-term price moves, "
            "and can that information reduce execution costs?")

c = st.columns(5)
c[0].metric("Events" if D["kind"] == "lobster" else "Book updates", f"{D['n_events']:,}")
c[1].metric("Time span", f"{(feat.time.iloc[-1] - feat.time.iloc[0]) / 60:.0f} min")
c[2].metric("Median spread", f"{feat.spread_ticks.median():.2f} ticks")
c[3].metric("Median best-level size", f"{fmt_size(l1)} {units}")
c[4].metric("Trades", f"{len(trades):,}")
if D["kind"] == "lobster":
    st.caption(f"Historical Nasdaq data: {D['name']}, {levels} price levels per side.")
elif D["kind"] == "live":
    st.caption(f"Live Kraken data for {D['name']}, analysed at "
               f"{time.strftime('%H:%M:%S', time.gmtime(D['taken']))} UTC. Times are UTC.")
else:
    st.caption(f"Recorded live Kraken data: {D['name']}. Times are UTC.")

tabs = st.tabs(["Order book", "Spread and depth", "Imbalance and prediction",
                "Impact and adverse selection", "Execution", "Data check", "About"])

# ------------------------------------------------------------------ order book
with tabs[0]:
    if feed is not None:
        st.subheader("Live now")
        live_panel(feed)
        st.subheader("Data being analysed")
    k = st.slider("Book update" if D["kind"] != "lobster" else "Event", 0, len(book) - 1, len(book) // 2)
    row = book[k]
    ap, asz, bp, bsz = row[0::4] / 1e4, row[1::4], row[2::4] / 1e4, row[3::4]
    ma, mb = asz > 0, bsz > 0
    left, right = st.columns([3, 2])
    with left:
        f = feat.iloc[k]
        show(depth_figure(row, units, f"Book after update {k:,}: mid {f.mid:,.4f}, OBI {f.obi_w:+.2f}"))
    with right:
        fig = go.Figure()
        fig.add_scatter(x=bp[mb], y=np.cumsum(bsz[mb]), name="Bids", line=dict(color=BID, shape="hv"),
                        fill="tozeroy")
        fig.add_scatter(x=ap[ma], y=np.cumsum(asz[ma]), name="Asks", line=dict(color=ASK, shape="hv"),
                        fill="tozeroy")
        show(style(fig, "Cumulative depth", xtitle="Price ($)", ytitle=units.capitalize()))

    lo, hi = max(0, k - 1500), min(len(feat), k + 1500)
    w = feat.iloc[lo:hi]
    fig = go.Figure()
    fig.add_scatter(x=clock(w.time), y=w.ask, name="Best ask", line=dict(color=ASK, width=1, shape="hv"))
    fig.add_scatter(x=clock(w.time), y=w.bid, name="Best bid", line=dict(color=BID, width=1, shape="hv"))
    fig.add_scatter(x=clock(w.time), y=w.microprice, name="Microprice", line=dict(color=INK, width=1))
    fig.add_vline(x=clock([feat.time.iloc[k]])[0], line_dash="dot", line_color=MUTED)
    fig.update_xaxes(tickformat="%H:%M:%S")
    show(style(fig, "Quotes around the selected event", height=320, ytitle="Price ($)"))

# ------------------------------------------------------------------ spread & depth
with tabs[1]:
    bins = np.floor(feat.time / 30).astype(np.int64)
    g = feat.groupby(bins).agg(time=("time", "first"), spread_bps=("spread_bps", "mean"),
                               depth_bid=("depth_bid", "mean"), depth_ask=("depth_ask", "mean"))
    left, right = st.columns(2)
    with left:
        counts = feat.spread_ticks.round().value_counts().sort_index()
        fig = go.Figure(go.Bar(x=counts.index, y=counts.values / counts.sum(), marker_color=ACCENT))
        show(style(fig, "How often the spread is 1, 2, 3… ticks", xtitle="Spread (ticks)",
                   ytitle="Share of events"))
    with right:
        fig = go.Figure(go.Scatter(x=clock(g.time), y=g.spread_bps, line=dict(color=ACCENT)))
        fig.update_xaxes(tickformat="%H:%M")
        show(style(fig, "Quoted spread, 30-second average", xtitle="Time", ytitle="bps"))
    fig = go.Figure()
    fig.add_scatter(x=clock(g.time), y=g.depth_bid, name="Bid depth (top 5)", line=dict(color=BID))
    fig.add_scatter(x=clock(g.time), y=g.depth_ask, name="Ask depth (top 5)", line=dict(color=ASK))
    fig.update_xaxes(tickformat="%H:%M")
    show(style(fig, "Market depth", height=320, ytitle=units.capitalize()))

# ------------------------------------------------------------------ imbalance & prediction
with tabs[2]:
    horizon = st.select_slider("Prediction horizon (events ahead)", [10, 50, 100], value=50)
    tbl = features.obi_decile_table(feat, "obi_w", horizon)
    fig = go.Figure(go.Bar(
        x=tbl.bucket, y=tbl.fwd_mean, marker_color=[ASK if v < 0 else BID for v in tbl.fwd_mean],
        error_y=dict(type="data", array=1.96 * tbl.fwd_se, color=MUTED),
        customdata=tbl.signal_mean, hovertemplate="Decile %{x}<br>Mean OBI %{customdata:.2f}"
                                                  "<br>Future move %{y:.3f} ticks<extra></extra>"))
    fig.update_xaxes(dtick=1)
    show(style(fig, f"Average mid move over the next {horizon} events, by imbalance decile",
               xtitle="Order book imbalance decile (1 = most ask-heavy, 10 = most bid-heavy)",
               ytitle="Future mid move (ticks)"))
    gap = tbl.fwd_mean.iloc[-1] - tbl.fwd_mean.iloc[0]
    st.markdown(f"Moving from the most ask-heavy to the most bid-heavy decile changes the "
                f"expected mid move by **{gap:.3f} ticks** over the next {horizon} events. "
                "Error bars are 95% confidence intervals.")

    try:
        R = get_model(key, horizon)
    except ValueError as err:
        st.warning(str(err))
    else:
        st.subheader("Out-of-sample direction prediction")
        st.caption(f"Logistic regression, chronological 70/30 split with a {horizon}-event gap. "
                   f"Only events followed by a non-zero mid move are used "
                   f"({R['n_train']:,} train, {R['n_test']:,} test).")
        c = st.columns(5)
        c[0].metric("Majority-class baseline", f"{R['base_rate']:.1%}")
        c[1].metric("OBI only: accuracy", f"{R['obi_only']['accuracy']:.1%}")
        c[2].metric("OBI only: AUC", f"{R['obi_only']['auc']:.3f}")
        c[3].metric("All features: accuracy", f"{R['full']['accuracy']:.1%}")
        c[4].metric("All features: AUC", f"{R['full']['auc']:.3f}")
        left, right = st.columns(2)
        with left:
            coefs = pd.Series(R["full"]["coefficients"]).sort_values()
            fig = go.Figure(go.Bar(x=coefs.values, y=coefs.index, orientation="h",
                                   marker_color=[ASK if v < 0 else BID for v in coefs.values]))
            show(style(fig, "Standardized coefficients", xtitle="Effect on log-odds of an up move"))
        with right:
            tf = R["test_frame"]
            tf = tf.assign(b=pd.qcut(tf.prob_up.rank(method="first"), 10, labels=False))
            cal = tf.groupby("b").agg(pred=("prob_up", "mean"), real=("y", "mean"))
            fig = go.Figure()
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dot"),
                            name="Perfect calibration")
            fig.add_scatter(x=cal.pred, y=cal.real, mode="lines+markers", line=dict(color=ACCENT),
                            name="Model")
            show(style(fig, "Calibration on the test set", xtitle="Predicted probability of up move",
                       ytitle="Observed frequency"))

# ------------------------------------------------------------------ impact
with tabs[3]:
    bucket = st.select_slider("Aggregation window (seconds)", [0.5, 1.0, 5.0, 10.0], value=1.0)
    g, reg = impact.ofi_regression(feat, bucket)
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_scatter(x=g.ofi, y=g.dmid_ticks, mode="markers", name="Windows",
                        marker=dict(color=ACCENT, size=4, opacity=0.35))
        if np.isfinite(reg["slope"]):
            xs = np.linspace(g.ofi.min(), g.ofi.max(), 50)
            fig.add_scatter(x=xs, y=reg["slope"] * xs + reg["intercept"], name="Linear fit",
                            line=dict(color=INK))
        show(style(fig, f"Price impact of order flow imbalance (R² = {reg['r2']:.2f})",
                   xtitle=f"OFI ({units})", ytitle="Mid change (ticks)"))
    with right:
        st.metric(f"Impact of OFI equal to one typical best-level size ({fmt_size(l1)} {units})",
                  f"{reg['slope'] * l1:.3f} ticks")
        st.metric("R²", f"{reg['r2']:.3f}")
        st.caption("Following Cont, Kukanov and Stoikov (2014): mid-price changes are close to "
                   "linear in order flow imbalance at the best quotes.")

    st.subheader("Adverse selection")
    h = st.select_slider("Horizon after each trade (seconds)", [1, 5, 10, 30, 60], value=5)
    dec = impact.spread_decomposition(trades, feat, h)
    c = st.columns(3)
    c[0].metric("Effective spread", f"{dec['effective_bps']:.3f} bps")
    c[1].metric("Realized spread (liquidity provider keeps)", f"{dec['realized_bps']:.3f} bps")
    c[2].metric("Adverse selection (lost to informed flow)", f"{dec['adverse_selection_bps']:.3f} bps")
    mk = impact.markouts(trades, feat)
    fig = go.Figure(go.Scatter(x=mk.horizon_s, y=mk.markout_bps, mode="lines+markers",
                               line=dict(color=ACCENT),
                               error_y=dict(type="data", array=1.96 * mk.se, color=MUTED)))
    fig.update_xaxes(type="log")
    show(style(fig, "Markouts: how far the mid keeps moving in the aggressor's direction",
               height=320, xtitle="Seconds after trade (log scale)", ytitle="bps"))

# ------------------------------------------------------------------ execution
with tabs[4]:
    st.markdown("Execute a parent order and compare schedules. Costs are implementation "
                "shortfall against the arrival mid, in basis points; lower is better.")
    c = st.columns(4)
    side_label = c[0].radio("Side", ["Buy", "Sell"], horizontal=True)
    side = 1 if side_label == "Buy" else -1
    q0 = float(f"{max(5 * l1, 1e-6):.2g}")
    X = float(c[1].number_input(f"Quantity ({units})", min_value=0.0, value=q0,
                                step=float(f"{q0 / 10:.2g}"), format="%.4f" if q0 < 10 else "%.0f"))
    span = float(feat.time.iloc[-1] - feat.time.iloc[0])
    T0 = int(min(300, max(20, span / 5)) // 10 * 10)
    T = float(c[2].number_input("Horizon (seconds)", 10, 3_600, T0, step=10))
    N = int(c[3].number_input("Child orders", 2, 60, 10))
    c = st.columns(3)
    urgency = c[0].slider("Urgency (κT): 0 = TWAP, higher = front-loaded", 0.0, 12.0, 3.0, 0.5)
    threshold = c[1].slider("OBI threshold for timing", 0.05, 0.8, 0.3, 0.05)
    runs = c[2].slider("Backtest runs", 50, 500, 200, 50)

    cal = ex.calibrate(feat, T, N)
    with st.expander("Almgren-Chriss parameters (calibrated from the data, editable)"):
        e = st.columns(3)
        sigma = e[0].number_input("σ ($ per √s)", value=float(cal["sigma"]), format="%.6f")
        eta = e[1].number_input("η temporary impact", value=float(cal["eta"]), format="%.8f")
        gamma = e[2].number_input("γ permanent impact", value=float(cal["gamma"]), format="%.10f")
    try:
        lam = ex.lam_from_urgency(urgency, T, N, sigma, eta, gamma)
        x_ac, n_ac = ex.almgren_chriss(X, T, N, sigma, eta, gamma, lam)
    except ValueError as err:
        st.error(f"Invalid parameters: {err}")
        st.stop()

    left, right = st.columns(2)
    with left:
        tgrid = np.arange(N + 1) * T / N
        fig = go.Figure()
        fig.add_scatter(x=tgrid, y=X * (1 - tgrid / T), name="TWAP", line=dict(color=MUTED, dash="dot"))
        fig.add_scatter(x=tgrid, y=x_ac, name="Almgren-Chriss", line=dict(color=ACCENT, width=3))
        show(style(fig, f"Remaining shares (λ = {lam:.2e})", xtitle="Seconds", ytitle="Shares"))
    with right:
        fr = ex.efficient_frontier(X, T, N, sigma, eta, gamma, cal["half_spread"])
        E, V = ex.ac_cost_moments(x_ac, n_ac, T, sigma, eta, gamma, cal["half_spread"])
        fig = go.Figure()
        fig.add_scatter(x=fr.std_cost, y=fr.expected_cost, mode="lines", name="Efficient frontier",
                        line=dict(color=INK))
        fig.add_scatter(x=[np.sqrt(V)], y=[E], mode="markers", name="Your schedule",
                        marker=dict(color=BID, size=12))
        show(style(fig, "Cost vs risk trade-off", xtitle="Std. dev. of cost ($)",
                   ytitle="Expected cost ($)"))

    try:
        res = get_backtest(key, side, X, T, N, tuple(np.round(n_ac, 6)), threshold, runs)
    except ValueError as err:
        st.warning(f"{err} Shorten the horizon, or collect more data and press "
                   "\"Analyse the latest data\".")
    else:
        strategies = list(STRATEGY_COLORS)
        summ = pd.DataFrame({
            "Mean cost (bps)": res[strategies].mean(),
            "Std. dev. (bps)": res[strategies].std(),
            "Std. error (bps)": res[strategies].std() / np.sqrt(len(res)),
        })
        left, right = st.columns([3, 2])
        with left:
            fig = go.Figure()
            for s in strategies:
                fig.add_box(y=res[s], name=s, marker_color=STRATEGY_COLORS[s], boxmean=True)
            show(style(fig, f"Implementation shortfall across {len(res)} random start times",
                       ytitle="bps", height=420))
        with right:
            st.dataframe(summ.style.format("{:.3f}"), use_container_width=True)
            t1 = ex.paired_test(res["Almgren-Chriss"], res["AC + OBI timing"])
            t2 = ex.paired_test(res["TWAP"], res["AC + OBI timing"])
            verdict = "cheaper" if t1["mean_diff_bps"] < 0 else "more expensive"
            sig = "statistically significant" if t1["p_value"] < 0.05 else "not statistically significant"
            st.markdown(
                f"Adding OBI timing to Almgren-Chriss is **{abs(t1['mean_diff_bps']):.3f} bps {verdict}** "
                f"on average (t = {t1['t_stat']:.2f}, p = {t1['p_value']:.3f}), which is {sig} "
                f"at the 5% level. Against TWAP the difference is {t2['mean_diff_bps']:+.3f} bps "
                f"(p = {t2['p_value']:.3f}).")
            st.caption("Start times can overlap, so the test is approximate. Fills walk the "
                       "displayed book; your own orders don't move the replayed market.")

# ------------------------------------------------------------------ engine check
with tabs[5]:
    if D["kind"] != "lobster":
        st.markdown("Kraken sends a CRC32 checksum of its top 10 price levels with every update. "
                    "The feed recomputes it from its own copy of the book; a match proves the "
                    "local book is identical to the exchange's. On a mismatch the feed discards "
                    "its book and requests a fresh snapshot.")
        stt = D["stats"]
        c = st.columns(4)
        c[0].metric("Updates verified", f"{stt.get('checksum_ok', 0):,}")
        c[1].metric("Mismatches", f"{stt.get('checksum_failed', 0):,}")
        c[2].metric("Fresh snapshots requested", f"{stt.get('resyncs', 0):,}")
        c[3].metric("Reconnections", f"{stt.get('reconnects', 0):,}")
    else:
        st.markdown("The order book engine rebuilds the book from LOBSTER's message file alone. "
                    "Here it is compared, row by row, with LOBSTER's own orderbook file, which "
                    "is the true state of the market.")
        if st.button("Run the engine on every message"):
            st.session_state["validate_" + str(key[:2])] = True
        if st.session_state.get("validate_" + str(key[:2])):
            v = get_validation(key)
            c = st.columns(3)
            c[0].metric("Engine", v["backend"])
            c[1].metric("Messages replayed", f"{v['messages']:,}")
            c[2].metric("Speed", f"{v['messages'] / v['seconds']:,.0f} per second")
            pl = v["per_level"]
            fig = go.Figure(go.Bar(x=pl.level, y=pl.match_rate * 100, marker_color=ACCENT))
            fig.update_xaxes(dtick=1)
            fig.update_yaxes(range=[0, 100])
            show(style(fig, "Rows where the rebuilt level matches LOBSTER exactly",
                       xtitle="Price level", ytitle="% of rows"))
            st.markdown(
                "LOBSTER's message file only contains events inside the requested price window. "
                "Orders resting outside it are invisible, so a book rebuilt from messages alone "
                "drifts away from the truth, most at the deepest levels. This is why the research "
                "reads the book from the orderbook file.")

# ------------------------------------------------------------------ about
with tabs[6]:
    st.markdown(f"""
### What this project does

The project connects to the live order book of a real exchange (Kraken, through its
public WebSocket API), keeps a verified copy of the book in memory, and records every
update and trade. It also runs on historical Nasdaq data reconstructed by LOBSTER:
every new order, cancellation and execution, plus the state of the book after each event.
A limit order book engine written in C++ (exposed to Python with pybind11) replays the
messages; the Engine check tab measures it against LOBSTER's own book. When the compiled
engine isn't available, a pure-Python engine with identical output is used. This
deployment is running: **{engine.BACKEND}**.

From the books the project measures bid-ask spreads, market depth, order book
imbalance (OBI), order flow imbalance (OFI), price impact and adverse selection, then
asks two questions:

1. **Prediction.** Does imbalance forecast the direction of the next mid-price move?
   Tested out of sample with a chronological split.
2. **Execution.** Does timing child orders with imbalance reduce the cost of an
   Almgren-Chriss schedule? Tested with an event-level backtest against TWAP and VWAP.

### Limitations

Live data starts from the moment the website connects, so early results rest on a few
minutes of data; recordings from the automatic GitHub recorder give longer samples. Crypto
markets trade around the clock and differ from stock markets in fees and participants.
The free LOBSTER samples cover one trading day (21 June 2012). The backtest walks the displayed
book with marketable orders and ignores queue position for passive orders, hidden
liquidity and the market's reaction to your own trades.

### References

Almgren & Chriss (2000), *Optimal execution of portfolio transactions*.
Cont, Kukanov & Stoikov (2014), *The price impact of order book events*.
Cartea, Jaimungal & Penalva (2015), *Algorithmic and High-Frequency Trading*.
""")
