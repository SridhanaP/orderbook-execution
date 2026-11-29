"""Live order book data from Kraken (public WebSocket API v2, no account needed).

The feed keeps a level 2 order book in memory, verifies it against the exchange's
CRC32 checksum after every update, and records the top of the book after each
update plus every trade. Recorded data uses the same layout as LOBSTER orderbook
rows (ask px, ask size, bid px, bid size per level; prices * 10000), so the same
research code runs on live, recorded and historical data.

Docs: https://docs.kraken.com/exchange/api-reference/spot-websocket-v2/book
"""
from __future__ import annotations

import json
import threading
import time
import zlib
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PRICE_SCALE

KRAKEN_URL = "wss://ws.kraken.com/v2"
SYMBOLS = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD"]
DUMMY_ASK = 9_999_999_999.0
DUMMY_BID = -9_999_999_999.0


# ------------------------------------------------------------------ order book
def _checksum_part(price: str, qty: str) -> str:
    p = price.replace(".", "").lstrip("0")
    q = qty.replace(".", "").lstrip("0")
    return p + q


def kraken_checksum(asks: list[tuple[str, str]], bids: list[tuple[str, str]]) -> int:
    """CRC32 over the top 10 asks (low to high) then top 10 bids (high to low)."""
    s = "".join(_checksum_part(p, q) for p, q in asks[:10])
    s += "".join(_checksum_part(p, q) for p, q in bids[:10])
    return zlib.crc32(s.encode()) & 0xFFFFFFFF


class LiveBook:
    """Level 2 book keyed by exact decimal price, keeping the exchange's strings."""

    def __init__(self, depth: int = 10) -> None:
        self.depth = depth
        self.bids: dict[Decimal, tuple[str, str]] = {}
        self.asks: dict[Decimal, tuple[str, str]] = {}

    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()

    def apply(self, side: str, levels: list[dict]) -> None:
        book = self.bids if side == "bids" else self.asks
        for lv in levels:
            p, q = str(lv["price"]), str(lv["qty"])
            key = Decimal(p)
            if Decimal(q) == 0:
                book.pop(key, None)
            else:
                book[key] = (p, q)

    def truncate(self) -> None:
        """Kraken sends no delete for levels pushed beyond the subscribed depth."""
        for book, best_first in ((self.bids, True), (self.asks, False)):
            if len(book) > self.depth:
                for k in sorted(book, reverse=best_first)[self.depth:]:
                    del book[k]

    def sorted_levels(self) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        asks = [self.asks[k] for k in sorted(self.asks)]
        bids = [self.bids[k] for k in sorted(self.bids, reverse=True)]
        return asks, bids

    def checksum(self) -> int:
        asks, bids = self.sorted_levels()
        return kraken_checksum(asks, bids)

    def row(self, levels: int) -> np.ndarray:
        """Top `levels` per side in LOBSTER layout (prices * 10000, sizes as floats)."""
        asks, bids = self.sorted_levels()
        out = np.empty(4 * levels)
        for i in range(levels):
            if i < len(asks):
                out[4 * i] = float(asks[i][0]) * PRICE_SCALE
                out[4 * i + 1] = float(asks[i][1])
            else:
                out[4 * i], out[4 * i + 1] = DUMMY_ASK, 0.0
            if i < len(bids):
                out[4 * i + 2] = float(bids[i][0]) * PRICE_SCALE
                out[4 * i + 3] = float(bids[i][1])
            else:
                out[4 * i + 2], out[4 * i + 3] = DUMMY_BID, 0.0
        return out


# ------------------------------------------------------------------ recorder
@dataclass
class LiveSnapshot:
    symbol: str
    times: np.ndarray        # unix seconds, one per book update
    book: np.ndarray         # (n, 4*levels) LOBSTER layout
    trades: pd.DataFrame     # time, price, size, sign (+1 buyer-initiated)
    levels: int
    stats: dict


class KrakenFeed:
    """Background WebSocket connection that keeps and records a live order book.

    Rows are kept in a fixed-size ring buffer, so memory stays bounded however long
    the feed runs.
    """

    def __init__(self, symbol: str = "BTC/USD", depth: int = 10, max_rows: int = 150_000,
                 max_trades: int = 100_000) -> None:
        self.symbol = symbol
        self.depth = depth
        self.book = LiveBook(depth)
        self._lock = threading.Lock()
        self._rows = np.empty((max_rows, 1 + 4 * depth))
        self._n_rows = 0
        self._trades = np.empty((max_trades, 4))
        self._n_trades = 0
        self.stats = {"connected": False, "book_messages": 0, "trades": 0,
                      "checksum_ok": 0, "checksum_failed": 0, "resyncs": 0,
                      "reconnects": 0, "started": time.time(), "last_message": None,
                      "error": None}
        self._synced = False
        self._last_resync = 0.0
        self._ws = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------------- lifecycle
    def start(self) -> "KrakenFeed":
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name=f"kraken-{self.symbol}")
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass

    def _run(self) -> None:
        import websocket  # websocket-client

        backoff = 1.0
        while not self._stop.is_set():
            self._ws = websocket.WebSocketApp(
                KRAKEN_URL, on_open=self._on_open, on_message=self._on_raw,
                on_error=self._on_error, on_close=self._on_close)
            self._ws.run_forever(ping_interval=20, ping_timeout=10)
            if self._stop.is_set():
                break
            self.stats["reconnects"] += 1
            time.sleep(backoff)
            backoff = min(backoff * 2, 30.0)

    # ---------------- websocket callbacks
    def _subscribe(self, ws) -> None:
        ws.send(json.dumps({"method": "subscribe", "params": {
            "channel": "book", "symbol": [self.symbol], "depth": self.depth}}))
        ws.send(json.dumps({"method": "subscribe", "params": {
            "channel": "trade", "symbol": [self.symbol], "snapshot": False}}))

    def _on_open(self, ws) -> None:
        self.stats["connected"] = True
        self.stats["error"] = None
        self._synced = False
        self._subscribe(ws)

    def _on_error(self, ws, err) -> None:
        self.stats["error"] = str(err)

    def _on_close(self, ws, *args) -> None:
        self.stats["connected"] = False

    def _on_raw(self, ws, raw: str) -> None:
        # Parse numbers as strings so the checksum sees the exchange's exact digits.
        self.handle(json.loads(raw, parse_float=str, parse_int=str), received=time.time())

    # ---------------- message handling (also used directly by tests)
    def handle(self, msg: dict, received: float | None = None) -> None:
        received = time.time() if received is None else received
        channel = msg.get("channel")
        if channel == "book":
            self._handle_book(msg, received)
        elif channel == "trade":
            self._handle_trades(msg, received)

    def _handle_book(self, msg: dict, t: float) -> None:
        kind = msg.get("type")
        for d in msg.get("data", []):
            if kind == "snapshot":
                self.book.clear()
                self._synced = True
            elif not self._synced:
                continue  # wait for a snapshot after a resync
            self.book.apply("bids", d.get("bids", []))
            self.book.apply("asks", d.get("asks", []))
            self.book.truncate()
            self.stats["book_messages"] += 1
            self.stats["last_message"] = t
            expected = d.get("checksum")
            if expected is not None:
                if self.book.checksum() == int(expected):
                    self.stats["checksum_ok"] += 1
                else:
                    self.stats["checksum_failed"] += 1
                    self._resync()
                    continue
            self._record_row(t)

    def _handle_trades(self, msg: dict, t: float) -> None:
        with self._lock:
            for d in msg.get("data", []):
                i = self._n_trades % len(self._trades)
                self._trades[i] = (t, float(d["price"]), float(d["qty"]),
                                   1.0 if d.get("side") == "buy" else -1.0)
                self._n_trades += 1
        self.stats["trades"] = self._n_trades

    def _record_row(self, t: float) -> None:
        row = self.book.row(self.depth)
        with self._lock:
            i = self._n_rows % len(self._rows)
            self._rows[i, 0] = t
            self._rows[i, 1:] = row
            self._n_rows += 1

    def _resync(self) -> None:
        """Checksum mismatch: request a fresh snapshot (at most every 10 seconds)."""
        self._synced = False
        now = time.time()
        if self._ws is None or now - self._last_resync < 10:
            return
        self._last_resync = now
        self.stats["resyncs"] += 1
        try:
            self._ws.send(json.dumps({"method": "unsubscribe", "params": {
                "channel": "book", "symbol": [self.symbol], "depth": self.depth}}))
            self._ws.send(json.dumps({"method": "subscribe", "params": {
                "channel": "book", "symbol": [self.symbol], "depth": self.depth}}))
        except Exception as err:  # connection dropping: the reconnect loop takes over
            self.stats["error"] = str(err)

    # ---------------- reading the recording
    @staticmethod
    def _ordered(buf: np.ndarray, n: int) -> np.ndarray:
        cap = len(buf)
        if n <= cap:
            return buf[:n].copy()
        start = n % cap
        return np.concatenate([buf[start:], buf[:start]])

    @property
    def rows_recorded(self) -> int:
        return min(self._n_rows, len(self._rows))

    def current_row(self) -> tuple[float, np.ndarray] | None:
        with self._lock:
            if self._n_rows == 0:
                return None
            i = (self._n_rows - 1) % len(self._rows)
            return self._rows[i, 0], self._rows[i, 1:].copy()

    def snapshot(self) -> LiveSnapshot:
        with self._lock:
            rows = self._ordered(self._rows, self._n_rows)
            trades = self._ordered(self._trades, self._n_trades)
        tr = pd.DataFrame(trades, columns=["time", "price", "size", "sign"])
        return LiveSnapshot(self.symbol, rows[:, 0], rows[:, 1:], tr, self.depth, dict(self.stats))


# ------------------------------------------------------------------ files
def save_recording(snap: LiveSnapshot, folder: Path) -> Path:
    """Write <SYMBOL>_<UTC time>_book.csv.gz, _trades.csv.gz and _meta.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H%MZ", time.gmtime(snap.times[0] if len(snap.times) else time.time()))
    stem = folder / f"{snap.symbol.replace('/', '-')}_{stamp}"
    cols = [f"{k}{i}" for i in range(1, snap.levels + 1) for k in ("ask_px", "ask_sz", "bid_px", "bid_sz")]
    book = pd.DataFrame(snap.book, columns=cols)
    book.insert(0, "time", snap.times)
    book.to_csv(f"{stem}_book.csv.gz", index=False, float_format="%.10g")
    snap.trades.to_csv(f"{stem}_trades.csv.gz", index=False, float_format="%.10g")
    meta = {k: v for k, v in snap.stats.items() if isinstance(v, (int, float, str, bool)) or v is None}
    meta.update({"symbol": snap.symbol, "levels": snap.levels, "rows": int(len(snap.times))})
    Path(f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))
    return Path(f"{stem}_book.csv.gz")


def load_recording(book_path: Path) -> LiveSnapshot:
    book_path = Path(book_path)
    stem = str(book_path).removesuffix("_book.csv.gz")
    book = pd.read_csv(book_path)
    trades = pd.read_csv(f"{stem}_trades.csv.gz")
    meta_path = Path(f"{stem}_meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    levels = (book.shape[1] - 1) // 4
    symbol = meta.get("symbol", book_path.name.split("_")[0].replace("-", "/"))
    return LiveSnapshot(symbol, book["time"].to_numpy(), book.iloc[:, 1:].to_numpy(),
                        trades, levels, meta)


def find_recordings(folder: Path) -> dict[str, Path]:
    out = {}
    for p in sorted(Path(folder).glob("*_book.csv.gz"), reverse=True):
        sym, stamp = p.name.split("_")[:2]
        out[f"{sym.replace('-', '/')}, recorded {stamp.replace('T', ' ')} UTC"] = p
    return out


def trades_with_mid(trades: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Attach the mid just before each trade (for spreads and markouts)."""
    if trades.empty:
        return trades.assign(mid_before=pd.Series(dtype=float))
    idx = np.searchsorted(feat.time.to_numpy(), trades.time.to_numpy(), side="right") - 1
    ok = idx >= 0
    out = trades.loc[ok].copy()
    out["mid_before"] = feat.mid.to_numpy()[idx[ok]]
    return out.dropna().reset_index(drop=True)
