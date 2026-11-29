"""Loading real LOBSTER limit order book data.

LOBSTER (lobsterdata.com) reconstructs Nasdaq TotalView-ITCH data into two files
per stock-day:

* a message file: one row per event (time, type, order id, size, price, direction)
* an orderbook file: the book after each event (ask px, ask size, bid px, bid size per level)

Row k of the orderbook file is the book after message k. The message file only
contains events inside the requested price window, so the orderbook file is the
ground truth for the book state; the C++ engine's message-only reconstruction is
measured against it in `lob.validation`.
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MESSAGE_COLS = ["time", "type", "id", "size", "price", "dir"]
PRICE_SCALE = 10_000  # LOBSTER prices are dollars * 10000
_NAME = re.compile(r"(?P<ticker>[A-Z.]+)_(?P<date>\d{4}-\d{2}-\d{2})_\d+_\d+_(?P<kind>message|orderbook)_(?P<levels>\d+)\.csv$")


@dataclass
class Dataset:
    messages: pd.DataFrame        # every event
    book: np.ndarray | None       # orderbook file, aligned row-for-row with messages
    levels: int
    name: str


def describe_filename(filename: str) -> dict | None:
    m = _NAME.search(Path(filename).name)
    return m.groupdict() if m else None


def _read_messages(f) -> pd.DataFrame:
    return pd.read_csv(f, header=None, usecols=range(6), names=MESSAGE_COLS,
                       dtype={"time": "float64", "type": "int64", "id": "int64",
                              "size": "int64", "price": "int64", "dir": "int64"})


def _read_book(f) -> np.ndarray:
    return pd.read_csv(f, header=None, dtype="int64").to_numpy()


def _finish(msg: pd.DataFrame, book: np.ndarray, name: str) -> Dataset:
    if len(msg) != len(book):
        raise ValueError(f"The message file has {len(msg):,} rows but the orderbook file "
                         f"has {len(book):,}. They must come from the same LOBSTER download.")
    if book.shape[1] % 4 != 0:
        raise ValueError("The orderbook file should have 4 columns per price level.")
    return Dataset(msg, book, book.shape[1] // 4, name)


def load_lobster(message_file, orderbook_file, name: str | None = None) -> Dataset:
    """Load a LOBSTER message/orderbook pair from paths or file-like objects."""
    if name is None:
        info = describe_filename(str(getattr(message_file, "name", message_file)))
        name = f"{info['ticker']} {info['date']} (level {info['levels']})" if info else "LOBSTER data"
    return _finish(_read_messages(message_file), _read_book(orderbook_file), name)


def load_lobster_zip(source) -> Dataset:
    """Load a LOBSTER sample zip exactly as downloaded (path, bytes or file-like)."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    with zipfile.ZipFile(source) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        msg_name = next((n for n in names if "_message_" in n), None)
        ob_name = next((n for n in names if "_orderbook_" in n), None)
        if not (msg_name and ob_name):
            raise ValueError("This zip doesn't contain a LOBSTER message file and orderbook file.")
        with z.open(msg_name) as f:
            msg = _read_messages(f)
        with z.open(ob_name) as f:
            book = _read_book(f)
    info = describe_filename(msg_name)
    name = f"{info['ticker']} {info['date']} (level {info['levels']})" if info else Path(msg_name).stem
    return _finish(msg, book, name)


def find_bundled(folder: Path) -> dict[str, Path]:
    """LOBSTER zips stored in the repository (data/lobster/), keyed by a readable name."""
    out = {}
    for p in sorted(Path(folder).glob("*.zip")):
        try:
            with zipfile.ZipFile(p) as z:
                msg = next((n for n in z.namelist() if "_message_" in n), None)
        except zipfile.BadZipFile:
            continue
        info = describe_filename(msg) if msg else None
        label = f"{info['ticker']}, {info['date']}, level {info['levels']}" if info else p.stem
        out[label] = p
    return out


def load_from_args(paths: list[str]) -> Dataset:
    """Command-line helper: one LOBSTER zip, or a message CSV plus an orderbook CSV."""
    if len(paths) == 1 and paths[0].lower().endswith(".zip"):
        return load_lobster_zip(paths[0])
    if len(paths) == 2:
        return load_lobster(paths[0], paths[1])
    raise SystemExit("Give one LOBSTER zip file, or a message CSV and an orderbook CSV.")
