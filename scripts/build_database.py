"""Load messages and replayed quotes into DuckDB, then run sql/analytics.sql.

Usage:
    python scripts/build_database.py data/lobster/LOBSTER_SampleFile_AAPL_2012-06-21_5.zip
Requires: pip install duckdb
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from lob import data, features


def split_queries(text: str) -> list[tuple[str, str]]:
    out = []
    for block in re.split(r"^-- name:", text, flags=re.MULTILINE)[1:]:
        name, _, body = block.partition("\n")
        out.append((name.strip(), body.strip().rstrip(";")))
    return out


def main() -> None:
    import duckdb

    ds = data.load_from_args(sys.argv[1:])
    feat = features.compute_features(ds.book, ds.messages["time"].to_numpy())

    messages = ds.messages.rename(columns={"id": "order_id", "dir": "direction"})
    quotes = pd.DataFrame({
        "event": range(len(feat)), "time": feat.time,
        "bid": feat.bid.where(feat.valid), "ask": feat.ask.where(feat.valid),
        "bid_sz": feat.bid_sz.astype("int64"), "ask_sz": feat.ask_sz.astype("int64"),
        "obi_w": feat.obi_w,
    })

    db_path = ROOT / "data" / "orderbook.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute((ROOT / "sql" / "schema.sql").read_text())
    con.execute("DELETE FROM messages")
    con.execute("DELETE FROM quotes")
    con.register("messages_df", messages)
    con.register("quotes_df", quotes)
    con.execute("INSERT INTO messages SELECT time, type, order_id, size, price, direction FROM messages_df")
    con.execute("INSERT INTO quotes SELECT * FROM quotes_df")

    pd.set_option("display.width", 120)
    for name, sql in split_queries((ROOT / "sql" / "analytics.sql").read_text()):
        print(f"\n== {name} ==")
        print(con.execute(sql).df().head(15).to_string(index=False))
    print(f"\nDatabase written to {db_path}")


if __name__ == "__main__":
    main()
