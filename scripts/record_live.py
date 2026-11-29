"""Record live order book data from Kraken and save it to data/live/.

Usage:
    python scripts/record_live.py --symbol BTC/USD --minutes 20

Used by the "Record live market data" GitHub Actions workflow, which runs this on
GitHub's servers and commits the files, so recordings build up in the repository
without running anything on your own computer.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lob import live


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTC/USD")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--out", default=str(ROOT / "data" / "live"))
    args = ap.parse_args()

    feed = live.KrakenFeed(args.symbol, depth=10, max_rows=2_000_000, max_trades=500_000).start()
    end = time.time() + args.minutes * 60
    while time.time() < end:
        time.sleep(30)
        s = feed.stats
        print(f"{time.strftime('%H:%M:%S')} connected={s['connected']} rows={feed.rows_recorded:,} "
              f"trades={s['trades']:,} checksum ok/failed={s['checksum_ok']:,}/{s['checksum_failed']:,}",
              flush=True)
    feed.stop()

    snap = feed.snapshot()
    if len(snap.times) < 100:
        sys.exit(f"Too little data recorded ({len(snap.times)} rows). Last error: {feed.stats['error']}")
    path = live.save_recording(snap, Path(args.out))
    print(f"Saved {len(snap.times):,} book updates and {len(snap.trades):,} trades to {path}")


if __name__ == "__main__":
    main()
