"""Compare the engine's message-only reconstruction with LOBSTER's orderbook file.

Usage:
    python scripts/validate_lobster.py data/lobster/LOBSTER_SampleFile_AAPL_2012-06-21_5.zip
    python scripts/validate_lobster.py MESSAGE.csv ORDERBOOK.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lob import data, validation


def main() -> None:
    ds = data.load_from_args(sys.argv[1:])
    v = validation.validate(ds)
    print(f"{ds.name}\nEngine: {v['backend']}")
    print(f"{v['messages']:,} messages in {v['seconds']:.3f}s "
          f"({v['messages'] / v['seconds'] / 1e6:.2f}M messages/sec)\n")
    print("| Level | Rows matching exactly |\n|---|---|")
    for _, r in v["per_level"].iterrows():
        print(f"| {int(r.level)} | {r.match_rate:.2%} |")
    if v["first_mismatch_row"]:
        print(f"\nFirst mismatch at message {v['first_mismatch_row']:,}.")
    print("\nThe message file only covers events inside LOBSTER's price window, so "
          "orders outside it are invisible and deep levels drift.")


if __name__ == "__main__":
    main()
