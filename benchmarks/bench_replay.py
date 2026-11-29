"""Benchmark the C++ engine against the pure-Python engine on real LOBSTER messages.

Usage:
    python benchmarks/bench_replay.py data/lobster/LOBSTER_SampleFile_AAPL_2012-06-21_5.zip
Prints a Markdown table for the README.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from lob import data, engine


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main() -> None:
    ds = data.load_from_args(sys.argv[1:])
    msgs, seed = ds.messages.iloc[1:], ds.book[0]
    n = len(msgs)
    print(f"{ds.name}: {n:,} messages\n")
    py_out, t_py = timed(lambda: engine.replay(msgs, seed, ds.levels, force_python=True))
    print("| Engine | Time (s) | Messages/sec |\n|---|---|---|")
    print(f"| Python | {t_py:.3f} | {n / t_py:,.0f} |")
    if engine._cpp is None:
        print("\nC++ engine not built. Run `pip install .` first.")
        return
    cpp_out, t_cpp = timed(lambda: engine.replay(msgs, seed, ds.levels))
    print(f"| C++ | {t_cpp:.3f} | {n / t_cpp:,.0f} |")
    print(f"\nSpeedup: {t_py / t_cpp:.1f}x")
    assert np.array_equal(py_out, cpp_out), "C++ and Python engines disagree!"
    print("Outputs identical: yes")


if __name__ == "__main__":
    main()
