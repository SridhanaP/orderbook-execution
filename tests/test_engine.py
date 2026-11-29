import numpy as np
import pandas as pd
import pytest

from lob import engine
from synthetic_flow import generate_synthetic


def msgs(rows):
    return pd.DataFrame(rows, columns=["type", "id", "size", "price", "dir"])


def test_python_replay_basic():
    m = msgs([
        [1, 1, 100, 1_000_000, 1],
        [1, 2, 50, 1_000_100, -1],
        [4, 2, 20, 1_000_100, -1],
        [5, 9, 10, 1_000_050, 1],     # hidden execution: ignored
        [3, 1, 100, 1_000_000, 1],
    ])
    out = engine.replay(m, levels=1, force_python=True)
    assert out[0].tolist() == [engine.DUMMY_ASK, 0, 1_000_000, 100]
    assert out[2].tolist() == [1_000_100, 30, 1_000_000, 100]
    assert out[3].tolist() == out[2].tolist()
    assert out[4].tolist() == [1_000_100, 30, engine.DUMMY_BID, 0]


def test_seed_row_is_applied():
    seed = np.array([1_000_100, 40, 1_000_000, 60])
    out = engine.replay(msgs([[1, 7, 20, 1_000_000, 1]]), seed, levels=1, force_python=True)
    assert out[0].tolist() == [1_000_100, 40, 1_000_000, 80]


def test_synthetic_book_is_never_crossed():
    ds = generate_synthetic(n_events=5_000, seed=1)
    out = engine.replay(ds.messages, None, ds.levels, force_python=True)
    ok = (out[:, 1] > 0) & (out[:, 3] > 0)
    assert (out[ok, 0] > out[ok, 2]).all()


def test_cpp_matches_python():
    if engine._cpp is None:
        pytest.skip("C++ engine not built")
    ds = generate_synthetic(n_events=20_000, seed=3)
    a = engine.replay(ds.messages, None, ds.levels, force_python=True)
    b = engine.replay(ds.messages, None, ds.levels)
    assert np.array_equal(a, b)
