import numpy as np
import pytest

lobcore = pytest.importorskip("lobcore")
Side = lobcore.Side


def test_basic_book():
    b = lobcore.OrderBook()
    b.add(1, Side.Bid, 100, 10)
    b.add(2, Side.Ask, 102, 30)
    assert b.best_bid() == 100
    assert b.best_ask() == 102
    assert b.spread() == 2
    assert abs(b.imbalance(1) - (10 - 30) / 40) < 1e-12


def test_empty_book_returns_none():
    b = lobcore.OrderBook()
    assert b.best_bid() is None and b.mid() is None


def test_replay_shape_and_values():
    m = np.array([
        [1, 1, 100, 1_000_000, 1],
        [1, 2, 50, 1_000_100, -1],
        [3, 1, 100, 1_000_000, 1],
    ], dtype=np.int64)
    out = lobcore.replay(*m.T, np.array([], dtype=np.int64), 1)
    assert out.shape == (3, 4)
    assert out[1].tolist() == [1_000_100, 50, 1_000_000, 100]
    assert out[2][3] == 0


def test_replay_rejects_mismatched_lengths():
    a = np.zeros(3, dtype=np.int64)
    with pytest.raises(ValueError):
        lobcore.replay(a, a, a, a, np.zeros(2, dtype=np.int64), np.array([], dtype=np.int64), 1)
