import numpy as np
import pandas as pd

from lob import engine, features
from synthetic_flow import generate_synthetic


def test_ofi_hand_example():
    bid = np.array([10.00, 10.00, 10.01, 10.01])
    ask = np.array([10.02, 10.02, 10.02, 10.01 + 0.02])
    qb = np.array([100.0, 150.0, 80.0, 80.0])
    qa = np.array([200.0, 200.0, 200.0, 50.0])
    e = features.order_flow_imbalance(bid, ask, qb, qa)
    assert e[0] == 0
    assert e[1] == 50          # bid size grew at an unchanged price
    assert e[2] == 80          # bid price improved: new queue counts fully
    assert e[3] == 200         # ask moved up: old ask queue removed (+200)


def test_imbalance_and_microprice():
    row = np.array([[1_000_100, 100, 1_000_000, 300]])
    f = features.compute_features(row, np.array([34_200.0]), depth_levels=1)
    assert np.isclose(f.obi_1[0], 0.5)
    assert np.isclose(f.mid[0], 100.005)
    assert f.microprice[0] > f.mid[0]     # heavier bid pulls the microprice up


def test_trade_sign_convention():
    ds = generate_synthetic(n_events=3_000, seed=2)
    book = engine.replay(ds.messages, None, ds.levels, force_python=True)
    f = features.compute_features(book, ds.messages.time.to_numpy())
    t = features.extract_trades(ds.messages, f)
    buys = t[t.sign == 1]
    assert (buys.price >= buys.mid_before).all()   # buyer-initiated trades hit the ask
