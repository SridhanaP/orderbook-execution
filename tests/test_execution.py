import numpy as np

from lob import execution as ex


def test_zero_risk_aversion_is_twap():
    x, n = ex.almgren_chriss(1000, 100, 10, sigma=0.01, eta=1e-4, gamma=1e-7, lam=0.0)
    assert np.allclose(n, 100)


def test_trajectory_sums_and_front_loads():
    x, n = ex.almgren_chriss(1000, 100, 10, sigma=0.01, eta=1e-4, gamma=1e-7, lam=1e-3)
    assert np.isclose(n.sum(), 1000)
    assert np.isclose(x[-1], 0, atol=1e-9)
    assert (np.diff(n) < 0).all()


def test_urgency_maps_to_lambda():
    T, N, s, eta, g = 300, 10, 0.005, 1e-4, 1e-7
    lam = ex.lam_from_urgency(4.0, T, N, s, eta, g)
    x, _ = ex.almgren_chriss(1000, T, N, s, eta, g, lam)
    kappa = 4.0 / T
    expected = 1000 * np.sinh(kappa * (T - np.arange(N + 1) * T / N)) / np.sinh(kappa * T)
    assert np.allclose(x, expected)


def test_frontier_trades_cost_for_risk():
    fr = ex.efficient_frontier(1000, 300, 10, 0.005, 1e-4, 1e-7)
    assert fr.expected_cost.is_monotonic_increasing
    assert fr.std_cost.is_monotonic_decreasing


def test_walk_book():
    px = np.array([10.00, 10.01, 10.02])
    sz = np.array([100.0, 100.0, 100.0])
    assert np.isclose(ex.walk_book(px, sz, 150, 0.01, +1), (100 * 10.00 + 50 * 10.01) / 150)
    assert np.isclose(ex.walk_book(px, sz, 400, 0.01, +1),
                      (1000 + 1001 + 1002 + 100 * 10.03) / 400)
