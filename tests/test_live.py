import numpy as np

from lob import features, live
from kraken_sim import kraken_messages


def test_checksum_matches_kraken_documentation_example():
    bids = [("45283.5", "0.10000000"), ("45283.4", "1.54582015"), ("45282.1", "0.10000000"),
            ("45281.0", "0.10000000"), ("45280.3", "1.54592586"), ("45279.0", "0.07990000"),
            ("45277.6", "0.03310103"), ("45277.5", "0.30000000"), ("45277.3", "1.54602737"),
            ("45276.6", "0.15445238")]
    asks = [("45285.2", "0.00100000"), ("45286.4", "1.54571953"), ("45286.6", "1.54571109"),
            ("45289.6", "1.54560911"), ("45290.2", "0.15890660"), ("45291.8", "1.54553491"),
            ("45294.7", "0.04454749"), ("45296.1", "0.35380000"), ("45297.5", "0.09945542"),
            ("45299.5", "0.18772827")]
    assert live.kraken_checksum(asks, bids) == 3310070434


def test_book_truncates_to_depth_and_removes_zero_qty():
    b = live.LiveBook(depth=2)
    b.apply("bids", [{"price": "10.0", "qty": "1"}, {"price": "9.9", "qty": "2"}, {"price": "9.8", "qty": "3"}])
    b.truncate()
    assert sorted(b.bids) == [live.Decimal("9.9"), live.Decimal("10.0")]
    b.apply("bids", [{"price": "10.0", "qty": "0"}])
    assert list(b.bids) == [live.Decimal("9.9")]


def test_feed_processes_messages_and_verifies_checksums():
    feed = live.KrakenFeed("BTC/USD", depth=10)
    msgs = kraken_messages(3000)
    for m, t in msgs:
        feed.handle(m, received=t)
    assert feed.stats["checksum_failed"] == 0
    assert feed.stats["checksum_ok"] == feed.rows_recorded > 1000
    snap = feed.snapshot()
    assert snap.book.shape[1] == 40 and len(snap.trades) > 100
    ok = (snap.book[:, 1] > 0) & (snap.book[:, 3] > 0)
    assert (snap.book[ok, 0] > snap.book[ok, 2]).all()


def test_corrupted_update_is_detected():
    feed = live.KrakenFeed("BTC/USD", depth=10)
    msgs = [m for m in kraken_messages(500) if m[0]["channel"] == "book"]
    for m, t in msgs[:50]:
        feed.handle(m, received=t)
    bad = dict(msgs[50][0])
    bad["data"] = [dict(bad["data"][0], checksum="12345")]
    feed.handle(bad, received=msgs[50][1])
    assert feed.stats["checksum_failed"] == 1


def test_ring_buffer_keeps_latest_rows_in_order():
    feed = live.KrakenFeed("BTC/USD", depth=10, max_rows=300)
    for m, t in kraken_messages(2000):
        feed.handle(m, received=t)
    snap = feed.snapshot()
    assert len(snap.times) == 300
    assert (np.diff(snap.times) >= 0).all()


def test_recording_roundtrip_and_research_pipeline(tmp_path=None):
    import tempfile
    from pathlib import Path
    folder = Path(tmp_path or tempfile.mkdtemp())
    feed = live.KrakenFeed("BTC/USD", depth=10)
    for m, t in kraken_messages(3000):
        feed.handle(m, received=t)
    path = live.save_recording(feed.snapshot(), folder)
    snap = live.load_recording(path)
    assert snap.symbol == "BTC/USD" and snap.levels == 10
    feat = features.compute_features(snap.book, snap.times)
    assert np.isclose((feat.spread / feat.spread_ticks).median(), 0.01)
    tr = live.trades_with_mid(snap.trades, feat)
    assert len(tr) > 100 and tr.mid_before.notna().all()
    assert list(live.find_recordings(folder).values()) == [path]


def test_raw_kraken_json_is_parsed_with_exact_digits():
    raw = ('{"channel":"book","type":"snapshot","data":[{"symbol":"BTC/USD","bids":['
           '{"price":45283.5,"qty":0.10000000},{"price":45283.4,"qty":1.54582015},'
           '{"price":45282.1,"qty":0.10000000},{"price":45281.0,"qty":0.10000000},'
           '{"price":45280.3,"qty":1.54592586},{"price":45279.0,"qty":0.07990000},'
           '{"price":45277.6,"qty":0.03310103},{"price":45277.5,"qty":0.30000000},'
           '{"price":45277.3,"qty":1.54602737},{"price":45276.6,"qty":0.15445238}],"asks":['
           '{"price":45285.2,"qty":0.00100000},{"price":45286.4,"qty":1.54571953},'
           '{"price":45286.6,"qty":1.54571109},{"price":45289.6,"qty":1.54560911},'
           '{"price":45290.2,"qty":0.15890660},{"price":45291.8,"qty":1.54553491},'
           '{"price":45294.7,"qty":0.04454749},{"price":45296.1,"qty":0.35380000},'
           '{"price":45297.5,"qty":0.09945542},{"price":45299.5,"qty":0.18772827}],'
           '"checksum":3310070434,"timestamp":"2023-10-06T17:35:55.440295Z"}]}')
    feed = live.KrakenFeed("BTC/USD", depth=10)
    feed._on_raw(None, raw)
    assert feed.stats["checksum_ok"] == 1 and feed.rows_recorded == 1
    t, row = feed.current_row()
    assert np.isclose(row[0], 45285.2 * 10000) and np.isclose(row[3], 0.1)
