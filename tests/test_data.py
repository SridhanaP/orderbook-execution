import io
import zipfile

import numpy as np

from lob import data, engine, validation
from synthetic_flow import generate_synthetic


def make_lobster_zip(n_events=3_000, levels=5) -> bytes:
    """Build a zip laid out exactly like a LOBSTER sample download."""
    ds = generate_synthetic(n_events=n_events, seed=4, levels=levels)
    book = engine.replay(ds.messages, None, levels, force_python=True)
    stem = "TEST_2012-06-21_34200000_57600000"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{stem}_message_{levels}.csv", ds.messages.to_csv(header=False, index=False))
        ob = io.StringIO()
        np.savetxt(ob, book, fmt="%d", delimiter=",")
        z.writestr(f"{stem}_orderbook_{levels}.csv", ob.getvalue())
    return buf.getvalue()


def test_load_zip():
    ds = data.load_lobster_zip(make_lobster_zip())
    assert ds.levels == 5
    assert len(ds.messages) == len(ds.book) == 3_000
    assert ds.name == "TEST 2012-06-21 (level 5)"


def test_filename_parsing():
    info = data.describe_filename("AAPL_2012-06-21_34200000_57600000_message_10.csv")
    assert info == {"ticker": "AAPL", "date": "2012-06-21", "kind": "message", "levels": "10"}


def test_validation_on_consistent_files_is_perfect():
    ds = data.load_lobster_zip(make_lobster_zip())
    v = validation.validate(ds)
    assert (v["per_level"].match_rate == 1.0).all()
    assert v["first_mismatch_row"] is None
