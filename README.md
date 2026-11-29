# Order Book Dynamics and Optimal Execution

![CI](https://github.com/YOUR-USERNAME/orderbook-execution/actions/workflows/ci.yml/badge.svg)

**Live demo:** _add your Hugging Face / Render link here_

A market microstructure research system connected to a **live exchange order book**
(Kraken, public WebSocket API) and to **historical Nasdaq data** (LOBSTER). It keeps a
verified live copy of the book, measures how liquidity and order flow behave, tests whether
that information lowers execution costs, and includes a C++ order book engine.

## Data sources

| Source | What it is | How the book is verified |
|---|---|---|
| **Live market** | Kraken's level 2 order book and trades for BTC/USD, ETH/USD, SOL/USD, XRP/USD, streamed into the website in real time | CRC32 checksum from the exchange on every update; resync on mismatch |
| **Recorded live sessions** | Live data saved automatically by a GitHub Actions workflow (`record-live.yml`) into `data/live/` | Same checksum, statistics saved with each recording |
| **Historical stocks** | LOBSTER samples of Nasdaq stocks (AAPL, MSFT, …) in `data/lobster/` | Orderbook file is ground truth; C++ engine measured against it |

Live stock order books are sold as paid feeds, so the live source is a crypto exchange,
whose full order books are public. The research code is identical for all three sources.

> **Research question.** Can order book imbalance predict short-term price movements,
> and can that information reduce execution costs?

## What it covers

| Topic | Where |
|---|---|
| Limit order book reconstruction from event-level (L3) data | `cpp/` (C++17, pybind11) |
| Bid-ask spread, market depth, microprice | `src/lob/features.py` |
| Order book imbalance (OBI) and order flow imbalance (OFI) | `src/lob/features.py` |
| Price impact (Cont, Kukanov and Stoikov 2014) | `src/lob/impact.py` |
| Adverse selection: effective vs realized spread, markouts | `src/lob/impact.py` |
| Short-term direction prediction, out of sample | `src/lob/predict.py` |
| TWAP, VWAP and Almgren-Chriss schedules, efficient frontier | `src/lob/execution.py` |
| Event-level execution backtest with OBI timing | `src/lob/execution.py` |
| SQL analytics: VWAP, volume profiles, order lifetimes | `sql/` (DuckDB) |
| Live order book feed with checksum verification and recording | `src/lob/live.py`, `scripts/record_live.py` |
| Interactive website | `app/streamlit_app.py` |

## Architecture

```mermaid
flowchart LR
    K[Kraken live WebSocket<br/>book + trades] --> L[Live book<br/>checksum-verified]
    L --> R[(Recordings<br/>data/live)]
    L --> D
    R --> D
    A[LOBSTER message file] --> B[C++ order book engine<br/>lobcore via pybind11]
    O[LOBSTER orderbook file<br/>true book after every event] --> V{Engine check}
    B --> V
    O --> D[Features<br/>spread, depth, OBI, OFI]
    A --> D
    D --> E[Impact and<br/>adverse selection]
    D --> F[Prediction model]
    D --> G[Execution backtest<br/>TWAP, VWAP, AC, AC + OBI]
    O --> H[(DuckDB<br/>SQL analytics)]
    E & F & G --> I[Streamlit website]
```

LOBSTER's message file only contains events inside the requested price window, so a book
rebuilt from messages alone drifts from the truth. The analysis therefore reads the book
from LOBSTER's orderbook file, and the engine's reconstruction is measured against it
(Engine check tab, `scripts/validate_lobster.py`). If the C++ module isn't compiled,
`src/lob/engine.py` falls back to a pure-Python engine with byte-identical output.

## Quickstart

```bash
git clone https://github.com/YOUR-USERNAME/orderbook-execution.git
cd orderbook-execution
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install ".[app,dev]"                             # compiles the C++ engine
python -c "import lob; print(lob.BACKEND)"           # should print: C++ (lobcore)
streamlit run app/streamlit_app.py
```

Building the C++ engine needs a C++17 compiler and CMake (`sudo apt install build-essential cmake`
on Linux/WSL, `xcode-select --install && brew install cmake` on macOS).

### Tests

```bash
pytest                                                     # Python tests (incl. C++ vs Python equality)
cmake -S . -B build -DBUILD_TESTS=ON -DBUILD_PYTHON=OFF    # C++ tests with GoogleTest
cmake --build build -j && ctest --test-dir build --output-on-failure
```

### Data

Download LOBSTER sample zips (level 5 recommended) from the
[samples page](https://data.lobsterdata.com/info/DataSamples.php) and put them in
`data/lobster/` without unzipping. The website lists them automatically; you can also
upload a zip on the site.

```bash
python scripts/validate_lobster.py data/lobster/LOBSTER_SampleFile_AAPL_2012-06-21_5.zip
python benchmarks/bench_replay.py  data/lobster/LOBSTER_SampleFile_AAPL_2012-06-21_5.zip
python scripts/build_database.py   data/lobster/LOBSTER_SampleFile_AAPL_2012-06-21_5.zip
```

The automated tests use small generated inputs so they can check exact answers; all
research results use real data only.

## Results

> Fill in these tables from the website or the scripts, using the real LOBSTER data.

**Data:** _markets, recording dates and lengths (live), stocks and date (LOBSTER)_

**Order book engine** (`benchmarks/bench_replay.py`)

| Engine | Messages/sec |
|---|---|
| Python | _fill in_ |
| C++ | _fill in_ |

Message-only reconstruction vs LOBSTER's book (`scripts/validate_lobster.py`):
level 1 matches _x%_ of rows, level 5 _y%_.

**Prediction** (mid direction over the next 50 events, chronological split)

| Market | Baseline | OBI only accuracy / AUC | All features accuracy / AUC |
|---|---|---|---|
| BTC/USD (live recording) | _fill in_ | _fill in_ | _fill in_ |
| ETH/USD (live recording) | _fill in_ | _fill in_ | _fill in_ |
| AAPL (LOBSTER) | _fill in_ | _fill in_ | _fill in_ |

**Price impact and adverse selection**: OFI R² _fill in_; effective spread _x_ bps,
of which adverse selection _y_ bps at 5 seconds.

**Execution** (_shares_, _seconds_, _child orders_, 200 random start times):
AC + OBI timing vs Almgren-Chriss: _difference_ bps (p = _p_).

**Answer to the research question:** _two or three sentences, written from the numbers above._

## Method notes

* **OBI** uses the top five levels with weights 1, 1/2, 1/3, …; **OFI** follows
  Cont, Kukanov and Stoikov (2014) at the best quotes.
* **Adverse selection**: effective spread = realized spread + adverse selection,
  measured at a chosen horizon after each trade.
* **Prediction** trains on the first 70% of events and tests on the rest, with a gap of
  one horizon so labels never overlap.
* **Almgren-Chriss** is parameterized by urgency κT; calibration of σ, η and γ is
  deliberately simple and editable in the app.
* **OBI timing**: within each child-order window, a buy executes as soon as imbalance
  signals upward pressure (OBI ≥ threshold), otherwise at the end of the window.
  Sells mirror this.

## Limitations

* Live analysis starts when the website connects, so early results rest on minutes of
  data; use the daily recordings for longer samples. Crypto markets differ from stock
  markets in fees, participants and trading hours.
* Kraken's public feed is level 2 (aggregated price levels), not individual orders.
* The free LOBSTER samples cover one trading day (21 June 2012) for five large stocks.
* The message file only covers events inside LOBSTER's price window, so the engine's
  message-only reconstruction drifts; the analysis uses the orderbook file instead.
* The backtest walks the displayed book; it ignores queue position for passive orders,
  hidden liquidity and the market's reaction to your own trades.
* Backtest start times can overlap, so the paired t-test is approximate.

## Deploying the website

See [docs/DEPLOY.md](docs/DEPLOY.md).

## References

* Almgren, R. and Chriss, N. (2000). Optimal execution of portfolio transactions.
* Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events.
* Cartea, Á., Jaimungal, S. and Penalva, J. (2015). *Algorithmic and High-Frequency Trading*.
* Kraken WebSocket API v2 documentation, docs.kraken.com.
* Huang, R. and Polak, T. (2011). LOBSTER: Limit Order Book System, The Efficient Reconstructor.
  Data: LOBSTER sample files, lobsterdata.com.
