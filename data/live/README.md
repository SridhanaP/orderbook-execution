# Live recordings

Recordings of the live Kraken order book, saved automatically by the
"Record live market data" workflow (GitHub → Actions tab). Each recording has three files:

* `*_book.csv.gz`: the top 10 price levels per side after every book update
* `*_trades.csv.gz`: every trade (time, price, size, +1 buyer-initiated / -1 seller-initiated)
* `*_meta.json`: connection and checksum statistics

The website lists recordings under "Recorded live sessions".
