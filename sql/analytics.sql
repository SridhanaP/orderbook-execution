-- Microstructure analytics. Each query starts with a "-- name:" line so
-- scripts/build_database.py can run and label them individually.

-- name: message_mix
SELECT type,
       COUNT(*)                                        AS n,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM messages
GROUP BY type
ORDER BY type;

-- name: vwap_by_minute
SELECT CAST(FLOOR(time / 60) AS BIGINT)    AS minute,
       SUM(price * size) / SUM(size)        AS vwap,
       SUM(size)                            AS volume,
       1.0 * SUM(sign * size) / SUM(size)   AS trade_imbalance,
       COUNT(*)                             AS n_trades
FROM trades
GROUP BY 1
ORDER BY 1;

-- name: volume_profile_5min
-- Share of volume in each 5-minute bucket: the input to a VWAP schedule.
SELECT CAST(FLOOR(time / 300) AS BIGINT)                          AS bucket,
       SUM(size)                                                  AS volume,
       1.0 * SUM(size) / SUM(SUM(size)) OVER ()                   AS volume_share
FROM trades
GROUP BY 1
ORDER BY 1;

-- name: spread_summary
SELECT COUNT(*)                           AS events,
       AVG((ask - bid) / ((ask + bid) / 2) * 10000) AS mean_spread_bps,
       MEDIAN(ask - bid)                  AS median_spread,
       MIN(ask - bid)                     AS min_spread,
       MAX(ask - bid)                     AS max_spread,
       AVG(bid_sz)                        AS mean_bid_size,
       AVG(ask_sz)                        AS mean_ask_size
FROM quotes
WHERE bid IS NOT NULL AND ask IS NOT NULL;

-- name: order_lifetimes
-- How long limit orders rest before they are fully cancelled or executed.
WITH adds AS (
    SELECT order_id, MIN(time) AS t_add, MAX(size) AS size_added
    FROM messages WHERE type = 1 GROUP BY order_id
),
ends AS (
    SELECT order_id,
           MAX(time)                                         AS t_end,
           SUM(CASE WHEN type = 4 THEN size ELSE 0 END)      AS executed
    FROM messages WHERE type IN (2, 3, 4) GROUP BY order_id
)
SELECT COUNT(*)                                              AS orders,
       MEDIAN(e.t_end - a.t_add)                             AS median_lifetime_s,
       AVG(e.t_end - a.t_add)                                AS mean_lifetime_s,
       AVG(CASE WHEN e.executed > 0 THEN 1.0 ELSE 0.0 END)   AS share_with_fill
FROM adds a
JOIN ends e USING (order_id);

-- name: imbalance_buckets
-- Next-event mid change grouped by imbalance bucket, computed in SQL with window functions.
WITH q AS (
    SELECT time, obi_w, (bid + ask) / 2 AS mid,
           LEAD((bid + ask) / 2, 50) OVER (ORDER BY event) AS mid_fwd
    FROM quotes
    WHERE bid IS NOT NULL AND ask IS NOT NULL
)
SELECT CAST(FLOOR((obi_w + 1) * 5) AS BIGINT) AS obi_bucket,   -- 0 (ask-heavy) .. 10 (bid-heavy)
       COUNT(*)                               AS n,
       AVG(mid_fwd - mid)                     AS mean_fwd_move
FROM q
WHERE mid_fwd IS NOT NULL
GROUP BY 1
ORDER BY 1;
