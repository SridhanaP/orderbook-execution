-- Schema for event-level order book data (DuckDB).
-- Prices are stored as integer ticks (dollars * 10000), exactly as LOBSTER provides them.

CREATE TABLE IF NOT EXISTS messages (
    time       DOUBLE,     -- seconds after midnight
    type       INTEGER,    -- 1 add, 2 partial cancel, 3 delete, 4 visible exec, 5 hidden exec, 6 cross, 7 halt
    order_id   BIGINT,
    size       BIGINT,
    price      BIGINT,
    direction  INTEGER     -- 1 buy limit order, -1 sell limit order
);

-- Best quotes after every event, produced by the C++ replay.
CREATE TABLE IF NOT EXISTS quotes (
    event      BIGINT,
    time       DOUBLE,
    bid        DOUBLE,
    ask        DOUBLE,
    bid_sz     BIGINT,
    ask_sz     BIGINT,
    obi_w      DOUBLE
);

-- Executions with the aggressor's sign. A resting buy being hit (direction = 1)
-- is a seller-initiated trade, so sign = -direction.
CREATE OR REPLACE VIEW trades AS
SELECT time,
       price / 10000.0 AS price,
       size,
       -direction      AS sign
FROM messages
WHERE type = 4;
