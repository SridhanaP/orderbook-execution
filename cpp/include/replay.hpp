#pragma once
// Replays LOBSTER message files through the order book.
// Message types: 1 add, 2 partial cancel, 3 delete, 4 visible execution,
// 5 hidden execution, 6 cross trade, 7 halt. Only 1-4 change the visible book.

#include <cstddef>
#include <cstdint>
#include "order_book.hpp"

namespace lob {

constexpr int64_t kDummyAsk = 9999999999LL;   // LOBSTER empty-level markers
constexpr int64_t kDummyBid = -9999999999LL;

void apply_lobster_message(OrderBook& book, int64_t type, int64_t id,
                           int64_t size, int64_t price, int64_t dir);

void seed_from_lobster_row(OrderBook& book, const int64_t* row, int levels);

void write_lobster_row(const OrderBook& book, int levels, int64_t* out);

// Writes the book after every message into `out` (n rows x 4*levels columns),
// in LOBSTER orderbook layout: ask_px, ask_sz, bid_px, bid_sz per level.
void replay_lobster(OrderBook& book,
                    const int64_t* type, const int64_t* id, const int64_t* size,
                    const int64_t* price, const int64_t* dir, size_t n,
                    int levels, int64_t* out);

}  // namespace lob
