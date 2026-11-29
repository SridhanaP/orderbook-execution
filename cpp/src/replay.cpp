#include "replay.hpp"

namespace lob {

void apply_lobster_message(OrderBook& book, int64_t type, int64_t id,
                           int64_t size, int64_t price, int64_t dir) {
    // For executions, `dir` is the side of the resting order that was hit,
    // which is exactly the book side to reduce.
    const Side side = (dir == 1) ? Side::Bid : Side::Ask;
    switch (type) {
        case 1: book.add(static_cast<OrderId>(id), side, price, size); break;
        case 2:
        case 3:
        case 4: book.reduce(static_cast<OrderId>(id), side, price, size); break;
        default: break;  // hidden executions, crosses and halts leave the visible book unchanged
    }
}

void seed_from_lobster_row(OrderBook& book, const int64_t* row, int levels) {
    book.clear();
    for (int i = 0; i < levels; ++i) {
        const int64_t ask_px = row[4 * i],     ask_sz = row[4 * i + 1];
        const int64_t bid_px = row[4 * i + 2], bid_sz = row[4 * i + 3];
        if (ask_sz > 0 && ask_px != kDummyAsk) book.set_level(Side::Ask, ask_px, ask_sz);
        if (bid_sz > 0 && bid_px != kDummyBid) book.set_level(Side::Bid, bid_px, bid_sz);
    }
}

void write_lobster_row(const OrderBook& book, int levels, int64_t* out) {
    const auto asks = book.depth(Side::Ask, levels);
    const auto bids = book.depth(Side::Bid, levels);
    for (int i = 0; i < levels; ++i) {
        const bool ha = i < static_cast<int>(asks.size());
        const bool hb = i < static_cast<int>(bids.size());
        out[4 * i]     = ha ? asks[i].price : kDummyAsk;
        out[4 * i + 1] = ha ? asks[i].qty   : 0;
        out[4 * i + 2] = hb ? bids[i].price : kDummyBid;
        out[4 * i + 3] = hb ? bids[i].qty   : 0;
    }
}

void replay_lobster(OrderBook& book,
                    const int64_t* type, const int64_t* id, const int64_t* size,
                    const int64_t* price, const int64_t* dir, size_t n,
                    int levels, int64_t* out) {
    const size_t stride = static_cast<size_t>(4 * levels);
    for (size_t k = 0; k < n; ++k) {
        apply_lobster_message(book, type[k], id[k], size[k], price[k], dir[k]);
        write_lobster_row(book, levels, out + k * stride);
    }
}

}  // namespace lob
