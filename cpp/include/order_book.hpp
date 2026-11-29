#pragma once
// Limit order book aggregated by price level.
// Prices are integer ticks (LOBSTER convention: dollars * 10000), never doubles.

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace lob {

using Price   = int64_t;
using Qty     = int64_t;
using OrderId = uint64_t;

enum class Side : int8_t { Bid = 1, Ask = -1 };

struct Level {
    Price price;
    Qty   qty;
};

class OrderBook {
public:
    void add(OrderId id, Side side, Price px, Qty qty);
    void reduce(OrderId id, Side side, Price px, Qty qty);  // cancel, delete, execute
    void set_level(Side side, Price px, Qty qty);           // seed from a snapshot
    void clear();

    std::optional<Price>  best_bid() const;
    std::optional<Price>  best_ask() const;
    std::optional<double> mid() const;
    std::optional<Price>  spread() const;

    std::vector<Level> depth(Side side, int n) const;
    Qty    volume(Side side, int n) const;
    double imbalance(int n = 1) const;

    size_t num_orders() const { return orders_.size(); }

private:
    std::map<Price, Qty, std::greater<Price>> bids_;  // best (highest) first
    std::map<Price, Qty> asks_;                       // best (lowest) first
    std::unordered_map<OrderId, Qty> orders_;
};

}  // namespace lob
