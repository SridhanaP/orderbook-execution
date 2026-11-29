#include "order_book.hpp"

namespace lob {
namespace {

template <class Map>
void decrease(Map& m, Price px, Qty qty) {
    auto it = m.find(px);
    if (it == m.end()) return;
    it->second -= qty;
    if (it->second <= 0) m.erase(it);
}

template <class Map>
std::vector<Level> top_levels(const Map& m, int n) {
    std::vector<Level> out;
    out.reserve(n > 0 ? static_cast<size_t>(n) : 0);
    for (auto it = m.begin(); it != m.end() && static_cast<int>(out.size()) < n; ++it)
        out.push_back({it->first, it->second});
    return out;
}

template <class Map>
Qty sum_levels(const Map& m, int n) {
    Qty total = 0;
    int i = 0;
    for (auto it = m.begin(); it != m.end() && i < n; ++it, ++i) total += it->second;
    return total;
}

}  // namespace

void OrderBook::add(OrderId id, Side side, Price px, Qty qty) {
    if (qty <= 0) return;
    if (side == Side::Bid) bids_[px] += qty;
    else                   asks_[px] += qty;
    orders_[id] += qty;
}

void OrderBook::reduce(OrderId id, Side side, Price px, Qty qty) {
    if (qty <= 0) return;
    if (side == Side::Bid) decrease(bids_, px, qty);
    else                   decrease(asks_, px, qty);
    auto it = orders_.find(id);
    if (it != orders_.end()) {
        it->second -= qty;
        if (it->second <= 0) orders_.erase(it);
    }
}

void OrderBook::set_level(Side side, Price px, Qty qty) {
    if (side == Side::Bid) { if (qty > 0) bids_[px] = qty; else bids_.erase(px); }
    else                   { if (qty > 0) asks_[px] = qty; else asks_.erase(px); }
}

void OrderBook::clear() { bids_.clear(); asks_.clear(); orders_.clear(); }

std::optional<Price> OrderBook::best_bid() const {
    if (bids_.empty()) return std::nullopt;
    return bids_.begin()->first;
}

std::optional<Price> OrderBook::best_ask() const {
    if (asks_.empty()) return std::nullopt;
    return asks_.begin()->first;
}

std::optional<double> OrderBook::mid() const {
    auto b = best_bid(), a = best_ask();
    if (!b || !a) return std::nullopt;
    return 0.5 * static_cast<double>(*b + *a);
}

std::optional<Price> OrderBook::spread() const {
    auto b = best_bid(), a = best_ask();
    if (!b || !a) return std::nullopt;
    return *a - *b;
}

std::vector<Level> OrderBook::depth(Side side, int n) const {
    return side == Side::Bid ? top_levels(bids_, n) : top_levels(asks_, n);
}

Qty OrderBook::volume(Side side, int n) const {
    return side == Side::Bid ? sum_levels(bids_, n) : sum_levels(asks_, n);
}

double OrderBook::imbalance(int n) const {
    const double b = static_cast<double>(volume(Side::Bid, n));
    const double a = static_cast<double>(volume(Side::Ask, n));
    return (a + b) > 0 ? (b - a) / (b + a) : 0.0;
}

}  // namespace lob
