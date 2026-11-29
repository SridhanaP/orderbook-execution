#include <gtest/gtest.h>
#include "order_book.hpp"
#include "replay.hpp"

using namespace lob;

TEST(OrderBook, EmptyBookHasNoPrices) {
    OrderBook b;
    EXPECT_FALSE(b.best_bid().has_value());
    EXPECT_FALSE(b.best_ask().has_value());
    EXPECT_DOUBLE_EQ(b.imbalance(1), 0.0);
}

TEST(OrderBook, BestPricesAndSpread) {
    OrderBook b;
    b.add(1, Side::Bid, 100, 10);
    b.add(2, Side::Bid, 101, 5);
    b.add(3, Side::Ask, 103, 7);
    b.add(4, Side::Ask, 102, 4);
    EXPECT_EQ(*b.best_bid(), 101);
    EXPECT_EQ(*b.best_ask(), 102);
    EXPECT_EQ(*b.spread(), 1);
    EXPECT_DOUBLE_EQ(*b.mid(), 101.5);
}

TEST(OrderBook, SamePriceAggregates) {
    OrderBook b;
    b.add(1, Side::Bid, 100, 10);
    b.add(2, Side::Bid, 100, 15);
    auto d = b.depth(Side::Bid, 1);
    ASSERT_EQ(d.size(), 1u);
    EXPECT_EQ(d[0].qty, 25);
}

TEST(OrderBook, PartialCancelThenFullDeleteRemovesLevel) {
    OrderBook b;
    b.add(1, Side::Ask, 105, 10);
    b.reduce(1, Side::Ask, 105, 4);
    EXPECT_EQ(b.depth(Side::Ask, 1)[0].qty, 6);
    b.reduce(1, Side::Ask, 105, 6);
    EXPECT_FALSE(b.best_ask().has_value());
    EXPECT_EQ(b.num_orders(), 0u);
}

TEST(OrderBook, DepthIsSortedBestFirst) {
    OrderBook b;
    b.add(1, Side::Bid, 98, 1);
    b.add(2, Side::Bid, 100, 1);
    b.add(3, Side::Bid, 99, 1);
    auto d = b.depth(Side::Bid, 3);
    EXPECT_EQ(d[0].price, 100);
    EXPECT_EQ(d[1].price, 99);
    EXPECT_EQ(d[2].price, 98);
}

TEST(OrderBook, ImbalanceMultiLevel) {
    OrderBook b;
    b.add(1, Side::Bid, 100, 30);
    b.add(2, Side::Bid, 99, 30);
    b.add(3, Side::Ask, 101, 20);
    EXPECT_DOUBLE_EQ(b.imbalance(1), (30.0 - 20.0) / 50.0);
    EXPECT_DOUBLE_EQ(b.imbalance(2), (60.0 - 20.0) / 80.0);
}

TEST(OrderBook, ReduceUnknownPriceIsSafe) {
    OrderBook b;
    b.reduce(99, Side::Bid, 50, 10);
    EXPECT_FALSE(b.best_bid().has_value());
}

TEST(Replay, LobsterMessagesProduceExpectedRow) {
    OrderBook b;
    apply_lobster_message(b, 1, 1, 100, 1000000, 1);   // buy limit
    apply_lobster_message(b, 1, 2, 50, 1000100, -1);   // sell limit
    apply_lobster_message(b, 4, 2, 20, 1000100, -1);   // execution against the ask
    apply_lobster_message(b, 5, 9, 10, 1000050, 1);    // hidden execution: ignored
    int64_t row[8];
    write_lobster_row(b, 2, row);
    EXPECT_EQ(row[0], 1000100); EXPECT_EQ(row[1], 30);
    EXPECT_EQ(row[2], 1000000); EXPECT_EQ(row[3], 100);
    EXPECT_EQ(row[4], kDummyAsk); EXPECT_EQ(row[5], 0);
    EXPECT_EQ(row[6], kDummyBid); EXPECT_EQ(row[7], 0);
}

TEST(Replay, SeedThenReplay) {
    OrderBook b;
    const int64_t seed[4] = {1000100, 40, 1000000, 60};
    seed_from_lobster_row(b, seed, 1);
    const int64_t type[2] = {1, 3}, id[2] = {7, 7}, size[2] = {20, 20},
                  price[2] = {1000000, 1000000}, dir[2] = {1, 1};
    int64_t out[8];
    replay_lobster(b, type, id, size, price, dir, 2, 1, out);
    EXPECT_EQ(out[3], 80);  // after add
    EXPECT_EQ(out[7], 60);  // after delete
}
