// Python bindings: exposes the C++ engine as the `lobcore` module.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <vector>
#include "order_book.hpp"
#include "replay.hpp"

namespace py = pybind11;
using namespace lob;
using I64Array = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

static py::array_t<int64_t> py_replay(I64Array type, I64Array id, I64Array size,
                                      I64Array price, I64Array dir,
                                      I64Array seed_row, int levels) {
    const py::ssize_t n = type.size();
    if (id.size() != n || size.size() != n || price.size() != n || dir.size() != n)
        throw std::invalid_argument("message arrays must have equal length");
    if (levels <= 0) throw std::invalid_argument("levels must be positive");
    if (seed_row.size() % 4 != 0)
        throw std::invalid_argument("seed_row length must be a multiple of 4");

    OrderBook book;
    if (seed_row.size() > 0)
        seed_from_lobster_row(book, seed_row.data(), static_cast<int>(seed_row.size() / 4));

    py::array_t<int64_t> out(std::vector<py::ssize_t>{n, static_cast<py::ssize_t>(4 * levels)});
    const int64_t *t = type.data(), *i = id.data(), *s = size.data(),
                  *p = price.data(), *d = dir.data();
    int64_t* o = out.mutable_data();
    {
        py::gil_scoped_release release;  // pure C++ loop, no Python objects touched
        replay_lobster(book, t, i, s, p, d, static_cast<size_t>(n), levels, o);
    }
    return out;
}

PYBIND11_MODULE(lobcore, m) {
    m.doc() = "Fast limit order book engine";

    py::enum_<Side>(m, "Side")
        .value("Bid", Side::Bid)
        .value("Ask", Side::Ask);

    py::class_<Level>(m, "Level")
        .def_readonly("price", &Level::price)
        .def_readonly("qty", &Level::qty)
        .def("__repr__", [](const Level& l) {
            return "Level(price=" + std::to_string(l.price) + ", qty=" + std::to_string(l.qty) + ")";
        });

    py::class_<OrderBook>(m, "OrderBook")
        .def(py::init<>())
        .def("add", &OrderBook::add, py::arg("id"), py::arg("side"), py::arg("price"), py::arg("qty"))
        .def("reduce", &OrderBook::reduce, py::arg("id"), py::arg("side"), py::arg("price"), py::arg("qty"))
        .def("set_level", &OrderBook::set_level, py::arg("side"), py::arg("price"), py::arg("qty"))
        .def("clear", &OrderBook::clear)
        .def("best_bid", &OrderBook::best_bid)
        .def("best_ask", &OrderBook::best_ask)
        .def("mid", &OrderBook::mid)
        .def("spread", &OrderBook::spread)
        .def("depth", &OrderBook::depth, py::arg("side"), py::arg("n"))
        .def("volume", &OrderBook::volume, py::arg("side"), py::arg("n"))
        .def("imbalance", &OrderBook::imbalance, py::arg("n") = 1)
        .def("apply_lobster",
             [](OrderBook& b, int64_t type, int64_t id, int64_t size, int64_t price, int64_t dir) {
                 apply_lobster_message(b, type, id, size, price, dir);
             },
             py::arg("type"), py::arg("id"), py::arg("size"), py::arg("price"), py::arg("dir"))
        .def_property_readonly("num_orders", &OrderBook::num_orders);

    m.def("replay", &py_replay,
          py::arg("type"), py::arg("id"), py::arg("size"), py::arg("price"),
          py::arg("dir"), py::arg("seed_row"), py::arg("levels"),
          "Replay LOBSTER messages; returns an (n, 4*levels) int64 array in LOBSTER orderbook format.");
}
