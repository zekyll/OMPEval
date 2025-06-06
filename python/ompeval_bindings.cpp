#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/chrono.h>
#include "HandEvaluator.h"
#include "EquityCalculator.h"
#include "CardRange.h"
#include "Hand.h"

namespace py = pybind11;
using namespace omp;

PYBIND11_MODULE(ompeval_py, m) {
    m.doc() = "OMPEval Python bindings - Fast poker hand evaluation and equity calculation";

    // Hand class
    py::class_<Hand>(m, "Hand")
        .def(py::init<>())
        .def(py::init<unsigned>())
        .def_static("empty", &Hand::empty)
        .def("count", &Hand::count)
        .def("suit_count", &Hand::suitCount)
        .def("has_flush", &Hand::hasFlush)
        .def("rank_key", &Hand::rankKey)
        .def("flush_key", &Hand::flushKey)
        .def("__add__", [](const Hand& a, const Hand& b) { return a + b; })
        .def("__iadd__", [](Hand& a, const Hand& b) { return a += b; })
        .def("__sub__", [](const Hand& a, const Hand& b) { return a - b; })
        .def("__isub__", [](Hand& a, const Hand& b) { return a -= b; })
        .def("__repr__", [](const Hand& h) {
            return "<Hand count=" + std::to_string(h.count()) + ">";
        });

    // HandEvaluator class
    py::class_<HandEvaluator>(m, "HandEvaluator")
        .def(py::init<>())
        .def("evaluate", [](const HandEvaluator& self, const Hand& hand) {
            return self.evaluate(hand);
        }, py::arg("hand"), "Evaluate a hand and return ranking (higher is better)")
        .def("get_rank", [](const HandEvaluator& self, const Hand& h) {
            return self.evaluate(h) >> 12; // Hand category
        }, py::arg("hand"), "Get hand rank category (0=high card, 1=pair, 2=two pair, etc.)")
        .def("get_rank_strength", [](const HandEvaluator& self, const Hand& h) {
            return self.evaluate(h) & 4095; // Strength within category
        }, py::arg("hand"), "Get strength within hand rank category");

    // EquityCalculator Results
    py::class_<EquityCalculator::Results>(m, "EquityResults")
        .def_property_readonly("equity", [](const EquityCalculator::Results& r) {
            return std::vector<double>(r.equity, r.equity + r.players);
        })
        .def_property_readonly("wins", [](const EquityCalculator::Results& r) {
            return std::vector<uint64_t>(r.wins, r.wins + r.players);
        })
        .def_property_readonly("ties", [](const EquityCalculator::Results& r) {
            return std::vector<double>(r.ties, r.ties + r.players);
        })
        .def_readonly("players", &EquityCalculator::Results::players)
        .def_readonly("hands", &EquityCalculator::Results::hands)
        .def_readonly("time", &EquityCalculator::Results::time)
        .def_readonly("speed", &EquityCalculator::Results::speed)
        .def_readonly("stdev", &EquityCalculator::Results::stdev)
        .def_readonly("progress", &EquityCalculator::Results::progress)
        .def_readonly("interval_speed", &EquityCalculator::Results::intervalSpeed)
        .def_readonly("finished", &EquityCalculator::Results::finished);

    // EquityCalculator class
    py::class_<EquityCalculator>(m, "EquityCalculator")
        .def(py::init<>())
        .def("start", [](EquityCalculator& self, const std::vector<std::string>& ranges) {
            std::vector<CardRange> cardRanges;
            for (const auto& range : ranges) {
                cardRanges.emplace_back(range);
            }
            bool result;
            {
                py::gil_scoped_release release;
                result = self.start(cardRanges);
            }
            return result;
        }, "Start equity calculation with hand ranges")
        .def("start", [](EquityCalculator& self, const std::vector<std::string>& ranges, 
                        uint64_t board, uint64_t dead, bool enumerate, double std_err_margin,
                        py::object callback, double update_interval, unsigned threads) {
            std::vector<CardRange> cardRanges;
            for (const auto& range : ranges) {
                cardRanges.emplace_back(range);
            }
            
                         std::function<void(const EquityCalculator::Results&)> cpp_callback;
             if (!callback.is_none()) {
                 // Make a copy to avoid reference issues
                 py::object callback_copy = callback;
                 cpp_callback = [callback_copy](const EquityCalculator::Results& results) {
                     try {
                         py::gil_scoped_acquire acquire;
                         callback_copy(results);
                     } catch (...) {
                         // Ignore callback errors to prevent hanging
                     }
                 };
             }
            
                         bool result;
             {
                 py::gil_scoped_release release;
                 result = self.start(cardRanges, board, dead, enumerate, std_err_margin, 
                                   callback.is_none() ? nullptr : cpp_callback, update_interval, threads);
             }
             return result;
        }, "Start equity calculation with full options",
             py::arg("ranges"), py::arg("board") = 0, py::arg("dead") = 0, py::arg("enumerate") = false,
             py::arg("std_err_margin") = 5e-5, py::arg("callback") = py::none(),
             py::arg("update_interval") = 0.25, py::arg("threads") = 0)
        .def("wait", [](EquityCalculator& self) {
            py::gil_scoped_release release;
            self.wait();
        }, "Wait for calculation to complete")
        .def("stop", &EquityCalculator::stop, "Stop ongoing calculation")
        .def("get_results", &EquityCalculator::getResults, "Get current results");

    // CardRange utility functions
    py::class_<CardRange>(m, "CardRange")
        .def(py::init<const std::string&>())
        .def_static("get_card_mask", &CardRange::getCardMask, "Parse board/dead cards string to bitmask")
        .def("combinations", &CardRange::combinations, "Get list of card combinations in this range");

    // Utility functions
    m.def("card_to_string", [](unsigned card) -> std::string {
        const char* suits = "shdc";
        const char* ranks = "23456789TJQKA";
        return std::string(1, ranks[card / 4]) + std::string(1, suits[card % 4]);
    }, "Convert card index to string");
    
    m.def("string_to_card", [](const std::string& card) -> unsigned {
        if (card.length() != 2) return 52; // Invalid
        const char* ranks = "23456789TJQKA";
        const char* suits = "shdc";
        
        unsigned rank = 0, suit = 0;
        bool found = false;
        
        // Find rank
        for (unsigned i = 0; i < 13; ++i) {
            if (toupper(card[0]) == ranks[i]) {
                rank = i;
                found = true;
                break;
            }
        }
        if (!found) return 52;
        
        found = false;
        // Find suit
        for (unsigned i = 0; i < 4; ++i) {
            if (tolower(card[1]) == suits[i]) {
                suit = i;
                found = true;
                break;
            }
        }
        if (!found) return 52;
        
        return rank * 4 + suit;
    }, "Convert card string to index");
    
    m.def("parse_board", &CardRange::getCardMask, "Parse board string to card mask");

    // Constants
    m.attr("RANK_COUNT") = RANK_COUNT;
    m.attr("SUIT_COUNT") = SUIT_COUNT;
    m.attr("CARD_COUNT") = CARD_COUNT;
} 