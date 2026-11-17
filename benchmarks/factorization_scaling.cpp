#include "io/json.hpp"
#include "paper_figs/common/models.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

idx timing_repeats = 3;

template <class Function>
real median_seconds(Function &&function) {
    array<real> seconds;
    for (idx repeat = 0; repeat < timing_repeats; ++repeat) {
        auto start = std::chrono::steady_clock::now();
        function();
        seconds.push_back(
            std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count());
    }
    std::ranges::sort(seconds);
    return seconds[seconds.size() / 2];
}

real slope(const array<real> &states, const array<real> &seconds) {
    idx first = states.size() / 2;
    real mean_x = 0.0, mean_y = 0.0;
    for (idx i = first; i < states.size(); ++i) {
        mean_x += std::log(states[i]);
        mean_y += std::log(seconds[i]);
    }
    mean_x /= states.size() - first;
    mean_y /= states.size() - first;
    real covariance = 0.0, variance = 0.0;
    for (idx i = first; i < states.size(); ++i) {
        real x = std::log(states[i]) - mean_x;
        covariance += x * (std::log(seconds[i]) - mean_y);
        variance += x * x;
    }
    return covariance / variance;
}

array<state<3>> select_states(const decltype(oregonator()) &rates, idx capacity) {
    array<state<3>> result;
    grow(rates, result, {{oregonator_initial, 1.0}}, 100, capacity, 0.0);
    if (result.size() < capacity)
        throw std::runtime_error("Oregonator enumeration did not reach the requested capacity");
    result.resize(capacity);
    return result;
}

} // namespace

int main(int argc, char **argv) {
    const auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    timing_repeats = config.value("repeats", 3);
    auto rates = oregonator();
    auto capacities = config.value(
        "factorization_states",
        array<std::size_t>{100, 150, 220, 320, 460, 650, 900, 1200, 1600, 2200, 3000, 4000});
    array<real> states, dense_seconds, block_seconds;
    real checksum = 0.0;

    for (std::size_t size : capacities) {
        idx capacity = static_cast<idx>(size);
        auto D = make_subnetwork(rates, select_states(rates, capacity));
        num::vec<real> entrance(D.size(), 0.0), ones(D.size(), 1.0);
        entrance[*D.find(oregonator_initial)] = 1.0;

        dense_seconds.push_back(median_seconds([&] {
            auto factor = num::lu(D.matrix(), num::no_pivot);
            checksum += num::solve(num::transpose(factor), entrance)[0];
            checksum += num::solve(factor, ones)[0];
        }));
        block_seconds.push_back(median_seconds([&] {
            auto factor = num::lu(D.matrix(), num::blocks(D.levels()));
            checksum += num::solve(num::transpose(factor), entrance)[0];
            checksum += num::solve(factor, ones)[0];
        }));
        states.push_back(static_cast<real>(D.size()));
    }

    num::io::write_json({{"states", states},
                         {"dense_seconds", dense_seconds},
                         {"block_seconds", block_seconds},
                         {"dense_slope", slope(states, dense_seconds)},
                         {"block_slope", slope(states, block_seconds)}},
                        "factorization_scaling.json");
    return checksum == -1.0;
}
