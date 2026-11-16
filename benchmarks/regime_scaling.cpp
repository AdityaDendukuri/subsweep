#include "io/json.hpp"
#include "paper_figs/common/models.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr idx sweeps = 1000;
constexpr unsigned seed = 42;

template <typename ComputeZ>
std::pair<double, idx> run(const reaction_network<3, level_function<3>> &rates, idx capacity,
                           ComputeZ compute_Z) {
    sweep_settings settings{.capacity = capacity,
                            .depth = 1,
                            .negligible_rate = 1e-6,
                            .shed_by_level = true,
                            .seed = seed,
                            .sweep_limit = sweeps};
    idx reused = 0;
    auto counted = [&](const auto &D, auto previous) {
        auto Z = compute_Z(D, previous);
        if constexpr (requires { Z.reused(); }) {
            if (Z.reused()) {
                ++reused;
            }
        }
        return Z;
    };
    auto start = std::chrono::steady_clock::now();
    auto trajectories =
        sweep_walkers(rates, oregonator_initial, 1, std::numeric_limits<real>::infinity(),
                      capacity_selection<state<3>>(rates, settings), counted, settings.sweep_limit,
                      settings.seed)
            .trajectories;
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (trajectories.front().states.size() < sweeps + 1) {
        throw std::runtime_error("the walker did not complete every sweep");
    }
    return {wall, reused};
}

template <typename ComputeZ>
std::pair<double, idx> median(const reaction_network<3, level_function<3>> &rates, idx capacity,
                              ComputeZ compute_Z) {
    std::array<std::pair<double, idx>, 3> runs;
    for (auto &m : runs) {
        m = run(rates, capacity, compute_Z);
    }
    std::sort(runs.begin(), runs.end());
    return runs[1];
}

} // namespace

int main() {
    auto rates = oregonator();
    array<idx> capacities{60, 120, 240, 360, 480, 600};
    std::array<array<real>, 3> wall;
    std::array<array<idx>, 3> reused_factors;

    auto dense = [](const auto &D, auto previous) {
        return num::lu(D.matrix(), num::no_pivot, previous, D.changed());
    };
    auto block = [](const auto &D, auto previous) {
        return num::lu(D.matrix(), num::blocks(D.levels()), previous, D.changed());
    };
    auto sparse = [](const auto &D, auto) { return num::lu(D.matrix(), num::sparse); };

    const char *name[] = {"dense", "block", "sparse"};
    for (idx capacity : capacities) {
        const std::pair<double, idx> m[] = {median(rates, capacity, dense),
                                            median(rates, capacity, block),
                                            median(rates, capacity, sparse)};
        for (idx r = 0; r < 3; ++r) {
            auto [seconds, reused] = m[r];
            wall[r].push_back(seconds);
            reused_factors[r].push_back(reused);
        }
    }

    num::io::json data;
    data["capacity"] = capacities;
    for (idx r = 0; r < 3; ++r) {
        data[name[r]]["seconds"] = wall[r];
        data[name[r]]["reused_factors"] = reused_factors[r];
    }
    num::io::write_json(data, "regime_scaling.json");
}
