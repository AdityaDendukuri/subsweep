// wall time of 1,000 walker sweeps of one Oregonator walker in each of the
// three regimes, against the capacity. Each factorization receives the previous
// factor: dense corrects by Woodbury, block refactors from the first changed
// level, and sparse refactors every sweep
#include "paper_figs/common/models.hpp"
#include "plot/plot.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr idx sweeps = 1000;
constexpr unsigned seed = 42;

// the wall time and the number of reused factors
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
    // the sweep's own loop, so that the reuse of each factor can be counted
    auto start = std::chrono::steady_clock::now();
    auto trajectories =
        sweep_walkers(rates, oregonator_initial, 1, std::numeric_limits<real>::infinity(),
                      capacity_selection<state<3>>(rates, settings), counted, settings.sweep_limit,
                      settings.negligible_rate, settings.seed)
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

int main(int argc, char **argv) {
    auto rates = oregonator();
    array<idx> capacities{60, 120, 240, 360, 480, 600};
    std::array<array<real>, 3> wall;
    std::ofstream csv(argc > 1 ? argv[1] : "regime_scaling.csv");
    csv << "regime,capacity,wall,reused\n";
    std::cout << "regime  capacity  wall (s)  reused/1000\n";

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
            csv << name[r] << ',' << capacity << ',' << std::setprecision(10) << seconds << ','
                << reused << '\n';
            std::cout << std::setw(6) << name[r] << std::setw(10) << capacity << std::setw(10)
                      << std::fixed << std::setprecision(4) << seconds << std::setw(13) << reused
                      << '\n';
        }
    }

    array<real> n;
    for (idx capacity : capacities) {
        n.push_back(static_cast<real>(capacity));
    }
    const char *color[] = {"#1f77b4", "#d62728", "#2ca02c"};
    for (idx r = 0; r < 3; ++r) {
        num::plt::plot(n, wall[r], name[r],
                       std::string("linespoints pt 7 lw 2 lc rgb '") + color[r] + "'");
    }
    num::plt::xlabel("states in D");
    num::plt::ylabel("wall time (seconds)");
    num::plt::loglog();
    num::plt::legend("top left");
    num::plt::savefig("regime_scaling.png");
}
