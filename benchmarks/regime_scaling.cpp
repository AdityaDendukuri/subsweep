// Wall time of the same Oregonator sweep loop under the three factorizations.
#include "paper_figs/common/models.hpp"
#include "paper_figs/common/ordered_sweeps.hpp"
#include "paper_figs/common/rate_matrix.hpp"
#include "plot/plot.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr idx sweeps = 1000;
constexpr unsigned seed = 42;

template <typename ComputeZ>
double run(const reaction_problem &model, idx capacity, ComputeZ compute_Z) {
    sweep_settings settings{.capacity = capacity, .sweep_limit = sweeps};
    auto rates = reaction_rate_matrix(model);
    auto start = std::chrono::steady_clock::now();
    auto trajectories = run_ordered_sweeps(
        rates, model.initial, 1, std::numeric_limits<real>::infinity(), settings, compute_Z, seed);
    if (trajectories.front().states.size() < sweeps + 1) {
        throw std::runtime_error("the walker did not complete every sweep");
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

template <typename ComputeZ>
double median(const reaction_problem &model, idx capacity, ComputeZ compute_Z) {
    std::array<double, 3> wall;
    for (double &value : wall) {
        value = run(model, capacity, compute_Z);
    }
    std::sort(wall.begin(), wall.end());
    return wall[1];
}

} // namespace

int main(int argc, char **argv) {
    reaction_problem model = oregonator();
    array<idx> capacities{60, 120, 240, 360, 480, 600};
    std::array<array<real>, 3> wall;
    std::ofstream csv(argc > 1 ? argv[1] : "regime_scaling.csv");
    csv << "regime,capacity,wall\n";

    for (idx capacity : capacities) {
        auto dense = [](const auto &D) { return num::lu(D.matrix(), num::no_pivot); };
        auto block = [](const auto &D) {
            array<idx> levels;
            for (const state &x : D.states()) {
                levels.push_back(oregonator_level(x));
            }
            return num::lu(D.matrix(), num::blocks(levels));
        };
        auto sparse = [](const auto &D) { return num::lu(D.matrix(), num::sparse); };
        wall[0].push_back(median(model, capacity, dense));
        wall[1].push_back(median(model, capacity, block));
        wall[2].push_back(median(model, capacity, sparse));
        const char *name[] = {"dense", "block", "sparse"};
        for (idx r = 0; r < 3; ++r) {
            csv << name[r] << ',' << capacity << ',' << std::setprecision(10) << wall[r].back()
                << '\n';
        }
    }

    array<real> n;
    for (idx capacity : capacities) {
        n.push_back(static_cast<real>(capacity));
    }
    const char *name[] = {"dense", "block", "sparse"};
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
