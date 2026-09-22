// Wall time of 1,000 ordered sweeps of one Oregonator walker in each of the
// three regimes, against the capacity. The regimes sample the same walker
// from the same seed, so what differs is only the cost: the dense regime
// factors R_bar and corrects by Woodbury, the block regime refactors from
// the first changed level, and the sparse regime refactors every sweep.
#include "common/models.hpp"
#include "common/rate_matrix.hpp"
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
constexpr int repetitions = 3;

struct measurement {
    double wall = 0.0;
    double factor_seconds = 0.0;   // matrix, fresh factors, suffix refactors
    double solve_seconds = 0.0;    // the occupations of the current state
    idx reused = 0, fresh = 0;
};

measurement run(const reaction_problem &model, solve_regime regime, idx capacity) {
    sweep_options options;
    options.capacity = capacity;
    options.maximum_sweeps = sweeps;
    options.regime = regime;
    run_diagnostics diagnostics;

    const auto start = std::chrono::steady_clock::now();
    auto sys = ensemble(reaction_rate_matrix(model.system, model.rates), model.initial, 1, seed,
                        oregonator_level);
    const auto walker = ordered_paths(sys, options, 0.0, std::numeric_limits<real>::infinity(),
                                      seed, &diagnostics);
    measurement result;
    result.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (walker.front().times.size() != sweeps + 1)
        throw std::runtime_error("the walker did not complete every sweep");
    for (const auto &sweep : diagnostics.sweeps) {
        result.reused += sweep.reuse_accepted ? 1 : 0;
        result.fresh += sweep.fresh_factorization ? 1 : 0;
        result.factor_seconds += sweep.restriction_and_factor_seconds + sweep.factor_update_seconds;
        result.solve_seconds += sweep.occupation_seconds;
    }
    return result;
}

measurement median_run(const reaction_problem &model, solve_regime regime, idx capacity) {
    array<measurement> results;
    for (int repetition = 0; repetition < repetitions; ++repetition)
        num::append(results, run(model, regime, capacity));
    std::sort(results.begin(), results.end(),
              [](const measurement &a, const measurement &b) { return a.wall < b.wall; });
    return results[results.size() / 2];
}

} // namespace

int main(int argc, char **argv) {
    const reaction_problem model = oregonator();
    const array<idx> capacities{60, 120, 240, 360, 480, 600};
    const std::array<solve_regime, 3> regimes{solve_regime::dense, solve_regime::block,
                                              solve_regime::sparse};
    const char *names[] = {"dense", "block", "sparse"};
    const char *colors[] = {"#1f77b4", "#d62728", "#2ca02c"};

    std::ofstream csv(argc > 1 ? argv[1] : "regime_scaling.csv");
    csv << "regime,capacity,wall,factor_seconds,solve_seconds,reused,fresh\n";
    std::cout << "regime  capacity  wall (s)  factor (s)  solves (s)  reused/1000\n";
    std::array<array<real>, 3> wall;
    for (idx r = 0; r < 3; ++r)
        for (idx capacity : capacities) {
            const measurement m = median_run(model, regimes[r], capacity);
            num::append(wall[r], m.wall);
            csv << names[r] << ',' << capacity << ',' << std::setprecision(10) << m.wall << ','
                << m.factor_seconds << ',' << m.solve_seconds << ',' << m.reused << ',' << m.fresh
                << '\n';
            std::cout << std::setw(6) << names[r] << std::setw(10) << capacity << std::fixed
                      << std::setprecision(4) << std::setw(10) << m.wall << std::setw(12)
                      << m.factor_seconds << std::setw(12) << m.solve_seconds << std::setw(13)
                      << m.reused << '\n';
        }

    array<real> axis;
    for (idx capacity : capacities)
        num::append(axis, static_cast<real>(capacity));

    num::plt::subplot(1, 2);
    for (idx r = 0; r < 3; ++r)
        num::plt::plot(axis, wall[r], names[r],
                       std::string("linespoints pt 7 lw 2 lc rgb '") + colors[r] + "'");
    num::plt::title("Wall time for 1,000 sweeps");
    num::plt::xlabel("maximum states");
    num::plt::ylabel("seconds");
    num::plt::loglog();
    num::plt::legend("top left");
    num::plt::next();

    // Efficiency against the dense regime, which is the one with no
    // structure to exploit.
    for (idx r = 1; r < 3; ++r) {
        array<real> speedup;
        for (idx k = 0; k < axis.size(); ++k)
            num::append(speedup, wall[0][k] / wall[r][k]);
        num::plt::plot(axis, speedup, names[r],
                       std::string("linespoints pt 7 lw 2 lc rgb '") + colors[r] + "'");
    }
    num::plt::plot(axis, array<real>(axis.size(), 1.0), "dense", "lines dt 2 lw 1.5 lc rgb '#1f77b4'");
    num::plt::title("Speedup over the dense regime");
    num::plt::xlabel("maximum states");
    num::plt::ylabel("dense time / regime time");
    num::plt::semilogx();
    num::plt::legend("top left");
    num::plt::savefig("regime_scaling.png");
}
