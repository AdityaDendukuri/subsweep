#include "paper_figs/common/models.hpp"
#include "paper_figs/common/ssa.hpp"
#include "plot/plot.hpp"
#include <chrono>
#include <cmath>
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr real final_time = 500.0;
constexpr idx walkers = 100;

struct measurement {
    real seconds;
    real steps;
};

array<trajectory<state<2>>> ssa_trajectories(const reaction_network<2, level_function<2>> &rates,
                                             const state<2> &initial, idx walkers) {
    array<trajectory<state<2>>> trajectories;
    for (idx walker = 0; walker < walkers; ++walker) {
        trajectories.push_back(simulate_ssa(rates, initial, final_time, 1 + walker));
    }
    return trajectories;
}

measurement measure(const array<trajectory<state<2>>> &trajectories, real seconds) {
    idx steps = 0;
    for (const auto &trajectory : trajectories) {
        steps += trajectory.states.size() - 1;
    }
    return {seconds, real(steps) / trajectories.size()};
}

measurement run_ssa(const reaction_network<2, level_function<2>> &rates,
                    const state<2> &initial) {
    auto start = std::chrono::steady_clock::now();
    auto trajectories = ssa_trajectories(rates, initial, walkers);
    real seconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count();
    return measure(trajectories, seconds);
}

measurement run_subsweep(const reaction_network<2, level_function<2>> &rates,
                         const state<2> &initial, real scale) {
    sweep_settings settings{.capacity = idx(std::lround(6000.0 * scale)),
                            .depth = 0,
                            .negligible_rate = 1e-12,
                            .regime = regime::block,
                            .seed = 8};
    auto start = std::chrono::steady_clock::now();
    auto trajectories = subsweep_walkers(rates, initial, walkers, final_time, settings).trajectories;
    real seconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count();
    return measure(trajectories, seconds);
}

} // namespace

int main() {
    const array<real> scales{0.1, 0.2, 0.4, 0.8, 1.6};
    array<real> ssa_seconds, sweep_seconds, ssa_steps, sweep_steps;

    for (real scale : scales) {
        auto rates = toggle_switch(scale);
        state<2> initial{int(std::lround(85.0 * scale)),
                         std::max(1, int(std::lround(5.0 * scale)))};
        measurement ssa = run_ssa(rates, initial);
        measurement sweep = run_subsweep(rates, initial, scale);

        ssa_seconds.push_back(ssa.seconds);
        sweep_seconds.push_back(sweep.seconds);
        ssa_steps.push_back(ssa.steps);
        sweep_steps.push_back(sweep.steps);
        std::cout << scale << ": SSA " << ssa.seconds << " s, subsweep " << sweep.seconds
                  << " s; " << ssa.steps << " transitions, " << sweep.steps << " exits\n";
    }

    num::plt::subplot(1, 2);
    num::plt::subplot_spacing(0.14);
    num::plt::figure(1120, 500, 18);

    num::plt::plot(scales, ssa_seconds, "SSA", "linespoints lw 3 pt 7 lc rgb '#6c757d'");
    num::plt::plot(scales, sweep_seconds, "Subsweep",
                   "linespoints lw 3 pt 5 lc rgb '#355f8a'");
    num::plt::panel_label("(a)");
    num::plt::xlabel("System size");
    num::plt::ylabel("Wall time (s)");
    num::plt::loglog();
    num::plt::legend("top left", 14);
    num::plt::next();

    num::plt::plot(scales, ssa_steps, "SSA transitions",
                   "linespoints lw 3 pt 7 lc rgb '#6c757d'");
    num::plt::plot(scales, sweep_steps, "Subsweep exits",
                   "linespoints lw 3 pt 5 lc rgb '#355f8a'");
    num::plt::panel_label("(b)");
    num::plt::xlabel("System size");
    num::plt::ylabel("Steps per trajectory");
    num::plt::loglog();
    num::plt::legend("top left", 14);
    num::plt::savefig("toggle_scaling.png");
}

