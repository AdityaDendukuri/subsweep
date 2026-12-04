// A rate oracle written by hand: a walker drifting in a double well, checked against SSA.
#include "models/grid_drift.hpp"
#include "stochastic/categorical.hpp"
#include <algorithm>
#include <iostream>
#include <random>
#include <subsweep.hpp>

using namespace subsweep;
using subsweep::examples::grid_drift;

// the fraction of trajectories in the right well, i >= n/2
real right_well(const array<state<2>> &states, int n) {
    auto count = std::count_if(states.begin(), states.end(), [n](auto x) { return x[0] >= n / 2; });
    return static_cast<real>(count) / states.size();
}

int main() {
    constexpr idx walkers = 1000;
    constexpr real final_time = 200.0;
    constexpr int n = 40;
    grid_drift rates(n, 4.0);
    state<2> initial{n / 4, n / 2};

    // at most 400 cells, grown by four moves
    sweep_settings settings{.capacity = 400, .depth = 4};
    auto trajectories =
        subsweep_walkers(rates, initial, walkers, final_time, settings).trajectories;
    array<state<2>> subsweep_final;
    idx exits = 0;
    for (auto &trajectory : trajectories) {
        subsweep_final.push_back(trajectory.states.back());
        exits += trajectory.sweeps();
    }

    // SSA from the same transition list
    array<state<2>> ssa_final;
    idx jumps = 0;
    for (idx walker = 0; walker < walkers; ++walker) {
        num::rng random(1000 + static_cast<unsigned>(walker));
        state<2> x = initial;
        real time = 0.0;
        while (true) {
            auto moves = rates.transitions(x);
            array<real> weights;
            real total_rate = 0.0;
            for (auto [y, rate] : moves) {
                weights.push_back(rate);
                total_rate += rate;
            }
            time += std::exponential_distribution<real>(total_rate)(random);
            if (time >= final_time) {
                break;
            }
            x = moves[num::sample_categorical(view<const real>(weights), random)].first;
            ++jumps;
        }
        ssa_final.push_back(x);
    }

    std::cout << "right well at t = " << final_time << ": subsweep "
              << right_well(subsweep_final, n) << " in " << exits << " exits, SSA "
              << right_well(ssa_final, n) << " in " << jumps << " jumps\n";
}
