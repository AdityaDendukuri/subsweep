// Algorithm 1 for several ordered Oregonator trajectories sharing each D and Z.
#include "common/oregonator.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    constexpr idx walkers = 8;
    constexpr idx sweep_limit = 5;
    const oregonator_rates rates;
    const state initial = oregonator_initial_state();

    // The entrance states determine D. This example adds two reaction layers.
    auto choose_D = [&](const array<weighted_state<state>> &entrances) {
        array<state> seeds;
        for (const auto &entrance : entrances) {
            seeds.push_back(entrance.state);
        }
        array<state> states = enumerate_states(rates, seeds, 2);
        return make_subnetwork(rates, std::move(states));
    };

    // The factorization callback selects one of the three computational regimes.
    auto compute_Z = [](const auto &D) {
        array<idx> levels;
        for (const state &x : D.states()) {
            levels.push_back(oregonator_level(x));
        }
        return num::lu(D.matrix(), num::blocks(levels));
    };
    // Dense:  return num::lu(D.matrix(), num::no_pivot);
    // Sparse: return num::lu(D.matrix(), num::sparse);

    array<trajectory<state>> trajectories =
        ordered_subsweep(rates, initial, walkers, 1.0, choose_D, compute_Z, sweep_limit, 0.0, 42);

    for (idx walker = 0; walker < trajectories.size(); ++walker) {
        const auto &trajectory = trajectories[walker];
        const state &x = trajectory.states.back();
        std::cout << "walker " << walker << ": " << trajectory.sweeps()
                  << " sweeps, t = " << trajectory.times.back() << ", state = (" << x[0] << ", "
                  << x[1] << ", " << x[2] << ")\n";
    }
}
