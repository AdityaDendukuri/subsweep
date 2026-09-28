// Algorithm 1 for several ordered Oregonator trajectories sharing each D and Z
#include "common/oregonator.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    constexpr idx walkers = 8;
    constexpr idx sweep_limit = 5;
    const auto rates = oregonator();
    state initial = oregonator_initial_state();

    // the entrance states determine D. This example adds two reaction layers
    auto choose_D = [&](const array<std::pair<state, real>> &entrances, const auto *,
                        const auto *) {
        array<state> seeds;
        for (const auto &[x, weight] : entrances) {
            seeds.push_back(x);
        }
        return enumerate_states(rates, seeds, 2);
    };

    // the factorization selects one of the three computational regimes. Passing
    // the previous factor lets it reuse the slots of D that did not change
    auto compute_Z = [](const auto &D, auto previous) {
        return num::lu(D.matrix(), num::blocks(D.levels()), previous, D.changed());
    };
    // dense:  return num::lu(D.matrix(), num::no_pivot, previous, D.changed());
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
