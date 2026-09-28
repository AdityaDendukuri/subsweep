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

    // D holds at most 120 states and grows by two reaction layers. The
    // Oregonator has levels, so the block regime factors R
    sweep_settings settings{.capacity = 120, .depth = 2, .sweep_limit = sweep_limit};
    array<trajectory<state>> trajectories =
        ordered_subsweep(rates, initial, walkers, 1.0, settings);

    for (idx walker = 0; walker < trajectories.size(); ++walker) {
        const auto &trajectory = trajectories[walker];
        const state &x = trajectory.states.back();
        std::cout << "walker " << walker << ": " << trajectory.sweeps()
                  << " sweeps, t = " << trajectory.times.back() << ", state = (" << x[0] << ", "
                  << x[1] << ", " << x[2] << ")\n";
    }
}
