// Algorithm 1 for several walker Oregonator trajectories sharing each D and Z
#include "models/oregonator.hpp"
#include <iostream>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    constexpr idx walkers = 8;
    constexpr idx sweep_limit = 5;
    auto rates = oregonator_inline_level();
    state<3> initial = oregonator_initial_state();

    // at most 120 states, grown by two reaction layers
    sweep_settings settings{.capacity = 120, .depth = 2, .sweep_limit = sweep_limit};
    auto trajectories = subsweep_walkers(rates, initial, walkers, 1.0, settings).trajectories;

    for (idx walker = 0; walker < trajectories.size(); ++walker) {
        auto &trajectory = trajectories[walker];
        auto &x = trajectory.states.back();
        std::cout << "walker " << walker << ": " << trajectory.sweeps()
                  << " sweeps, t = " << trajectory.times.back() << ", state = (" << x[0] << ", "
                  << x[1] << ", " << x[2] << ")\n";
    }
}
