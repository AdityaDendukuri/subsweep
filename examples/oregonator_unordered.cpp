// Algorithm 2 for an unordered population of Oregonator trajectories
#include "common/oregonator.hpp"
#include "quadrature/talbot.hpp"
#include <iomanip>
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    constexpr idx particles = 64;
    constexpr idx sweeps = 5;
    const auto rates = oregonator();
    state initial = oregonator_initial_state();

    // `particles` samples of each boundary distribution enter the next D, which
    // holds at most 200 states and grows by two reaction layers
    sweep_settings settings{
        .capacity = 200, .depth = 2, .regime = regime::sparse, .samples = particles};
    sweep_sequence<state> sequence = unordered_subsweep(rates, initial, sweeps, settings);

    distribution<state> density = reconstruct_density(sequence, num::talbot_contour(1e-6, 14));

    real mean_x = 0.0, mean_y = 0.0, mean_z = 0.0;
    for (idx i = 0; i < density.states.size(); ++i) {
        mean_x += density.probability[i] * density.states[i][0];
        mean_y += density.probability[i] * density.states[i][1];
        mean_z += density.probability[i] * density.states[i][2];
    }
    std::cout << std::setprecision(10) << sequence.sweeps() << " sweeps, " << density.states.size()
              << " represented states\nE[X,Y,Z] = (" << mean_x << ", " << mean_y << ", " << mean_z
              << ")\n";
}
