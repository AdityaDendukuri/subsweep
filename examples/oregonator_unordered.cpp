// Algorithm 2 for an unordered population of Oregonator trajectories.
#include "common/oregonator.hpp"
#include "quadrature/talbot.hpp"
#include <iomanip>
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    constexpr idx particles = 64;
    constexpr idx sweeps = 5;
    const oregonator_rates rates;
    const state initial = oregonator_initial_state();

    auto choose_D = [&](const array<weighted_state<state>> &entrances) {
        array<state> seeds;
        for (const auto &entrance : entrances) {
            seeds.push_back(entrance.state);
        }
        array<state> states = enumerate_states(rates, seeds, 2);
        return make_subnetwork(rates, std::move(states));
    };

    auto compute_Z = [](const auto &D) { return num::lu(D.matrix(), num::sparse); };

    // Multinomial resampling represents the next entrance distribution with
    // `particles` unordered trajectories.
    auto sparsify = [](const table<state, real> &q, num::rng &random) {
        array<state> states;
        array<real> weights;
        real total = 0.0;
        for (const auto &[x, mass] : q) {
            states.push_back(x);
            weights.push_back(mass);
            total += mass;
        }

        table<state, real> rho;
        num::categorical_sampler sample(weights);
        for (idx particle = 0; particle < particles; ++particle) {
            rho[states[sample(random)]] += total / static_cast<real>(particles);
        }
        return rho;
    };

    sweep_sequence<state> sequence =
        unordered_subsweep(rates, initial, sweeps, choose_D, compute_Z, sparsify, 0.0, 42);

    auto contour = [](real time, auto accumulate_node) {
        num::inverse_laplace_accumulate(time, 14, std::move(accumulate_node));
    };
    distribution<state> density = reconstruct_density(sequence, 1e-6, contour);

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
