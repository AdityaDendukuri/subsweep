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

    auto choose_D = [&](const array<std::pair<state, real>> &entrances, const auto *,
                        const auto *) {
        array<state> seeds;
        for (const auto &[x, weight] : entrances) {
            seeds.push_back(x);
        }
        return enumerate_states(rates, seeds, 2);
    };

    auto compute_Z = [](const auto &D, auto) { return num::lu(D.matrix(), num::sparse); };

    // multinomial resampling represents the next entrance distribution with
    // `particles` unordered trajectories
    auto sparsify = [](const unordered_map<state, real> &q, num::rng &random) {
        array<state> states;
        array<real> weights;
        real total = 0.0;
        for (const auto &[x, mass] : q) {
            states.push_back(x);
            weights.push_back(mass);
            total += mass;
        }

        unordered_map<state, real> rho;
        num::categorical_sampler sample(weights);
        for (idx particle = 0; particle < particles; ++particle) {

            rho[states[sample(random)]] += total / static_cast<real>(particles);
        }
        return rho;
    };

    sweep_sequence<state> sequence =
        unordered_subsweep(rates, initial, sweeps, choose_D, compute_Z, sparsify, 0.0, 42);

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
