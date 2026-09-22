// A custom user loop on a lattice, compared with one solve on the full interior.
#include "common/lattice.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

real absorption_time(const lattice_rates &rates, options settings, unsigned seed) {
    block_tridiagonal_solver workspace;
    num::rng random(seed);
    site current{0, 0};
    real elapsed = 0.0;

    while (total_rate(rates, current) > 0.0) {
        const matrix_structure<site> structure{
            .level = [](const site &x) { return static_cast<idx>(norm(x)); },
        };
        array<site> states =
            enumerate_states(rates, array<site>{current}, settings.enumeration_depth);
        const restriction<site> subnetwork = restrict_to(rates, std::move(states), structure);
        const array<idx> initial_rows{*subnetwork.find(current)}, walker_counts{1};
        const first_exit_law law =
            solve_first_exit(subnetwork, initial_rows, walker_counts, workspace, true);
        const exit_step<site> step =
            sample_exit_with_expected_duration(subnetwork, law, current, random);
        elapsed += step.expected_duration;
        current = step.first_outside;
    }
    return elapsed;
}

int main() {
    constexpr int radius = 10, walkers = 1000;
    const lattice_rates rates{radius, 0.4};
    const options settings{
        .capacity = 40,
        .enumeration_depth = 3,
        .regime = computational_regime::block_tridiagonal,
    };

    real mean = 0.0, square = 0.0;
    for (int walker = 0; walker < walkers; ++walker) {
        const real time = absorption_time(rates, settings, 7 + walker);
        mean += time / walkers;
        square += time * time / walkers;
    }

    array<site> interior;
    for (int x = -radius + 1; x < radius; ++x) {
        for (int y = -radius + 1; y < radius; ++y) {
            if (norm({x, y}) < radius) {
                interior.push_back({x, y});
            }
        }
    }
    const restriction<site> full_subnetwork = restrict_to(rates, std::move(interior));
    dense_solver exact_workspace;
    const array<idx> origin_rows{*full_subnetwork.find({0, 0})}, walker_counts{1};
    const first_exit_law exact =
        solve_first_exit(full_subnetwork, origin_rows, walker_counts, exact_workspace, true);

    std::cout << "mean absorption time: " << mean << " +- "
              << std::sqrt((square - mean * mean) / walkers) << " (subsweep), "
              << (*exact.expected_exit_times)[origin_rows.front()] << " (full restriction)\n";
}
