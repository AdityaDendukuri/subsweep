// one population Oregonator population, written as an explicit sweep loop
#include "models/oregonator.hpp"
#include <iomanip>
#include <iostream>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    constexpr idx walkers = 64;
    constexpr idx sweeps = 5;
    constexpr int enumeration_depth = 2;

    auto rates = oregonator_inline_level();
    num::rng random(42);
    unordered_map<state<3>, real> rho{{oregonator_initial_state(), 1.0}};
    subnetwork<state<3>> D;

    for (idx sweep = 0; sweep < sweeps; ++sweep) {
        array<state<3>> entrances;
        for (auto &entry : rho) {
            entrances.push_back(entry.first);
        }

        // states in the finite subnetwork D
        auto states = enumerate_states(rates, entrances, enumeration_depth);

        // Retained states keep their rows when D and R are updated.
        update_subnetwork(D, std::move(states), rates);

        // rho_D is the current entrance distribution in the coordinates of D
        num::vec<real> rho_D(D.size(), 0.0);
        for (auto &[x, probability] : rho) {
            rho_D[*D.find(x)] += probability;
        }

        auto exterior = sample_boundary_counts(rates, D, rho_D, walkers, regime::block, random);

        rho.clear();
        for (auto &[x, count] : exterior) {
            rho.emplace(std::move(x), static_cast<real>(count) / walkers);
        }
    }

    real mean_x = 0.0, mean_y = 0.0, mean_z = 0.0;
    for (auto &[x, probability] : rho) {
        mean_x += probability * x[0];
        mean_y += probability * x[1];
        mean_z += probability * x[2];
    }
    std::cout << std::setprecision(10) << sweeps << " sweeps, " << rho.size()
              << " exterior states\nE[X,Y,Z] = (" << mean_x << ", " << mean_y << ", " << mean_z
              << ")\n";
}
