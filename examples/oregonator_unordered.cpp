// one unordered Oregonator population, written as an explicit sweep loop
#include "common/oregonator.hpp"
#include <iomanip>
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    constexpr idx particles = 64;
    constexpr idx sweeps = 5;
    constexpr int enumeration_depth = 2;

    const auto rates = oregonator();
    num::rng random(42);
    unordered_map<state, real> rho{{oregonator_initial_state(), 1.0}};

    for (idx sweep = 0; sweep < sweeps; ++sweep) {
        array<state> entrances;
        for (const auto &[x, probability] : rho) {
            entrances.push_back(x);
        }

        // states in the finite subnetwork D
        array<state> states = enumerate_states(rates, entrances, enumeration_depth);

        // D stores the states, the truncated rate matrix R, the row map, and the levels
        subnetwork<state> D = make_subnetwork(rates, std::move(states));

        // rho_D is the current entrance distribution in the coordinates of D
        num::vec<real> rho_D(D.size(), 0.0);
        for (const auto &[x, probability] : rho) {
            rho_D[*D.find(x)] += probability;
        }

        // Z = R^{-1}, represented implicitly by a block factorization of R
        auto Z = num::lu(D.matrix(), num::blocks(D.levels()));

        // u = Z^T rho_D and Pr(X_{tau-}=j) = u[j] (R 1)[j]
        num::vec<real> u = occupation_times(Z, rho_D);
        num::vec<real> p_pre_exit = pre_exit_law(u, exit_rates(D.matrix()));

        // Sample and merge the unordered population at the last internal and exterior states
        array<idx> last_internal = sample_last_internal_counts(p_pre_exit, particles, random);
        unordered_map<state, idx> exterior =
            sample_exterior_counts(rates, D, last_internal, random);

        rho.clear();
        for (auto &[x, count] : exterior) {
            rho.emplace(std::move(x), static_cast<real>(count) / particles);
        }
    }

    real mean_x = 0.0, mean_y = 0.0, mean_z = 0.0;
    for (const auto &[x, probability] : rho) {
        mean_x += probability * x[0];
        mean_y += probability * x[1];
        mean_z += probability * x[2];
    }
    std::cout << std::setprecision(10) << sweeps << " sweeps, " << rho.size()
              << " exterior states\nE[X,Y,Z] = (" << mean_x << ", " << mean_y << ", " << mean_z
              << ")\n";
}
