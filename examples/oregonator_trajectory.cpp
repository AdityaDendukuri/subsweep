#include "common/oregonator.hpp"
#include "plot/plot.hpp"
#include "stochastic/categorical.hpp"
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    constexpr real final_time = 1.5;
    constexpr int enumeration_depth = 2;

    const oregonator_rates rates;

    num::rng random(42);
    state current = oregonator_initial_state();
    array<real> times{0.0};
    array<state> trajectory{current};

    while (times.back() < final_time) {
        // States in the finite subnetwork D.
        array<state> states = enumerate_states(rates, array<state>{current}, enumeration_depth);

        // D stores the states, the truncated rate matrix R, and the row map.
        array<idx> levels;
        for (const state &x : states) {
            levels.push_back(oregonator_level(x));
        }
        subnetwork<state> D = make_subnetwork(rates, std::move(states));

        // i is the row of the current state in D.
        idx i = *D.find(current);

        // Z = R^{-1}, represented implicitly by a block factorization of R.
        auto Z = num::lu(D.matrix(), num::blocks(levels));
        num::vec e_i(D.size(), 0.0);
        e_i[i] = 1.0;

        // Z_i = e_i^T Z and Z2_i = e_i^T Z^2.
        num::vec Z_i = num::solve(num::transpose(Z), e_i);
        num::vec Z2_i = num::solve(num::transpose(Z), Z_i);

        // w = R 1 and Pr(X_{tau-}=j | X_0=i) = Z_i[j] w[j].
        num::vec w = exit_rates(D.matrix());
        num::vec p_pre_exit = pre_exit_law(Z_i, w);
        idx j = num::sample_categorical(p_pre_exit, random);

        state next = sample_exit_state(rates, D, j, random);

        // E[tau | i,j] = Z2_i[j] / Z_i[j].
        real expected_tau = conditional_expected_exit_time(Z_i, Z2_i, j);
        real next_time = times.back() + expected_tau;

        if (!(expected_tau > 0.0) || next_time >= final_time) {
            times.push_back(final_time);
            trajectory.push_back(current);
            break;
        }
        current = next;
        times.push_back(next_time);
        trajectory.push_back(current);
    }

    num::plt::subplot(3, 1);
    for (int species : {0, 1, 2}) {
        array<real> population;
        for (const state &x : trajectory) {
            population.push_back(static_cast<real>(x[species]));
        }
        num::plt::plot(times, population, "", "steps lw 1.2");
        num::plt::ylabel(species == 0 ? "X" : species == 1 ? "Y" : "Z");
        num::plt::xlim(0.0, final_time);
        if (species < 2) {
            num::plt::next();
        }
    }
    num::plt::xlabel("time");
    num::plt::savefig("oregonator_trajectory.png");
}
