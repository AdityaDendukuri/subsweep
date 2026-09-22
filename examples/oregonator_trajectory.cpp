#include "plot/plot.hpp"
#include <subsweep.hpp>

using namespace subsweep;
using state = counts;

int main() {
    constexpr real final_time = 1.5;
    const options settings{
        .capacity = 120,
        .enumeration_depth = 2,
        .rule = shedding::cut_time,
        .regime = computational_regime::block_tridiagonal,
    };

    const auto rates = reaction_rates({{1, -1, 0}, {-1, -1, 0}, {1, 0, 1}, {-2, 0, 0}, {0, 1, -1}},
                                      [](const state &x, idx reaction) {
                                          switch (reaction) {
                                          case 0:
                                              return 2.0 * x[1];
                                          case 1:
                                              return 0.1 * x[0] * x[1];
                                          case 2:
                                              return 104.0 * x[0];
                                          case 3:
                                              return x[0] < 2 ? 0.0 : 0.008 * x[0] * (x[0] - 1);
                                          default:
                                              return 26.0 * x[2];
                                          }
                                      });

    const matrix_structure<state> structure{
        .level = [](const state &x) { return static_cast<idx>((x[0] + x[1] + x[2]) / 2); },
    };

    block_tridiagonal_solver workspace;
    static_assert(rate_oracle<decltype(rates), state>);
    static_assert(first_exit_solver_for<block_tridiagonal_solver, state>);

    num::rng random(42);
    state current{500, 1000, 2000};
    array<real> times{0.0};
    array<state> trajectory{current};

    // sim loop
    while (times.back() < final_time) {

        array<state> states =
            enumerate_states(rates, array<state>{current}, settings.enumeration_depth);

        const restriction<state> subnetwork = restrict_to(rates, std::move(states), structure);

        const array<idx> initial_rows{*subnetwork.find(current)}, walker_counts{1};

        const first_exit_law exit =
            solve_first_exit(subnetwork, initial_rows, walker_counts, workspace, true);

        const exit_step<state> step =
            sample_exit_with_expected_duration(subnetwork, exit, current, random);

        const real next_time = times.back() + step.expected_duration;

        if (!(step.expected_duration > 0.0) || next_time >= final_time) {
            times.push_back(final_time);
            trajectory.push_back(current);
            break;
        }
        current = step.first_outside;
        times.push_back(next_time);
        trajectory.push_back(current);
    }

    num::plt::subplot(3, 1);
    for (const int species : {0, 1, 2}) {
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
