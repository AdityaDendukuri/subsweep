/// @file tests/test_sweeps.cpp
/// @brief The public ordered and unordered subsweep algorithms.

#include "check.hpp"
#include "models.hpp"
#include "quadrature/talbot.hpp"
#include <cmath>

using namespace subsweep;
using namespace fixtures;

int main() {
    auto rates = pure_birth(2.0);
    auto one_state = [&](const array<weighted_state<counts>> &entrances) {
        array<counts> states;
        for (const auto &entrance : entrances) {
            states.push_back(entrance.state);
        }
        return make_subnetwork(rates, std::move(states));
    };
    auto compute_Z = [](const auto &D) { return num::lu(D.matrix(), num::no_pivot); };

    auto trajectories = ordered_subsweep(rates, counts{0}, 1, 1.1, one_state, compute_Z);
    check::that(trajectories[0].states.size() == 4, "ordered: two exits and the final time");
    check::that(trajectories[0].sweeps() == 2, "ordered: the repeated final state is not a sweep");
    check::that(trajectories[0].states[2] == counts{2},
                "ordered: exits advance the pure-birth chain");
    check::close(trajectories[0].times[1], 0.5, "ordered: first conditional expected exit time");
    check::close(trajectories[0].times[2], 1.0, "ordered: second conditional expected exit time");

    auto limited = ordered_subsweep(rates, counts{0}, 1, 100.0, one_state, compute_Z, 1);
    check::that(limited[0].sweeps() == 1, "ordered: sweep limit stops after one exit");
    check::close(limited[0].times.back(), 0.5,
                 "ordered: sweep limit preserves the time actually reached");

    auto exact_boundary = [](const table<counts, real> &q, num::rng &) { return q; };
    auto sequence = unordered_subsweep(rates, counts{0}, 3, one_state, compute_Z, exact_boundary);
    check::that(sequence.sweeps() == 3, "unordered: requested sweeps are recorded");

    auto dense_D = [&](const array<weighted_state<counts>> &entrances) {
        auto sparse_D = one_state(entrances);
        array<counts> states(sparse_D.states().begin(), sparse_D.states().end());
        return subnetwork(std::move(states), num::dense(sparse_D.matrix()));
    };
    auto dense_sequence =
        unordered_subsweep(rates, counts{0}, 3, dense_D, compute_Z, exact_boundary);
    check::that(dense_sequence.sweeps() == 3,
                "unordered: dense subnetworks record the requested sweeps");

    auto talbot = [](real time, auto visit) {
        num::inverse_laplace_accumulate(time, 24, std::move(visit));
    };
    constexpr real time = 0.7;
    auto p = reconstruct_density(sequence, time, talbot, false);
    auto dense_p = reconstruct_density(dense_sequence, time, talbot, false);
    const real e = std::exp(-2.0 * time);
    check::close(p.probability[0], e, "unordered: first Poisson state", 1e-10);
    check::close(p.probability[1], 2.0 * time * e, "unordered: second Poisson state", 1e-10);
    check::close(p.probability[2], 2.0 * time * time * e, "unordered: third Poisson state", 1e-10);
    check::close(dense_p.probability[2], p.probability[2],
                 "unordered: dense and sparse subnetworks agree", 1e-12);

    return check::report("public sweep algorithms");
}
