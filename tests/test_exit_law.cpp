/// @file tests/test_exit_law.cpp
/// @brief The first-exit law of one subnetwork, against closed forms.
///
/// Section 2 of the paper is arithmetic on Z = R^-1, so every case here is one
/// where Z can be written down. A sign error or a transposed index shows up as
/// a wrong number rather than as a plausible one.

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

namespace {

/// A subnetwork on a fixed list of states, which is what a hand-built test wants.
template <typename Rates>
auto on_states(const Rates &rates, array<counts> states, matrix_structure<counts> structure = {}) {
    return restrict_to(rates, std::move(states), std::move(structure));
}

first_exit_law solve(const restriction<counts> &network, view<const idx> current,
                     view<const idx> multiplicity, bool cut_time = false) {
    dense_solver workspace;
    return solve_first_exit(network, current, multiplicity, workspace, cut_time);
}

} // namespace

/// Pure birth through {x, x+1}: the chain must pass through both states, so it
/// spends 1/lambda in each and leaves after 2/lambda on average.
void test_pure_birth_sweep_is_two_steps() {
    const real lambda = 2.5;
    auto network = on_states(pure_birth(lambda), {counts{0}, counts{1}});
    const array<idx> here{0}, one{1};
    const first_exit_law law = solve(network, here, one);

    check::that(law.size() == 2, "pure birth: subnetwork holds both states");
    // Only state 1 can leave, so the last internal state is certainly 1.
    const num::vec last = law.last_inside_distribution(0);
    check::close(last[0], 0.0, "pure birth: cannot leave from the first state");
    check::close(last[1], 1.0, "pure birth: leaves from the second");
    check::close(law.conditional_expected_exit_time(0, 1), 2.0 / lambda,
                 "pure birth: mean sweep duration");
    check::done("pure birth sweep is two steps");
}

/// Widening the subnetwork to k states widens the sweep to k / lambda.
void test_pure_birth_sweep_scales_with_width() {
    const real lambda = 1.5;
    for (idx width = 1; width <= 5; ++width) {
        array<counts> states;
        for (idx k = 0; k < width; ++k) {
            states.push_back(counts{static_cast<int>(k)});
        }
        auto network = on_states(pure_birth(lambda), states);
        const array<idx> here{0}, one{1};
        const first_exit_law law = solve(network, here, one);
        check::close(
            law.conditional_expected_exit_time(0, width - 1), static_cast<real>(width) / lambda,
            "pure birth: expected sweep duration over " + std::to_string(width) + " states");
    }
    check::done("pure birth sweep scales with width");
}

/// The occupation row is the expected time at each state before exit. Under pure
/// birth every state ahead is visited exactly once, for 1/lambda each.
void test_occupation_row_is_time_per_state() {
    const real lambda = 4.0;
    auto network = on_states(pure_birth(lambda), {counts{0}, counts{1}, counts{2}});
    const array<idx> here{0}, one{1};
    first_exit_law law = solve(network, here, one);
    for (idx j = 0; j < 3; ++j) {
        check::close(law.occupation(0, j), 1.0 / lambda,
                     "pure birth: time at state " + std::to_string(j));
    }
    // Starting at the middle state, the one behind is never reached.
    const array<idx> middle{1};
    law = solve(network, middle, one);
    check::close(law.occupation(0, 0), 0.0, "pure birth: the state behind is never visited");
    check::close(law.occupation(0, 1), 1.0 / lambda, "pure birth: time at the start");
    check::done("occupation row is time per state");
}

/// A symmetric walk on {-r, ..., r} exits when it first reaches -(r+1) or r+1,
/// so gambler's ruin gives (r+1)^2 steps from the origin. Each step has total
/// rate 2, halving that in time.
void test_symmetric_walk_exit_time() {
    constexpr int radius = 4;
    array<counts> states;
    for (int x = -radius; x <= radius; ++x) {
        states.push_back(counts{x});
    }
    auto network = on_states(random_walk(0.0), states);
    const idx origin = *network.find(counts{0});
    const array<idx> here{origin}, one{1};
    const first_exit_law law = solve(network, here, one, true);

    // q = Z 1 is the expected time to exit from each state.
    check::that(law.expected_exit_times.has_value(), "walk: the cut-time rule asked for q = Z 1");
    constexpr int barrier = radius + 1;
    check::close((*law.expected_exit_times)[origin], static_cast<real>(barrier * barrier) / 2.0,
                 "walk: expected exit time from the origin", 1e-12);
    // By symmetry the walk is equally likely to leave from either end.
    const num::vec last = law.last_inside_distribution(origin);
    check::close(last[*network.find(counts{-radius})], last[*network.find(counts{radius})],
                 "walk: symmetric exit sides", 1e-12);
    check::done("symmetric walk exit time");
}

/// u = Z^T rho sums the occupation rows against the current distribution, and
/// its total is the expected exit time of that distribution.
void test_occupation_of_rho_totals_the_exit_time() {
    const real lambda = 2.0;
    auto network = on_states(pure_birth(lambda), {counts{0}, counts{1}, counts{2}});
    const array<idx> both{0, 1}, counts_at{3, 1};
    const first_exit_law law = solve(network, both, counts_at);

    num::vec rho(network.size(), 0.0);
    rho[0] = 0.75;
    rho[1] = 0.25;
    dense_solver workspace;
    const first_exit_law distribution_law = solve_first_exit(network, std::move(rho), workspace);

    const num::vec &u = law.expected_occupation_times;
    check::that(distribution_law.current.empty() && distribution_law.occupation.rows() == 0,
                "mixture: a distribution solve does not form inverse rows");
    real total = 0.0;
    for (idx j = 0; j < u.size(); ++j) {
        total += u[j];
        check::close(distribution_law.expected_occupation_times[j], u[j],
                     "mixture: one transpose solve matches weighted inverse rows");
    }
    // Three quarters of the mass starts at state 0 and takes 3/lambda; a quarter
    // starts at state 1 and takes 2/lambda.
    check::close(total, (0.75 * 3.0 + 0.25 * 2.0) / lambda, "mixture: expected exit time");
    check::done("occupation of rho totals the exit time");
}

/// The exit rates w = R 1 vanish on the interior and carry the leaving rate on
/// the boundary.
void test_exit_rates_are_boundary_only() {
    auto network = on_states(random_walk(0.0), {counts{-1}, counts{0}, counts{1}});
    const auto w = network.exit_rates();
    check::close(w[*network.find(counts{0})], 0.0, "walk: the interior state cannot leave");
    check::close(w[*network.find(counts{-1})], 1.0, "walk: the lower boundary leaks at rate 1");
    check::close(w[*network.find(counts{1})], 1.0, "walk: the upper boundary leaks at rate 1");
    check::done("exit rates are boundary only");
}

/// A state the sweep was not solved for has no row, and asking for one is a
/// mistake worth reporting rather than a silent zero.
void test_asking_for_an_unsolved_state_is_rejected() {
    auto network = on_states(pure_birth(1.0), {counts{0}, counts{1}});
    const array<idx> here{0}, one{1};
    const first_exit_law law = solve(network, here, one);
    bool threw = false;
    try {
        (void)law.row_for(1);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check::that(threw, "an unsolved state is rejected");
    check::done("asking for an unsolved state is rejected");
}

int main() {
    std::printf("exit law\n");
    test_pure_birth_sweep_is_two_steps();
    test_pure_birth_sweep_scales_with_width();
    test_occupation_row_is_time_per_state();
    test_symmetric_walk_exit_time();
    test_occupation_of_rho_totals_the_exit_time();
    test_exit_rates_are_boundary_only();
    test_asking_for_an_unsolved_state_is_rejected();
    return check::report("exit law");
}
