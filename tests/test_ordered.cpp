/// @file tests/test_ordered.cpp
/// @brief Ordered conditional-mean subsweeping and expected hitting times.

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

namespace {

bool same_paths(const array<conditional_expected_time_trajectory<counts>> &a,
                const array<conditional_expected_time_trajectory<counts>> &b,
                const std::string &what) {
    if (a.size() != b.size()) {
        check::that(false, what + ": walker count");
        return false;
    }
    for (idx walker = 0; walker < a.size(); ++walker) {
        check::that(a[walker].states == b[walker].states,
                    what + ": states of walker " + std::to_string(walker));
        check::that(a[walker].times.size() == b[walker].times.size(),
                    what + ": times of walker " + std::to_string(walker));
        for (idx step = 0; step < std::min(a[walker].times.size(), b[walker].times.size());
             ++step) {
            check::close(a[walker].times[step], b[walker].times[step],
                         what + ": time " + std::to_string(step), 1e-9);
        }
    }
    return true;
}

real reference_hitting_time(real up, real down, int from, int highest) {
    const auto rates = birth_death(up, down);
    array<counts> states;
    for (int x = 1; x <= highest; ++x) {
        states.push_back(counts{x});
    }
    const auto local = restrict_to(rates, std::move(states));
    const idx start = *local.find(counts{from});
    const array<idx> current{start}, one{1};
    dense_solver workspace;
    const auto law = solve_first_exit(local, current, one, workspace, true);
    return (*law.expected_exit_times)[start];
}

} // namespace

void test_mean_paths_are_well_formed() {
    const real horizon = 2.0;
    const auto paths = ordered_expected_time_trajectories(birth_death(1.0, 0.4), counts{3}, 8,
                                                          horizon, options{.capacity = 20});
    check::that(paths.size() == 8, "shape: one path per walker");
    for (const auto &path : paths) {
        check::that(path.times.size() == path.states.size(), "shape: one state per time");
        check::close(path.times.front(), 0.0, "shape: starts at zero");
        check::close(path.times.back(), horizon, "shape: closes at the horizon");
        check::that(path.states.front() == counts{3}, "shape: starts at the initial state");
    }
    check::done("mean paths are well formed");
}

void test_walkers_are_reproducible() {
    const options settings{.capacity = 16};
    const auto first = ordered_expected_time_trajectories(birth_death(1.2, 0.5), counts{2}, 4, 20.0,
                                                          settings, {}, 7);
    const auto again = ordered_expected_time_trajectories(birth_death(1.2, 0.5), counts{2}, 4, 20.0,
                                                          settings, {}, 7);
    (void)same_paths(first, again, "reproducible");
    const auto other = ordered_expected_time_trajectories(birth_death(1.2, 0.5), counts{2}, 4, 20.0,
                                                          settings, {}, 99);
    bool differs = false;
    for (idx walker = 0; walker < first.size(); ++walker) {
        differs = differs || first[walker].states != other[walker].states;
    }
    check::that(differs, "reproducible: another seed changes the walkers");
    check::done("walkers are reproducible");
}

void test_pure_birth_clock_is_exact() {
    const real lambda = 3.0;
    const auto path = ordered_expected_time_trajectories(pure_birth(lambda), counts{0}, 1, 5.0,
                                                         options{.capacity = 6})
                          .front();
    for (idx step = 1; step + 1 < path.states.size(); ++step) {
        check::that(path.states[step][0] > path.states[step - 1][0],
                    "pure birth: the count rises at every sweep");
    }
    const idx reached = path.states[path.states.size() - 2][0];
    const real clock = path.times[path.times.size() - 2];
    check::close(clock, static_cast<real>(reached) / lambda,
                 "pure birth: conditional means add to the exact clock", 1e-9);
    check::done("pure-birth clock is exact");
}

void test_regimes_give_the_same_walkers() {
    array<conditional_expected_time_trajectory<counts>> reference;
    matrix_structure<counts> levels{
        .level = [](const counts &x) { return static_cast<idx>(x[0]); }};
    for (computational_regime regime :
         {computational_regime::dense, computational_regime::block_tridiagonal,
          computational_regime::sparse}) {
        const options settings{.capacity = 18, .regime = regime};
        auto paths = ordered_expected_time_trajectories(birth_death(1.5, 0.6), counts{4}, 5, 1.0,
                                                        settings, levels, 3);
        if (regime == computational_regime::dense) {
            reference = std::move(paths);
        } else {
            (void)same_paths(paths, reference,
                             regime == computational_regime::block_tridiagonal ? "block"
                                                                               : "sparse");
        }
    }
    check::done("regimes give the same walkers");
}

void test_user_written_sweep_uses_the_math_objects_directly() {
    const auto rates = pure_birth(2.0);
    const auto subnetwork = restrict_to(
        rates, array<counts>{{0}, {1}, {2}},
        matrix_structure<counts>{.level = [](const counts &x) { return static_cast<idx>(x[0]); }});
    const array<idx> initial_rows{*subnetwork.find(counts{0})}, walker_counts{1};
    block_tridiagonal_solver solver;
    const first_exit_law exit =
        solve_first_exit(subnetwork, initial_rows, walker_counts, solver, true);
    num::rng random(4);
    const exit_step step = sample_exit_with_expected_duration(subnetwork, exit, counts{0}, random);
    check::that(step.first_outside == counts{3}, "explicit sweep: sampled the exterior state");
    check::close(step.expected_duration, 1.5, "explicit sweep: conditional mean from Z squared",
                 1e-12);
    check::done("user-written sweep uses the math objects directly");
}

void test_direct_matrix_input_needs_only_an_exterior_sampler() {
    const array<idx> rows{0, 0, 1, 1, 2};
    const array<idx> columns{0, 1, 1, 2, 2};
    const array<real> values{2.0, -2.0, 2.0, -2.0, 2.0};
    restriction<counts> subnetwork(array<counts>{{0}, {1}, {2}},
                                   num::spmat::from_triplets(3, 3, rows, columns, values));

    const array<idx> initial_rows{0}, walker_counts{1};
    dense_solver solver;
    const first_exit_law law =
        solve_first_exit(subnetwork, initial_rows, walker_counts, solver, true);
    num::rng random(4);
    const auto sample_outside = [](const counts &last_inside, num::rng &) {
        return counts{last_inside[0] + 1};
    };
    const exit_step step =
        sample_exit_with_expected_duration(subnetwork, law, counts{0}, sample_outside, random);

    check::close(subnetwork.total_rates()[0], 2.0,
                 "direct matrix: total rate comes from the diagonal");
    check::close(subnetwork.exit_rates()[2], 2.0,
                 "direct matrix: exit rate comes from the row sum");
    check::that(step.first_outside == counts{3},
                "direct matrix: caller samples the exterior state");
    check::close(step.expected_duration, 1.5, "direct matrix: first-exit calculation is unchanged",
                 1e-12);
    check::done("direct matrix input needs only an exterior sampler");
}

void test_pure_birth_hitting_time_is_exact() {
    for (idx capacity : {idx{3}, idx{5}, idx{9}}) {
        const real hit = expected_hitting_time(pure_birth(2.0), counts{0}, counts{7},
                                               options{.capacity = capacity});
        check::close(hit, 3.5, "hitting: capacity " + std::to_string(capacity), 1e-9);
    }
    check::done("pure-birth hitting time is exact");
}

void test_birth_death_hitting_time_matches_reference() {
    const real exact = reference_hitting_time(0.8, 1.0, 4, 60);
    const real estimate = expected_hitting_time(birth_death(0.8, 1.0), counts{4}, counts{0},
                                                options{.capacity = 24}, {}, 300, 11);
    check::that(std::abs(estimate - exact) / exact < 0.12,
                "hitting: estimate agrees with the finite reference");
    check::done("birth-death hitting time matches reference");
}

int main() {
    std::printf("ordered subsweeping\n");
    test_mean_paths_are_well_formed();
    test_walkers_are_reproducible();
    test_pure_birth_clock_is_exact();
    test_regimes_give_the_same_walkers();
    test_user_written_sweep_uses_the_math_objects_directly();
    test_direct_matrix_input_needs_only_an_exterior_sampler();
    test_pure_birth_hitting_time_is_exact();
    test_birth_death_hitting_time_matches_reference();
    return check::report("ordered subsweeping");
}
