// the public walker and population subsweep algorithms

#include "check.hpp"
#include "models.hpp"
#include "quadrature/talbot.hpp"
#include <cmath>

using namespace subsweep;
using namespace fixtures;

// Poisson with mean (up / down)(1 - e^{-down time}), the birth-death distribution from zero
real poisson_density(int n, real up, real down, real time) {
    real mean = up / down * (1.0 - std::exp(-down * time));
    return std::exp(-mean + n * std::log(mean) - std::lgamma(n + 1.0));
}

int main() {
    auto rates = pure_birth(2.0);
    // capacity one makes D exactly the entrances
    sweep_settings one_state{.capacity = 1, .regime = regime::dense};

    num::rng random(7);
    auto physical = sample_reversible_sweep(
        rates, array<state<1>>{{0}}, state<1>{0}, array<real>{0.0},
        [](const state<1> &) { return 1.0; }, random);
    check::that(physical.exit_time > 0.0, "reversible sweep: exit time is positive");
    check::that(physical.interior_states == array<state<1>>{{0}},
                "reversible sweep: the chain starts at the entrance");
    check::that(physical.first_exterior == state<1>{1},
                "reversible sweep: the sample reaches the exterior state");

    auto trajectories = subsweep_walkers(rates, state<1>{0}, 1, 1.1, one_state).trajectories;
    check::that(trajectories[0].states.size() == 4, "walker: two exits and the final time");
    check::that(trajectories[0].sweeps() == 2, "walker: the repeated final state is not a sweep");
    check::that(trajectories[0].states[2] == state<1>{2},
                "walker: exits advance the pure-birth chain");
    check::close(trajectories[0].times[1], 0.5,
                 "walker: first conditional expected sweep duration");
    check::close(trajectories[0].times[2], 1.0,
                 "walker: second conditional expected sweep duration");

    sweep_settings limited_settings = one_state;
    limited_settings.sweep_limit = 1;
    auto limited = subsweep_walkers(rates, state<1>{0}, 1, 100.0, limited_settings).trajectories;
    check::that(limited[0].sweeps() == 1, "walker: sweep limit stops after one exit");
    check::close(limited[0].times.back(), 0.5,
                 "walker: sweep limit preserves the time actually reached");

    // each boundary distribution of pure birth is one state, so resampling is exact
    auto sequence = subsweep_population(rates, state<1>{0}, 3, one_state);
    check::that(sequence.sweeps() == 3, "population: requested sweeps are recorded");

    sweep_settings lu_sampling = one_state;
    lu_sampling.sampling = boundary_sampling::lu;
    auto lu_trajectories = subsweep_walkers(rates, state<1>{0}, 1, 1.1, lu_sampling).trajectories;
    check::that(lu_trajectories[0].states == trajectories[0].states,
                "walker: LU sampling follows the same one-path chain");
    auto lu_sequence = subsweep_population(rates, state<1>{0}, 3, lu_sampling);
    check::that(lu_sequence.sweeps() == 3, "population: LU sampling records the requested sweeps");

    auto supplied =
        subsweep_population(rates, state<1>{0}, 2, array<state<1>>{{0}, {1}, {2}}, one_state);
    check::that(supplied.transforms.front().R.n_rows() == 3,
                "population: a supplied initial subnetwork is used");

    auto sampled_only =
        subsweep_population(sampled_random_walk{random_walk{0.3}}, state<1>{0}, 3, one_state);
    check::that(sampled_only.sweeps() == 3,
                "population: transitions(x) is not required to sample a population");

    sweep_settings sparse_one_state = one_state;
    sparse_one_state.regime = regime::sparse;
    auto sparse_sequence = subsweep_population(rates, state<1>{0}, 3, sparse_one_state);
    check::that(sparse_sequence.sweeps() == 3,
                "population: the sparse regime records the requested sweeps");

    // a reused factor and a fresh one must sample the same walk
    auto walk = random_walk(0.3);
    sweep_settings window{.capacity = 5, .depth = 2, .regime = regime::dense};
    sweep_settings refactored = window;
    refactored.regime = regime::sparse;
    auto reused = subsweep_walkers(walk, state<1>{0}, 1, 5.0, window).trajectories;
    auto fresh = subsweep_walkers(walk, state<1>{0}, 1, 5.0, refactored).trajectories;
    check::that(fresh[0].states == reused[0].states, "walker: reuse keeps the sampled path");
    real worst = 0.0;
    for (idx k = 0; k < fresh[0].times.size(); ++k) {
        worst = std::max(worst, std::abs(fresh[0].times[k] - reused[0].times[k]));
    }
    check::close(worst, 0.0, "walker: reuse keeps the exit times", 1e-10);

    reversible_leveled_walk reversible{{0.3}};
    sweep_settings block_lu = window;
    block_lu.regime = regime::block;
    sweep_settings block_cholesky = window;
    block_cholesky.regime = regime::block_cholesky;
    sweep_settings dense = window;
    auto by_lu = subsweep_walkers(reversible, state<1>{0}, 1, 5.0, block_lu).trajectories;
    auto by_cholesky =
        subsweep_walkers(reversible, state<1>{0}, 1, 5.0, block_cholesky).trajectories;
    auto by_dense = subsweep_walkers(reversible, state<1>{0}, 1, 5.0, dense).trajectories;
    check::that(by_cholesky[0].states == by_lu[0].states,
                "walker: block Cholesky and block LU sample the same path");
    check::that(by_dense[0].states == by_lu[0].states,
                "walker: dense Cholesky and block LU sample the same path");
    for (idx k = 0; k < by_lu[0].times.size(); ++k) {
        check::close(by_cholesky[0].times[k], by_lu[0].times[k],
                     "walker: block Cholesky and block LU give the same times", 1e-10);
        check::close(by_dense[0].times[k], by_lu[0].times[k],
                     "walker: dense Cholesky and block LU give the same times", 1e-10);
    }

    idx reuses = 0;
    auto counted_Z = [&](const subnetwork<state<1>> &D, auto previous) {
        auto Z = num::lu(D.matrix(), num::no_pivot, previous, D.changed());
        reuses += Z.reused() ? 1 : 0;
        return Z;
    };
    auto counted_score = [&](const auto &D, const auto &rho, const auto &u, const auto &Z) {
        return shedding_scores(walk, D, rho, u, Z, window);
    };
    (void)sweep_walkers(walk, state<1>{0}, 1, 5.0, capacity_selection<state<1>>(walk, window),
                        counted_Z, counted_score, window.sweep_limit, window.seed);
    check::that(reuses > 0, "walker: aligned walk subnetworks reuse the factor");

    constexpr real time = 0.7;
    auto p = reconstruct_density(sequence, num::real_talbot_contour(time, 24), false);
    auto sparse_p = reconstruct_density(sparse_sequence, num::real_talbot_contour(time, 24), false);
    real e = std::exp(-2.0 * time);
    check::close(p.probability[0], e, "population: first Poisson state", 1e-10);
    check::close(p.probability[1], 2.0 * time * e, "population: second Poisson state", 1e-10);
    check::close(p.probability[2], 2.0 * time * time * e, "population: third Poisson state", 1e-10);
    check::close(sparse_p.probability[2], p.probability[2],
                 "population: the dense and sparse regimes agree", 1e-12);

    // importance weighting corrects the sampled entrance support, and the
    // The normalized density converges as the walker count increases.
    constexpr real up = 2.0, down = 1.0, horizon = 3.0;
    auto births_and_deaths = birth_death(up, down);
    auto resampled_density = [&](idx walkers) {
        sweep_settings entrances_only{
            .capacity = 1, .regime = regime::sparse, .walkers = walkers, .negligible_mass = 1e-12};
        auto resampled = subsweep_population(births_and_deaths, state<1>{0}, 200, entrances_only);
        return reconstruct_density(resampled, num::real_talbot_contour(horizon, 24));
    };
    auto few = resampled_density(10);
    auto many = resampled_density(1000);
    auto distance = [&](const distribution<state<1>> &density) {
        real total = 0.0;
        for (idx i = 0; i < density.states.size(); ++i) {
            real exact = poisson_density(density.states[i][0], up, down, horizon);
            total += std::abs(density.probability[i] - exact) / 2.0;
        }
        return total;
    };
    check::that(distance(many) < distance(few),
                "population: more walkers improve the resampled density");
    check::that(distance(many) < 2e-2, "population: a thousand walkers recover the Poisson distribution");

    // At zero frequency, every resampled transfer must reproduce a probability
    // distribution rather than the exact boundary distribution restricted to sampled states.
    sweep_settings resampling_check{
        .capacity = 1, .regime = regime::sparse, .walkers = 10, .negligible_mass = 1e-12};
    auto resampled = subsweep_population(births_and_deaths, state<1>{0}, 20, resampling_check);
    num::vec<real> a(resampled.transforms.front().R.n_rows(), 0.0);
    a[resampled.initial_row] = 1.0;
    for (idx r = 0; r + 1 < resampled.transforms.size(); ++r) {
        auto Z = sparse_lu(num::transpose(resampled.transforms[r].R));
        num::vec<real> x = num::solve(Z, a);
        const num::spmat &T = resampled.transforms[r].T;
        a = num::vec<real>(T.n_rows(), 0.0);
        for (idx i = 0; i < T.n_rows(); ++i) {
            for (idx entry = T.row_ptr()[i]; entry < T.row_ptr()[i + 1]; ++entry) {
                a[i] += T.values()[entry] * x[T.col_idx()[entry]];
            }
        }
        real mass = 0.0;
        for (real value : a) {
            mass += value;
        }
        check::close(mass, 1.0, "population: resampling preserves zero-frequency mass", 1e-10);
    }

    // pure birth through one-state subnetworks has one path, so its density is
    // exactly Poisson
    sweep_settings kept = one_state;
    kept.keep_subnetworks = true;
    auto birth_path = subsweep_walkers(rates, state<1>{0}, 1, 30.0, kept);
    auto ordered_p = reconstruct_density(birth_path, num::real_talbot_contour(time, 24), false);
    real worst_ordered = 0.0;
    for (idx n = 0; n < ordered_p.states.size(); ++n) {
        real exact = std::exp(-2.0 * time + n * std::log(2.0 * time) - std::lgamma(n + 1.0));
        worst_ordered = std::max(worst_ordered, std::abs(ordered_p.probability[n] - exact));
    }
    check::close(worst_ordered, 0.0, "walker density: pure birth is exactly Poisson", 1e-10);

    // the run sweeps well past t, since paths that exit every D before t lose their mass
    auto chain = birth_death(2.0, 1.0);
    sweep_settings small{
        .capacity = 3, .depth = 1, .regime = regime::sparse, .keep_subnetworks = true};
    auto walkers_run = subsweep_walkers(chain, state<1>{0}, 1000, 20.0, small);
    auto walkers_p = reconstruct_density(walkers_run, num::real_talbot_contour(3.0, 24), false);
    real ordered_distance = 0.0, ordered_mass = 0.0;
    for (idx i = 0; i < walkers_p.states.size(); ++i) {
        real exact = poisson_density(walkers_p.states[i][0], 2.0, 1.0, 3.0);
        ordered_distance += std::abs(walkers_p.probability[i] - exact) / 2.0;
        ordered_mass += walkers_p.probability[i];
    }
    check::close(ordered_mass, 1.0, "walker density: a long run keeps all the mass", 1e-6);
    check::that(ordered_distance < 0.02, "walker density: a thousand walkers give the Poisson distribution");

    return check::report("public sweep algorithms");
}
