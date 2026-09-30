// the public ordered and unordered subsweep algorithms

#include "check.hpp"
#include "models.hpp"
#include "quadrature/talbot.hpp"
#include <cmath>

using namespace subsweep;
using namespace fixtures;

// Poisson with mean (up / down)(1 - e^{-down time}), the birth-death law from zero
real poisson_density(int n, real up, real down, real time) {
    real mean = up / down * (1.0 - std::exp(-down * time));
    return std::exp(-mean + n * std::log(mean) - std::lgamma(n + 1.0));
}

int main() {
    auto rates = pure_birth(2.0);
    // capacity one makes D exactly the entrances
    sweep_settings one_state{.capacity = 1, .regime = regime::dense};

    auto trajectories = ordered_subsweep(rates, counts{0}, 1, 1.1, one_state).trajectories;
    check::that(trajectories[0].states.size() == 4, "ordered: two exits and the final time");
    check::that(trajectories[0].sweeps() == 2, "ordered: the repeated final state is not a sweep");
    check::that(trajectories[0].states[2] == counts{2},
                "ordered: exits advance the pure-birth chain");
    check::close(trajectories[0].times[1], 0.5, "ordered: first conditional expected exit time");
    check::close(trajectories[0].times[2], 1.0, "ordered: second conditional expected exit time");

    sweep_settings limited_settings = one_state;
    limited_settings.sweep_limit = 1;
    auto limited = ordered_subsweep(rates, counts{0}, 1, 100.0, limited_settings).trajectories;
    check::that(limited[0].sweeps() == 1, "ordered: sweep limit stops after one exit");
    check::close(limited[0].times.back(), 0.5,
                 "ordered: sweep limit preserves the time actually reached");

    // each boundary distribution of pure birth is one state, so resampling is exact
    auto sequence = unordered_subsweep(rates, counts{0}, 3, one_state);
    check::that(sequence.sweeps() == 3, "unordered: requested sweeps are recorded");

    auto sampled_only =
        unordered_subsweep(sampled_random_walk{random_walk{0.3}}, counts{0}, 3, one_state);
    check::that(sampled_only.sweeps() == 3,
                "unordered: transitions(x) is not required to sample a population");

    sweep_settings sparse_one_state = one_state;
    sparse_one_state.regime = regime::sparse;
    auto sparse_sequence = unordered_subsweep(rates, counts{0}, 3, sparse_one_state);
    check::that(sparse_sequence.sweeps() == 3,
                "unordered: the sparse regime records the requested sweeps");

    // a reused factor and a fresh one must sample the same walk
    auto walk = random_walk(0.3);
    sweep_settings window{.capacity = 5, .depth = 2, .regime = regime::dense};
    sweep_settings refactored = window;
    refactored.regime = regime::sparse;
    auto reused = ordered_subsweep(walk, counts{0}, 1, 5.0, window).trajectories;
    auto fresh = ordered_subsweep(walk, counts{0}, 1, 5.0, refactored).trajectories;
    check::that(fresh[0].states == reused[0].states, "ordered: reuse keeps the sampled path");
    real worst = 0.0;
    for (idx k = 0; k < fresh[0].times.size(); ++k) {
        worst = std::max(worst, std::abs(fresh[0].times[k] - reused[0].times[k]));
    }
    check::close(worst, 0.0, "ordered: reuse keeps the exit times", 1e-10);
    idx reuses = 0;
    auto counted_Z = [&](const subnetwork<counts> &D, auto previous) {
        auto Z = num::lu(D.matrix(), num::no_pivot, previous, D.changed());
        reuses += Z.reused() ? 1 : 0;
        return Z;
    };
    (void)detail::ordered_sweeps(walk, counts{0}, 1, 5.0,
                                 detail::capacity_selection<counts>(walk, window), counted_Z,
                                 window.sweep_limit, window.negligible_rate, window.seed);
    check::that(reuses > 0, "ordered: aligned walk subnetworks reuse the factor");

    constexpr real time = 0.7;
    auto p = reconstruct_density(sequence, num::talbot_contour(time, 24), false);
    auto sparse_p = reconstruct_density(sparse_sequence, num::talbot_contour(time, 24), false);
    real e = std::exp(-2.0 * time);
    check::close(p.probability[0], e, "unordered: first Poisson state", 1e-10);
    check::close(p.probability[1], 2.0 * time * e, "unordered: second Poisson state", 1e-10);
    check::close(p.probability[2], 2.0 * time * time * e, "unordered: third Poisson state", 1e-10);
    check::close(sparse_p.probability[2], p.probability[2],
                 "unordered: the dense and sparse regimes agree", 1e-12);

    // resampling drops mass, so the density is a lower bound that tightens with
    // the particle count
    constexpr real up = 2.0, down = 1.0, horizon = 3.0;
    auto births_and_deaths = birth_death(up, down);
    auto resampled_density = [&](idx particles) {
        sweep_settings entrances_only{.capacity = 1,
                                      .regime = regime::sparse,
                                      .samples = particles,
                                      .negligible_mass = 1e-12};
        auto resampled = unordered_subsweep(births_and_deaths, counts{0}, 200, entrances_only);
        return reconstruct_density(resampled, num::talbot_contour(horizon, 24), false);
    };
    auto few = resampled_density(10);
    auto many = resampled_density(1000);
    for (const auto *density : {&few, &many}) {
        real worst_excess = -1.0;
        for (idx i = 0; i < density->states.size(); ++i) {
            real exact = poisson_density(density->states[i][0], up, down, horizon);
            worst_excess = std::max(worst_excess, density->probability[i] - exact);
        }
        check::that(worst_excess < 1e-9, "unordered: resampling never adds probability");
    }
    auto mass = [](const distribution<counts> &density) {
        real total = 0.0;
        for (real p : density.probability) {
            total += p;
        }
        return total;
    };
    check::that(mass(few) < 0.99, "unordered: ten particles drop part of the support");
    check::that(mass(many) > mass(few), "unordered: more particles keep more of the mass");
    real distance = 0.0;
    for (idx i = 0; i < many.states.size(); ++i) {
        real exact = poisson_density(many.states[i][0], up, down, horizon);
        distance += std::abs(many.probability[i] - exact) / 2.0;
    }
    check::that(distance < 5e-3, "unordered: a thousand particles recover the Poisson law");

    // pure birth through one-state subnetworks has one path, so its density is
    // exactly Poisson
    sweep_settings kept = one_state;
    kept.keep_subnetworks = true;
    auto birth_path = ordered_subsweep(rates, counts{0}, 1, 30.0, kept);
    auto ordered_p = reconstruct_density(birth_path, num::talbot_contour(time, 24), false);
    real worst_ordered = 0.0;
    for (idx n = 0; n < ordered_p.states.size(); ++n) {
        real exact = std::exp(-2.0 * time + n * std::log(2.0 * time) - std::lgamma(n + 1.0));
        worst_ordered = std::max(worst_ordered, std::abs(ordered_p.probability[n] - exact));
    }
    check::close(worst_ordered, 0.0, "ordered density: pure birth is exactly Poisson", 1e-10);

    // the run sweeps well past t, since paths that exit every D before t lose their mass
    auto chain = birth_death(2.0, 1.0);
    sweep_settings small{
        .capacity = 3, .depth = 1, .regime = regime::sparse, .keep_subnetworks = true};
    auto walkers_run = ordered_subsweep(chain, counts{0}, 1000, 20.0, small);
    auto walkers_p = reconstruct_density(walkers_run, num::talbot_contour(3.0, 24), false);
    real ordered_distance = 0.0, ordered_mass = 0.0;
    for (idx i = 0; i < walkers_p.states.size(); ++i) {
        real exact = poisson_density(walkers_p.states[i][0], 2.0, 1.0, 3.0);
        ordered_distance += std::abs(walkers_p.probability[i] - exact) / 2.0;
        ordered_mass += walkers_p.probability[i];
    }
    check::close(ordered_mass, 1.0, "ordered density: a long run keeps all the mass", 1e-6);
    check::that(ordered_distance < 0.02,
                "ordered density: a thousand walkers give the Poisson law");

    return check::report("public sweep algorithms");
}
