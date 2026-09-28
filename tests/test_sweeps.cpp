// the public ordered and unordered subsweep algorithms

#include "check.hpp"
#include "models.hpp"
#include "quadrature/talbot.hpp"
#include "stochastic/categorical.hpp"
#include <cmath>

using namespace subsweep;
using namespace fixtures;

// multinomial resampling of q onto `particles` equally weighted particles
auto resampling(idx particles) {
    return [particles](const unordered_map<counts, real> &q, num::rng &random) {
        array<counts> states;
        array<real> weights;
        real total = 0.0;
        for (const auto &[x, mass] : q) {
            states.push_back(x);
            weights.push_back(mass);
            total += mass;
        }
        num::categorical_sampler sample(weights);
        unordered_map<counts, real> rho;
        for (idx particle = 0; particle < particles; ++particle) {
            rho[states[sample(random)]] += total / static_cast<real>(particles);
        }
        return rho;
    };
}

// the birth-death density at `time` from zero, a Poisson law with mean
// (up / down)(1 - e^{-down time})
real poisson_density(int n, real up, real down, real time) {
    real mean = up / down * (1.0 - std::exp(-down * time));
    return std::exp(-mean + n * std::log(mean) - std::lgamma(n + 1.0));
}

int main() {
    auto rates = pure_birth(2.0);
    auto one_state = [&](const array<std::pair<counts, real>> &entrances, const auto *,
                        const auto *) {
        array<counts> states;
        for (const auto &[x, weight] : entrances) {
            states.push_back(x);
        }
        return states;
    };
    auto compute_Z = [](const auto &D, auto) { return num::lu(D.matrix(), num::no_pivot); };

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

    auto exact_boundary = [](const unordered_map<counts, real> &q, num::rng &) { return q; };
    auto sequence = unordered_subsweep(rates, counts{0}, 3, one_state, compute_Z, exact_boundary);
    check::that(sequence.sweeps() == 3, "unordered: requested sweeps are recorded");

    auto sparse_Z = [](const auto &D, auto) { return num::lu(D.matrix(), num::sparse); };
    auto dense_sequence =
        unordered_subsweep(rates, counts{0}, 3, one_state, sparse_Z, exact_boundary);
    check::that(dense_sequence.sweeps() == 3,
                "unordered: the sparse regime records the requested sweeps");

    // every walk subnetwork has five states, so successive matrices differ
    // only at the slots the walk left behind
    auto walk = random_walk(0.3);
    auto neighborhood = [&](const array<std::pair<counts, real>> &entrances, const auto *,
                        const auto *) {
        return enumerate_states(walk, array<counts>{entrances.front().first}, 2);
    };
    idx reuses = 0;
    auto reused_Z = [&](const auto &D, auto previous) {
        auto Z = num::lu(D.matrix(), num::no_pivot, previous, D.changed());
        if (Z.reused()) {
            ++reuses;
        }
        return Z;
    };
    auto fresh = ordered_subsweep(walk, counts{0}, 1, 5.0, neighborhood, compute_Z);
    auto reused = ordered_subsweep(walk, counts{0}, 1, 5.0, neighborhood, reused_Z);
    check::that(fresh[0].states == reused[0].states, "ordered: reuse keeps the sampled path");
    real worst = 0.0;
    for (idx k = 0; k < fresh[0].times.size(); ++k) {
        worst = std::max(worst, std::abs(fresh[0].times[k] - reused[0].times[k]));
    }
    check::close(worst, 0.0, "ordered: reuse keeps the exit times", 1e-10);
    check::that(reuses > 0, "ordered: aligned walk subnetworks reuse the factor");

    constexpr real time = 0.7;
    auto p = reconstruct_density(sequence, num::talbot_contour(time, 24), false);
    auto dense_p = reconstruct_density(dense_sequence, num::talbot_contour(time, 24), false);
    real e = std::exp(-2.0 * time);
    check::close(p.probability[0], e, "unordered: first Poisson state", 1e-10);
    check::close(p.probability[1], 2.0 * time * e, "unordered: second Poisson state", 1e-10);
    check::close(p.probability[2], 2.0 * time * time * e, "unordered: third Poisson state", 1e-10);
    check::close(dense_p.probability[2], p.probability[2],
                 "unordered: dense and sparse subnetworks agree", 1e-12);


    // Resampling keeps only the sampled support of each exit distribution, and
    // reconstruction carries mass only into the next D, so a dropped state loses
    // its mass. The density is then a lower bound that tightens with the
    // particle count. D is the entrances alone, so every exit is resampled
    constexpr real up = 2.0, down = 1.0, horizon = 3.0;
    auto births_and_deaths = birth_death(up, down);
    auto entrances_only = [](const array<std::pair<counts, real>> &entrances, const auto *,
                             const auto *) {
        array<counts> states;
        for (const auto &[x, weight] : entrances) {
            states.push_back(x);
        }
        return states;
    };
    auto resampled_density = [&](idx particles) {
        auto resampled = unordered_subsweep(births_and_deaths, counts{0}, 200, entrances_only,
                                            sparse_Z, resampling(particles), 1e-12);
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

    return check::report("public sweep algorithms");
}
