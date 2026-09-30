// chains with known answers, shared by the suites.
//
// Every model here is one whose first-exit quantities can be written down, so
// the tests compare against arithmetic rather than against a previous run
#pragma once

#include <cmath>
#include <subsweep.hpp>

namespace fixtures {

using namespace subsweep;

// pure birth at rate `lambda`: x goes to x+1 and never back.
//
// Every state has one exit, so a subnetwork of k consecutive states is
// traversed end to end and its expected exit time from the lowest is exactly
// k / lambda
inline auto pure_birth(real lambda) {
    return reaction_network{{reaction{{1}, [lambda](const counts &) { return lambda; }}}};
}

// birth at `up`, death at `down` per unit, on the non-negative integers.
//
// Reversible with pi_i proportional to (up/down)^i / i!, which makes it the
// model for the symmetrized factorizations
inline auto birth_death(real up, real down) {
    return reaction_network{{reaction{{1}, [up](const counts &) { return up; }},
                             reaction{{-1}, [down](const counts &x) { return down * x[0]; }}}};
}

// pi(x) for `birth_death`, unnormalized
inline real birth_death_measure(const counts &x, real up, real down) {
    real weight = 1.0;
    for (int i = 1; i <= x[0]; ++i) {
        weight *= up / (down * static_cast<real>(i));
    }
    return weight;
}

// a random walk on the integers, biased by `drift`.
//
// Symmetric when `drift` is zero, in which case the expected exit time from
// {-r, ..., r} started at the origin is r^2 divided by the step rate
//
// Its states can be negative, so it is not a reaction network. It supplies
// the rate oracle directly: x steps up at rate 1 + drift and down at rate 1
struct random_walk {
    real drift;

    [[nodiscard]] array<std::pair<counts, real>> transitions(const counts &x) const {
        return {{counts{x[0] + 1}, 1.0 + drift}, {counts{x[0] - 1}, 1.0}};
    }

    [[nodiscard]] array<std::pair<idx, real>> incoming(const counts &x,
                                                       const subnetwork<counts> &D) const {
        array<std::pair<idx, real>> result;
        if (const auto j = D.find(counts{x[0] - 1})) {
            result.push_back({*j, 1.0 + drift});
        }
        if (const auto j = D.find(counts{x[0] + 1})) {
            result.push_back({*j, 1.0});
        }
        return result;
    }

    [[nodiscard]] array<std::pair<idx, real>> outgoing(const counts &x,
                                                       const subnetwork<counts> &D) const {
        array<std::pair<idx, real>> result;
        for (const auto &[y, rate] : transitions(x)) {
            if (const auto j = D.find(y)) {
                result.push_back({*j, rate});
            }
        }
        return result;
    }

    [[nodiscard]] real total_rate(const counts &) const { return 2.0 + drift; }

    [[nodiscard]] counts sample_exit(const counts &x, const subnetwork<counts> &D,
                                     num::rng &random) const {
        array<counts> boundary;
        array<real> weight;
        for (const auto &[y, rate] : transitions(x)) {
            if (!D.find(y)) {
                boundary.push_back(y);
                weight.push_back(rate);
            }
        }
        return boundary[num::sample_categorical(view<const real>(weight), random)];
    }
};

// the same chain without transitions(x), for interfaces that can only assemble
// rates on a supplied subnetwork and sample one exterior state
struct sampled_random_walk {
    random_walk rates;

    [[nodiscard]] array<std::pair<idx, real>> incoming(const counts &x,
                                                       const subnetwork<counts> &D) const {
        return rates.incoming(x, D);
    }

    [[nodiscard]] array<std::pair<idx, real>> outgoing(const counts &x,
                                                       const subnetwork<counts> &D) const {
        return rates.outgoing(x, D);
    }

    [[nodiscard]] real total_rate(const counts &x) const { return rates.total_rate(x); }

    [[nodiscard]] counts sample_exit(const counts &x, const subnetwork<counts> &D,
                                     num::rng &random) const {
        return rates.sample_exit(x, D, random);
    }
};

static_assert(rate_oracle<sampled_random_walk, counts>);
static_assert(!listed_oracle<sampled_random_walk, counts>);

// two species binding: S + E -> C -> S + E, and C -> P + E.
//
// Small enough to reconstruct exactly and non-reversible, so it exercises the
// behavior the birth-death models do not
inline auto michaelis_menten(real bind, real unbind, real catalyse) {
    return reaction_network{
        {reaction{{-1, -1, 1, 0}, [bind](const counts &x) { return bind * x[0] * x[1]; }},
         reaction{{1, 1, -1, 0}, [unbind](const counts &x) { return unbind * x[2]; }},
         reaction{{0, 1, -1, 1}, [catalyse](const counts &x) { return catalyse * x[2]; }}}};
}

} // namespace fixtures
