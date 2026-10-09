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
// traversed end to end and its expected sweep duration from the lowest is exactly
// k / lambda
inline auto pure_birth(real lambda) {
    return reaction_network<1>{{reaction<1>{{1}, [lambda](const state<1> &) { return lambda; }}}};
}

// birth at `up`, death at `down` per unit, on the non-negative integers.
//
// Reversible with pi_i proportional to (up/down)^i / i!, which makes it the
// model for the symmetrized factorizations
inline auto birth_death(real up, real down) {
    return reaction_network<1>{
        {reaction<1>{{1}, [up](const state<1> &) { return up; }},
         reaction<1>{{-1}, [down](const state<1> &x) { return down * x[0]; }}}};
}

// pi(x) for `birth_death`, unnormalized
inline real birth_death_measure(const state<1> &x, real up, real down) {
    real weight = 1.0;
    for (int i = 1; i <= x[0]; ++i) {
        weight *= up / (down * static_cast<real>(i));
    }
    return weight;
}

// a random walk on the integers, biased by `drift`.
//
// Symmetric when `drift` is zero, in which case the expected sweep duration from
// {-r, ..., r} started at the origin is r^2 divided by the step rate
//
// Its states can be negative, so it is not a reaction network. It supplies
// the rate oracle directly: x steps up at rate 1 + drift and down at rate 1
struct random_walk {
    real drift;

    [[nodiscard]] array<std::pair<state<1>, real>> transitions(const state<1> &x) const {
        return {{state<1>{x[0] + 1}, 1.0 + drift}, {state<1>{x[0] - 1}, 1.0}};
    }

    [[nodiscard]] real total_rate(const state<1> &) const { return 2.0 + drift; }

    [[nodiscard]] array<std::pair<idx, real>> incoming(const state<1> &x,
                                                       const subnetwork<state<1>> &D) const {
        array<std::pair<idx, real>> rates;
        if (const auto j = D.find(state<1>{x[0] - 1})) {
            rates.push_back({*j, 1.0 + drift});
        }
        if (const auto j = D.find(state<1>{x[0] + 1})) {
            rates.push_back({*j, 1.0});
        }
        return rates;
    }

    [[nodiscard]] array<std::pair<idx, real>> outgoing(const state<1> &x,
                                                       const subnetwork<state<1>> &D) const {
        array<std::pair<idx, real>> rates;
        for (const auto &[y, rate] : transitions(x)) {
            if (const auto j = D.find(y)) {
                rates.push_back({*j, rate});
            }
        }
        return rates;
    }

    [[nodiscard]] state<1> sample_exterior(const state<1> &x, idx, const subnetwork<state<1>> &D,
                                           num::rng &random) const {
        array<state<1>> boundary;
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

struct reversible_leveled_walk : random_walk {
    [[nodiscard]] idx level(const state<1> &x) const { return static_cast<idx>(x[0] + 1000); }
    [[nodiscard]] real symmetrizer(const state<1> &x) const {
        return std::pow(std::sqrt(1.0 + drift), static_cast<real>(x[0]));
    }
};

static_assert(reversible_oracle<reversible_leveled_walk, state<1>>);

// the same chain without transitions(x), for interfaces that can only assemble
// rates on a supplied subnetwork and sample one exterior state
struct sampled_random_walk {
    random_walk rates;

    [[nodiscard]] real total_rate(const state<1> &x) const { return rates.total_rate(x); }

    [[nodiscard]] array<std::pair<idx, real>> outgoing(const state<1> &x,
                                                       const subnetwork<state<1>> &D) const {
        return rates.outgoing(x, D);
    }

    [[nodiscard]] array<std::pair<idx, real>> incoming(const state<1> &x,
                                                       const subnetwork<state<1>> &D) const {
        return rates.incoming(x, D);
    }

    [[nodiscard]] state<1> sample_exterior(const state<1> &x, idx i, const subnetwork<state<1>> &D,
                                           num::rng &random) const {
        return rates.sample_exterior(x, i, D, random);
    }
};

static_assert(split_rate_oracle<sampled_random_walk, state<1>>);
static_assert(!listed_oracle<sampled_random_walk, state<1>>);

// two species binding: S + E -> C -> S + E, and C -> P + E.
//
// Small enough to reconstruct exactly and non-reversible, so it exercises the
// behavior the birth-death models do not
inline auto michaelis_menten(real bind, real unbind, real catalyse) {
    return reaction_network<4>{
        {reaction<4>{{-1, -1, 1, 0}, [bind](const state<4> &x) { return bind * x[0] * x[1]; }},
         reaction<4>{{1, 1, -1, 0}, [unbind](const state<4> &x) { return unbind * x[2]; }},
         reaction<4>{{0, 1, -1, 1}, [catalyse](const state<4> &x) { return catalyse * x[2]; }}}};
}

} // namespace fixtures
