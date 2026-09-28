// a chemical reaction network, the rate oracle of the chemical master equation
#pragma once

#include "stochastic/categorical.hpp"
#include "subsweep/subnetwork.hpp"
#include <concepts>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>

namespace subsweep {

// the level of a state, for a reaction network built without one
struct no_level {};

// one reaction: x becomes x + change at rate(x)
struct reaction {
    counts change;
    std::function<real(const counts &)> rate;
};

// a reaction network. A reaction cannot fire where it would make a count
// negative. `level_of`, when given, is a level that every reaction changes by
// at most one. A rate must be nonnegative wherever its reaction can fire, and a
// change must have one entry per species
template <typename Level = no_level>
struct reaction_network {
    array<reaction> reactions;
    Level level_of{};

    // a reaction reaches x from x - change, at that state's rate
    [[nodiscard]] array<std::pair<idx, real>> incoming(const counts &x,
                                                       const subnetwork<counts> &D) const {
        array<std::pair<idx, real>> result;
        for (const reaction &r : reactions) {
            if (auto w = shifted(x, r.change, -1)) {
                if (const auto j = D.find(*w)) {
                    if (real rate = propensity(r, *w); rate > 0.0) {
                        result.push_back({*j, rate});
                    }
                }
            }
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

    [[nodiscard]] real total_rate(const counts &x) const {
        real total = 0.0;
        for (const reaction &r : reactions) {
            if (shifted(x, r.change, 1)) {
                total += propensity(r, x);
            }
        }
        return total;
    }

    [[nodiscard]] counts sample_exit(const counts &x, const subnetwork<counts> &D,
                                     num::rng &random) const {
        array<counts> boundary;
        array<real> weight;
        for (auto &[y, rate] : transitions(x)) {
            if (!D.find(y)) {
                boundary.push_back(std::move(y));
                weight.push_back(rate);
            }
        }
        if (boundary.empty()) {
            throw std::runtime_error("the state has no transition out of the subnetwork");
        }
        return boundary[num::sample_categorical(view<const real>(weight), random)];
    }

    [[nodiscard]] array<std::pair<counts, real>> transitions(const counts &x) const {
        array<std::pair<counts, real>> result;
        for (const reaction &r : reactions) {
            if (auto y = shifted(x, r.change, 1)) {
                if (real rate = propensity(r, x); rate > 0.0) {
                    result.push_back({std::move(*y), rate});
                }
            }
        }
        return result;
    }

    [[nodiscard]] idx level(const counts &x) const
    requires(!std::same_as<Level, no_level>)
    {
        return static_cast<idx>(level_of(x));
    }

  private:
    // the rate of r at a state where it can fire
    [[nodiscard]] static real propensity(const reaction &r, const counts &x) {
        real rate = r.rate(x);
        if (!(rate >= 0.0)) {
            throw std::invalid_argument("a reaction rate is negative or not a number");
        }
        return rate;
    }

    // x + sign * change, or nothing when a count would be negative
    [[nodiscard]] static std::optional<counts> shifted(const counts &x, const counts &change,
                                                       int sign) {
        if (change.size() != x.size()) {
            throw std::invalid_argument("a reaction's change must have one entry per species");
        }
        counts y = x;
        for (idx species = 0; species < y.size(); ++species) {
            y[species] += sign * change[species];
            if (y[species] < 0) {
                return std::nullopt;
            }
        }
        return y;
    }
};

reaction_network(array<reaction>) -> reaction_network<>;

template <typename Level>
reaction_network(array<reaction>, Level) -> reaction_network<Level>;

} // namespace subsweep
