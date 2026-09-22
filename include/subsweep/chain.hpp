// A continuous-time Markov chain as the rates out of one state.
#pragma once

#include "container/multi_index.hpp"
#include "subsweep/options.hpp"
#include <concepts>
#include <functional>
#include <utility>

namespace subsweep {

using counts = num::multi_index;

// States are values because restrictions and sampled boundaries own them. The
// default state index is hash based; a later overload can admit a custom index
// without changing the rate-oracle or solver concepts.
template <typename State>
concept markov_state = std::regular<State> && requires(const State &state) {
    {std::hash<State>{}(state)}->std::convertible_to<std::size_t>;
};

// `rates(x, add_transition)` calls `add_transition(y, rate)` once for every
// transition x -> y.
// Subnetwork sweeping assumes a time-homogeneous, locally finite chain.
template <typename Rates, typename State>
concept rate_oracle =
    markov_state<State> && std::invocable<const Rates &, const State &, void (*)(State, real)>;

// Optional information used only by a numerical regime. Neither changes the
// Markov chain or the first-exit law.
template <typename State>
struct matrix_structure {
    std::function<idx(const State &)> level;
    std::function<real(const State &)> reversible_weight;
};

template <typename State, rate_oracle<State> Rates>
[[nodiscard]] real total_rate(const Rates &rates, const State &state) {
    real total = 0.0;
    rates(state, [&](const State &, real rate) { total += rate; });
    return total;
}

// Convenience adapter for a reaction network x -> x + change[r].
template <typename Propensity>
[[nodiscard]] auto reaction_rates(array<array<int>> changes, Propensity propensity) {
    return [changes = std::move(changes),
            propensity = std::move(propensity)](const counts &state, auto &&add_transition) {
        for (idx reaction = 0; reaction < changes.size(); ++reaction) {
            const real rate = propensity(state, reaction);
            if (!(rate > 0.0)) {
                continue;
            }
            counts destination = state;
            bool reachable = true;
            for (idx species = 0; species < changes[reaction].size(); ++species) {
                destination[species] += changes[reaction][species];
                reachable = reachable && destination[species] >= 0;
            }
            if (reachable) {
                add_transition(std::move(destination), rate);
            }
        }
    };
}

} // namespace subsweep
