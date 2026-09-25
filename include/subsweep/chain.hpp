// A continuous-time Markov chain as the rates out of one state.
#pragma once

#include "container/multi_index.hpp"
#include "container/vector.hpp"
#include "core/types.hpp"
#include <concepts>
#include <utility>

namespace subsweep {

using counts = num::multi_index;
using num::array;
using num::idx;
using num::key_set;
using num::real;
using num::table;
using num::view;

// States are values because subnetworks and sampled boundaries own them. The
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

// A rate oracle may specialize matrix assembly. `total_rate(x)` supplies R_xx
// without enumerating the exterior, while `internal_rates` visits only rates
// from x to states already in D. The ordinary rate callback is still used to
// draw an exterior transition after the pre-exit state has been sampled.
template <typename Rates, typename State>
concept rate_matrix_source =
    rate_oracle<Rates, State> &&
    requires(const Rates &rates, const State &state, view<const State> states) {
    {rates.total_rate(state)}->std::convertible_to<real>;
    rates.internal_rates(state, states, static_cast<void (*)(State, real)>(nullptr));
};

template <typename State, rate_oracle<State> Rates>
[[nodiscard]] real total_rate(const Rates &rates, const State &state) {
    if constexpr (requires { rates.total_rate(state); }) {
        return static_cast<real>(rates.total_rate(state));
    } else {
        real total = 0.0;
        rates(state, [&](const State &, real rate) { total += rate; });
        return total;
    }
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
