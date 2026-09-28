// a continuous-time Markov chain, as the sweeps see it
#pragma once

#include "container/multi_index.hpp"
#include "core/types.hpp"
#include "stochastic/rng.hpp"
#include <concepts>
#include <utility>

namespace subsweep {

using counts = num::multi_index;
using num::array;
using num::idx;
using num::real;
using num::unordered_map;
using num::unordered_set;
using num::view;

// states are values, because subnetworks and sampled boundaries own them
template <typename State>
concept markov_state = std::regular<State> && requires(const State &state) {
    {std::hash<State>{}(state)}->std::convertible_to<std::size_t>;
};

template <typename State>
class subnetwork;

// For a state x entering the subnetwork D, a rate oracle supplies R's new row,
// column and diagonal, and it draws where a walker goes when it leaves D. It
// never enumerates the states outside D:
//   rates.incoming(x, D)          the transitions D[j] -> x, as (j, rate)
//   rates.outgoing(x, D)          the transitions x -> D[j], as (j, rate)
//   rates.total_rate(x)           the rate of leaving x, to any state: R_xx
//   rates.sample_exit(x, D, rng)  a state outside D that x jumps to, drawn in
//                                 proportion to its rate
template <typename Rates, typename State>
concept rate_oracle = markov_state<State> &&
    requires(const Rates &rates, const State &x, const subnetwork<State> &D, num::rng &random) {
    {rates.incoming(x, D)}->std::convertible_to<array<std::pair<idx, real>>>;
    {rates.outgoing(x, D)}->std::convertible_to<array<std::pair<idx, real>>>;
    {rates.total_rate(x)}->std::convertible_to<real>;
    {rates.sample_exit(x, D, random)}->std::convertible_to<State>;
};

// a rate oracle with levels: `rates.level(x)` is a level that every transition
// changes by at most one, which makes R block tridiagonal
template <typename Rates, typename State>
concept leveled_oracle = rate_oracle<Rates, State> && requires(const Rates &rates, const State &x) {
    {rates.level(x)}->std::convertible_to<idx>;
};

// a rate oracle that lists every transition out of x, as (y, rate). The
// unordered sweep needs it, and both sweeps use it to grow each subnetwork
template <typename Rates, typename State>
concept listed_oracle = rate_oracle<Rates, State> && requires(const Rates &rates, const State &x) {
    {rates.transitions(x)}->std::convertible_to<array<std::pair<State, real>>>;
};

} // namespace subsweep
