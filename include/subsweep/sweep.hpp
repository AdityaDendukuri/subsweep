// operations shared by ordered and unordered sweeps
#pragma once

#include "linear/factorization/factor.hpp"
#include "stochastic/rng.hpp"
#include "subsweep/subnetwork.hpp"
#include <concepts>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

namespace subsweep {

// `choose_D(entrances, D, u)` returns the states of the next D, given the
// entrances with their weights, the last D and the occupation times u of its
// entrances. The last D and u are null before the first sweep
template <typename ChooseD, typename State>
concept subnetwork_choice =
    std::invocable<ChooseD &, const array<std::pair<State, real>> &, const subnetwork<State> *,
                   const num::vec *> &&
    std::convertible_to<std::invoke_result_t<ChooseD &, const array<std::pair<State, real>> &,
                                             const subnetwork<State> *, const num::vec *>,
                        array<State>>;

// the representation of Z = R^{-1} that `compute_Z` returns
template <typename ComputeZ, typename State>
using factor_of = std::invoke_result_t<ComputeZ &, const subnetwork<State> &, std::nullptr_t>;

// `compute_Z(D, Z)` represents Z = R^{-1} for D, given the last Z, or null
// before the first sweep. The sweeps solve with Z^T against vectors and matrices
template <typename ComputeZ, typename State>
concept inverse_representation =
    std::invocable<ComputeZ &, const subnetwork<State> &, std::nullptr_t> &&
    requires(ComputeZ &compute_Z, const subnetwork<State> &D,
             const factor_of<ComputeZ, State> *previous, const factor_of<ComputeZ, State> &Z,
             const num::vec &b, const num::mat &B) {
    {compute_Z(D, previous)}->std::convertible_to<factor_of<ComputeZ, State>>;
    {num::solve(num::transpose(Z), b)}->std::same_as<num::vec>;
    {num::solve(num::transpose(Z), B)}->std::same_as<num::mat>;
};

// `sparsify(q, random)` returns the next entrance measure from the exit distribution q
template <typename Sparsify, typename State>
concept sparsification =
    std::invocable<Sparsify &, const unordered_map<State, real> &, num::rng &> &&
    std::convertible_to<
        std::invoke_result_t<Sparsify &, const unordered_map<State, real> &, num::rng &>,
        unordered_map<State, real>>;

// the states of the next D, from the last D and u, or null before the first sweep
template <typename State, subnetwork_choice<State> ChooseD>
[[nodiscard]] array<State> choose_subnetwork(ChooseD &choose_D, const subnetwork<State> &D,
                                             const array<std::pair<State, real>> &entrances,
                                             const num::vec &u) {
    const subnetwork<State> *previous_D = D.size() ? &D : nullptr;
    const num::vec *previous_u = u.size() ? &u : nullptr;
    return choose_D(entrances, previous_D, previous_u);
}

template <typename Factor, typename State, inverse_representation<State> ComputeZ>
void update_factor(std::optional<Factor> &Z, const subnetwork<State> &D, ComputeZ &compute_Z) {
    const Factor *previous = Z ? &*Z : nullptr;
    Z = compute_Z(D, previous);
}

} // namespace subsweep
