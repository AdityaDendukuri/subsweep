// the settings of both sweeps, and the operations they share
#pragma once

#include "linear/factorization/factor.hpp"
#include "linear/factorization/reuse.hpp"
#include "subsweep/subnetwork.hpp"
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace subsweep {

// the computational regime of Z = R^{-1} (Section 4 of the paper)
enum class regime {
    // block when the chain has levels, sparse otherwise
    automatic,
    // no-pivot LU, corrected by Woodbury when few slots change
    dense,
    // block LU in the chain's levels, refactored from the first changed level
    block,
    // sparse LU, refactored every sweep
    sparse,
};

// everything a sweep needs besides the chain
struct sweep_settings {
    // the largest number of states in one subnetwork
    idx capacity = 30;
    // reaction layers grown around the entrances, for a chain that lists its transitions
    int depth = 0;
    // a state with total rate at most this is not admitted
    real negligible_rate = 0.0;
    // break ties in shedding by the chain's levels, highest level first
    bool shed_by_level = false;
    subsweep::regime regime = subsweep::regime::automatic;
    unsigned seed = 42;

    // ordered: the most sweeps of one walker
    idx sweep_limit = std::numeric_limits<idx>::max();
    // ordered: keep each sweep's R, i and j for `reconstruct_density`
    bool keep_subnetworks = false;

    // unordered: draws per boundary distribution, or the capacity when zero
    idx samples = 0;
    // unordered: the entrance mass below which the sweeps stop
    real negligible_mass = 0.0;

    [[nodiscard]] idx sample_count() const { return samples == 0 ? capacity : samples; }
};

namespace detail {

// the representation of Z = R^{-1} that `compute_Z` returns
template <typename ComputeZ, typename State>
using factor_of = std::invoke_result_t<ComputeZ &, const subnetwork<State> &, std::nullptr_t>;

// the states of the next D, from the last D and u, or null before the first sweep
template <typename State, typename ChooseD>
[[nodiscard]] array<State> choose_subnetwork(ChooseD &choose_D, const subnetwork<State> &D,
                                             const array<std::pair<State, real>> &entrances,
                                             const num::vec<real> &u) {
    const subnetwork<State> *previous_D = D.size() ? &D : nullptr;
    const num::vec<real> *previous_u = u.size() ? &u : nullptr;
    return choose_D(entrances, previous_D, previous_u);
}

template <typename Factor, typename State, typename ComputeZ>
void update_factor(std::optional<Factor> &Z, const subnetwork<State> &D, ComputeZ &compute_Z) {
    const Factor *previous = Z ? &*Z : nullptr;
    Z = compute_Z(D, previous);
}

// run(compute_Z) in the chosen regime
template <typename State, typename Rates, typename Run>
decltype(auto) with_regime(regime chosen, Run &&run) {
    if (chosen == regime::automatic) {
        chosen = leveled_oracle<Rates, State> ? regime::block : regime::sparse;
    }
    switch (chosen) {
    case regime::dense:
        return run([](const subnetwork<State> &D, auto previous) {
            return num::lu(D.matrix(), num::no_pivot, previous, D.changed());
        });
    case regime::block:
        if constexpr (leveled_oracle<Rates, State>) {
            return run([](const subnetwork<State> &D, auto previous) {
                return num::lu(D.matrix(), num::blocks(D.levels()), previous, D.changed());
            });
        } else {
            throw std::invalid_argument("the block regime needs a chain with levels");
        }
    default:
        return run(
            [](const subnetwork<State> &D, auto) { return num::lu(D.matrix(), num::sparse); });
    }
}

} // namespace detail

} // namespace subsweep
