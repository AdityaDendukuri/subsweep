// manuscript-specific state selection and resampling around public Algorithm 2
#pragma once

#include "paper_figs/common/ordered_sweeps.hpp"
#include "paper_figs/common/sweep.hpp"

namespace subsweep::examples {

template <typename Rates, typename ChooseStates, typename ComputeZ>
[[nodiscard]] sweep_sequence<state>
run_unordered_sweeps(const Rates &rates, const state &initial, idx sweeps,
                     ChooseStates &&choose_states, ComputeZ compute_Z, sweep_settings settings,
                     unsigned seed = 42) {
    auto choose_D = [&](const array<std::pair<state, real>> &entrances, const auto *,
                        const auto *) {
        array<state> states = choose_states(entrances);
        return retain_states(rates, entrances, std::move(states), settings.capacity, compute_Z);
    };
    auto sparsify = [&](const unordered_map<state, real> &q, num::rng &random) {
        return resample(q, settings.sample_count(), random);
    };
    return unordered_subsweep(rates, initial, sweeps, choose_D, compute_Z, sparsify,
                              settings.negligible_rate, seed);
}

} // namespace subsweep::examples
