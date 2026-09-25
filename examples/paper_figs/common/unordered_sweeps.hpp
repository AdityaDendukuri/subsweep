// Manuscript-specific state selection and resampling around public Algorithm 2.
#pragma once

#include "paper_figs/common/ordered_sweeps.hpp"
#include "paper_figs/common/sweep.hpp"

namespace subsweep::examples {

template <typename State, typename Rates, typename ChooseStates, typename ComputeZ>
[[nodiscard]] recorded_sweeps<State>
run_unordered_sweeps(const Rates &rates, const State &initial, idx sweeps,
                     ChooseStates &&choose_states, ComputeZ compute_Z, sweep_settings settings,
                     unsigned seed = 42) {
    auto choose_D = [&](const array<weighted_state<State>> &entrances) {
        array<State> states = choose_states(entrances);
        states = retain_states(rates, entrances, std::move(states), settings.capacity, compute_Z);
        return make_subnetwork(rates, std::move(states));
    };
    auto sparsify = [&](const table<State, real> &q, num::rng &random) {
        return resample(q, settings.sample_count(), random);
    };
    return unordered_subsweep(rates, initial, sweeps, choose_D, compute_Z, sparsify,
                              settings.negligible_rate, seed);
}

} // namespace subsweep::examples
