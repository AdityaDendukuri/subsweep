// Manuscript-specific state selection around public Algorithm 1.
#pragma once

#include "paper_figs/common/sweep.hpp"
#include "stats/selection.hpp"
#include <limits>

namespace subsweep::examples {

template <typename State, typename Rates, typename ComputeZ>
array<State> retain_states(const Rates &rates, const array<weighted_state<State>> &entrances,
                           array<State> states, idx capacity, ComputeZ &compute_Z) {
    if (states.size() <= capacity) {
        return states;
    }
    subnetwork<State> D = make_subnetwork(rates, states);
    auto Z = compute_Z(D);
    num::vec rho(D.size(), 0.0);
    array<idx> protected_rows;
    for (const auto &entrance : entrances) {
        idx i = *D.find(entrance.state);
        rho[i] += entrance.weight;
        protected_rows.push_back(i);
    }
    num::vec u = occupation_times(Z, rho);
    num::vec score = expected_visit_scores(total_rates(D.matrix()), u, rho);
    for (idx i : protected_rows) {
        score[i] = std::numeric_limits<real>::infinity();
    }
    array<idx> removed = num::smallest_indices(view<const real>(score), D.size() - capacity);
    array<bool> drop(D.size(), false);
    for (idx i : removed) {
        drop[i] = true;
    }
    array<State> retained;
    for (idx i = 0; i < D.size(); ++i) {
        if (!drop[i]) {
            retained.push_back(D.state(i));
        }
    }
    return retained;
}

template <typename State, typename Rates, typename ComputeZ>
[[nodiscard]] array<trajectory<State>>
run_ordered_sweeps(const Rates &rates, const State &initial, idx walkers, real final_time,
                   sweep_settings settings, ComputeZ compute_Z, unsigned seed = 42) {
    auto choose_D = [&](const array<weighted_state<State>> &entrances) {
        array<State> seeds;
        for (const auto &entrance : entrances) {
            seeds.push_back(entrance.state);
        }
        array<State> states = enumerate_states(rates, seeds, settings.enumeration_depth);
        states = retain_states(rates, entrances, std::move(states), settings.capacity, compute_Z);
        return make_subnetwork(rates, std::move(states));
    };
    return ordered_subsweep(rates, initial, walkers, final_time, choose_D, compute_Z,
                            settings.sweep_limit, settings.negligible_rate, seed);
}

} // namespace subsweep::examples
