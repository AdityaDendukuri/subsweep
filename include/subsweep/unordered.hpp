// unordered subnetwork sweeping (Algorithm 2 of the paper)
#pragma once

#include "subsweep/exit.hpp"
#include "subsweep/laplace.hpp"
#include "subsweep/selection.hpp"
#include "subsweep/sweep.hpp"
#include <algorithm>
#include <optional>

namespace subsweep {

template <typename State>
struct unordered_sequence {
    array<laplace_stage> stages;
    array<array<idx>> global_state;
    array<State> states;
    idx initial_row = 0;

    [[nodiscard]] idx sweeps() const { return stages.size(); }
};

namespace detail {

// Algorithm 2
template <typename State, rate_oracle<State> Rates, typename ChooseD, typename ComputeZ>
[[nodiscard]] unordered_sequence<State>
unordered_sweeps(const Rates &rates, const State &initial, idx sweeps, ChooseD choose_D,
                 ComputeZ compute_Z, idx samples, real negligible_mass, unsigned seed) {
    if (sweeps == 0) {
        throw std::invalid_argument("unordered subsweep needs a positive sweep count");
    }
    if (samples == 0) {
        throw std::invalid_argument("unordered subsweep needs a positive sample count");
    }
    unordered_sequence<State> sequence;
    unordered_map<State, idx> global_row;
    auto global_index = [&](const State &state) {
        auto [entry, added] = global_row.emplace(state, sequence.states.size());
        if (added) {
            sequence.states.push_back(state);
        }
        return entry->second;
    };

    num::rng random(seed);
    unordered_map<State, real> rho{{initial, 1.0}};
    using factor = factor_of<ComputeZ, State>;
    // D and u are empty, and Z is absent, before the first sweep
    subnetwork<State> D;
    std::optional<factor> Z;
    num::vec<real> u;

    for (idx sweep = 0; sweep < sweeps; ++sweep) {
        // the entrances are the sparsified exit distribution of the last sweep
        array<std::pair<State, real>> entrances;
        real total = 0.0;
        for (const auto &[state, mass] : rho) {
            entrances.push_back({state, mass});
            total += mass;
        }
        if (!(total > negligible_mass)) {
            break;
        }

        // the states of the last D, whose transitions into entering states form T
        array<State> previous(D.states().begin(), D.states().end());
        update_subnetwork(D, choose_subnetwork(choose_D, D, entrances, u), rates);
        num::vec<real> rho_D(D.size(), 0.0);
        for (const auto &[x, weight] : entrances) {
            auto i = D.find(x);
            if (!i) {
                throw std::invalid_argument("each entrance must belong to the subnetwork");
            }
            rho_D[*i] += weight / total;
        }

        // the global index of each state of D, for the reconstruction
        array<idx> global;
        for (idx i = 0; i < D.size(); ++i) {
            global.push_back(global_index(D.state(i)));
        }

        if (!previous.empty()) {
            array<idx> rows, columns;
            array<real> values;
            for (idx i = 0; i < previous.size(); ++i) {
                for (auto [j, rate] : rates.outgoing(previous[i], D)) {
                    if (rate > 0.0 && D.entered(j)) {
                        rows.push_back(j);
                        columns.push_back(i);
                        values.push_back(rate);
                    }
                }
            }
            sequence.stages.back().T =
                num::spmat::from_triplets(D.size(), previous.size(), rows, columns, values);
        } else {
            sequence.initial_row = *D.find(initial);
        }

        sequence.stages.push_back({D.matrix()});
        sequence.global_state.push_back(std::move(global));

        update_factor(Z, D, compute_Z);
        u = occupation_times(*Z, rho_D);
        num::vec<real> p_last = pre_exit_law(u, exit_rates(D.matrix()));
        array<idx> last_internal = sample_last_internal_counts(p_last, samples, random);
        unordered_map<State, idx> exterior =
            sample_exterior_counts(rates, D, last_internal, random);

        rho.clear();
        for (auto &[state, count] : exterior) {
            rho.emplace(std::move(state), static_cast<real>(count) / static_cast<real>(samples));
        }
    }
    return sequence;
}

} // namespace detail

// Algorithm 2: `sweeps` subnetworks from `initial`
template <typename State, rate_oracle<State> Rates>
[[nodiscard]] unordered_sequence<State> unordered_subsweep(const Rates &rates, const State &initial,
                                                           idx sweeps,
                                                           const sweep_settings &settings = {}) {
    return detail::with_regime<State, Rates>(settings.regime, [&](auto compute_Z) {
        return detail::unordered_sweeps(
            rates, initial, sweeps, detail::capacity_selection<State>(rates, settings, false),
            compute_Z, settings.sample_count(), settings.negligible_mass, settings.seed);
    });
}

// the density at the contour `nodes`
template <typename State>
[[nodiscard]] distribution<State> reconstruct_density(const unordered_sequence<State> &sequence,
                                                      view<const num::contour_node> nodes,
                                                      bool normalize = true) {
    array<num::vec<real>> local = inverse_laplace(sequence.stages, sequence.initial_row, nodes);
    // sum each state's contributions over the sweeps, then clip and normalize once
    distribution<State> result{sequence.states, num::vec<real>(sequence.states.size(), 0.0)};
    for (idx sweep = 0; sweep < local.size(); ++sweep) {
        for (idx i = 0; i < local[sweep].size(); ++i) {
            result.probability[sequence.global_state[sweep][i]] += local[sweep][i];
        }
    }
    clip_density(result.probability, normalize);
    return result;
}

} // namespace subsweep
