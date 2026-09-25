// Unordered subnetwork sweeping (Algorithm 2 of the paper).
#pragma once

#include "subsweep/laplace.hpp"
#include "subsweep/ordered.hpp"
#include <algorithm>
#include <optional>
#include <type_traits>

namespace subsweep {

template <typename State>
struct distribution {
    array<State> states;
    num::vec probability;
};

template <typename State>
struct sweep_sequence {
    array<laplace_stage> stages;
    array<array<idx>> global_state;
    array<State> states;
    idx initial_row = 0;

    [[nodiscard]] idx sweeps() const { return stages.size(); }
};

// `choose_D(entrances)` constructs D and R, `compute_Z(D)` represents
// Z = R^{-1}, and `sparsify(q, random)` selects the next entrance measure.
template <typename State, typename Rates, typename ChooseD, typename ComputeZ, typename Sparsify>
[[nodiscard]] sweep_sequence<State>
unordered_subsweep(const Rates &rates, const State &initial, idx sweeps, ChooseD choose_D,
                   ComputeZ compute_Z, Sparsify sparsify, real negligible_mass = 0.0,
                   unsigned seed = 42) {
    if (sweeps == 0) {
        throw std::invalid_argument("unordered subsweep needs a positive sweep count");
    }
    sweep_sequence<State> sequence;
    table<State, idx> global_row;
    auto global_index = [&](const State &state) {
        auto [entry, added] = global_row.emplace(state, sequence.states.size());
        if (added) {
            sequence.states.push_back(state);
        }
        return entry->second;
    };

    num::rng random(seed);
    table<State, real> rho{{initial, 1.0}};
    table<State, real> correction{{initial, 1.0}};
    using subnetwork_type =
        std::remove_cvref_t<std::invoke_result_t<ChooseD, const array<weighted_state<State>> &>>;
    std::optional<subnetwork_type> previous;

    for (idx sweep = 0; sweep < sweeps; ++sweep) {
        array<weighted_state<State>> entrances;
        real total = 0.0;
        for (const auto &[state, mass] : rho) {
            entrances.push_back({state, mass});
            total += mass;
        }
        if (!(total > negligible_mass)) {
            break;
        }

        subnetwork_type D = choose_D(entrances);
        num::vec rho_D(D.size(), 0.0);
        for (const auto &entrance : entrances) {
            const auto i = D.find(entrance.state);
            if (!i) {
                throw std::invalid_argument("each entrance must belong to the subnetwork");
            }
            rho_D[*i] += entrance.weight / total;
        }

        array<idx> global;
        num::vec entrance_scale(D.size(), 0.0);
        for (idx i = 0; i < D.size(); ++i) {
            global.push_back(global_index(D.state(i)));
            if (const auto found = correction.find(D.state(i)); found != correction.end()) {
                entrance_scale[i] = found->second;
            }
        }
        if (previous) {
            array<idx> rows, columns;
            array<real> values;
            for (idx i = 0; i < previous->size(); ++i) {
                rates(previous->state(i), [&](State destination, real rate) {
                    if (rate > 0.0 && !previous->find(destination)) {
                        if (const auto j = D.find(destination)) {
                            rows.push_back(*j);
                            columns.push_back(i);
                            values.push_back(entrance_scale[*j] * rate);
                        }
                    }
                });
            }
            sequence.stages.back().T =
                num::spmat::from_triplets(D.size(), previous->size(), rows, columns, values);
        } else {
            sequence.initial_row = *D.find(initial);
        }
        sequence.stages.emplace_back(D.matrix());
        sequence.global_state.push_back(std::move(global));

        auto Z = compute_Z(D);
        num::vec u = occupation_times(Z, rho_D);
        table<State, real> q = exit_distribution(rates, D, u);
        previous = std::move(D);
        if (q.empty()) {
            break;
        }

        rho = sparsify(q, random);
        real q_total = 0.0, rho_total = 0.0;
        for (const auto &[state, mass] : q) {
            q_total += mass;
        }
        for (const auto &[state, mass] : rho) {
            rho_total += mass;
        }
        correction.clear();
        if (q_total > 0.0 && rho_total > 0.0) {
            for (const auto &[state, sampled_mass] : rho) {
                correction[state] = (sampled_mass / rho_total) / (q.at(state) / q_total);
            }
        }
    }
    return sequence;
}

template <typename State, typename Contour>
[[nodiscard]] distribution<State> reconstruct_density(const sweep_sequence<State> &sequence,
                                                      real time, Contour contour,
                                                      bool normalize = true) {
    array<num::vec> local =
        reconstruct_laplace(sequence.stages, sequence.initial_row, time, std::move(contour));
    distribution<State> result{sequence.states, num::vec(sequence.states.size(), 0.0)};
    for (idx sweep = 0; sweep < local.size(); ++sweep) {
        for (idx i = 0; i < local[sweep].size(); ++i) {
            result.probability[sequence.global_state[sweep][i]] +=
                std::max(real{0.0}, local[sweep][i]);
        }
    }
    real mass = 0.0;
    for (real value : result.probability) {
        mass += value;
    }
    if (normalize && mass > 0.0) {
        for (real &value : result.probability) {
            value /= mass;
        }
    }
    return result;
}

} // namespace subsweep
