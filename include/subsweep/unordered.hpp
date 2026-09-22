// Unordered subsweeping (Algorithm 2) and transient reconstruction (Algorithm 3).
#pragma once

#include "linear/solvers/auto_resolvent.hpp"
#include "quadrature/talbot.hpp"
#include "subsweep/selection.hpp"
#include <numeric>
#include <optional>

namespace subsweep {

struct transition_to_next_subnetwork {
    idx source_row = 0;
    idx destination_row = 0;
    real rate = 0.0;
};

struct swept_subnetwork {
    num::spmat matrix;
    array<idx> global_state_index;
    array<transition_to_next_subnetwork> transitions_to_next;
    num::vec arrival_correction;
};

template <typename State = counts>
struct distribution {
    array<State> states;
    num::vec probability;

    [[nodiscard]] table<int, real> marginal(idx coordinate) const {
        table<int, real> result;
        for (idx row = 0; row < states.size(); ++row) {
            result[states[row][coordinate]] += probability[row];
        }
        return result;
    }
};

template <typename State = counts>
struct sweep_sequence {
    array<swept_subnetwork> subnetworks;
    array<State> states;
    idx initial_row = 0;

    [[nodiscard]] idx sweeps() const { return subnetworks.size(); }
    [[nodiscard]] distribution<State> at(real time, idx modes = 14, bool normalize = true) const;
};

namespace detail {

template <typename State>
[[nodiscard]] table<State, real> resample_boundary(const table<State, real> &boundary, idx samples,
                                                   num::rng &random) {
    array<State> states;
    array<real> weights;
    real total = 0.0;
    for (const auto &[state, mass] : boundary) {
        states.push_back(state);
        weights.push_back(std::max(0.0, mass));
        total += std::max(0.0, mass);
    }
    table<State, real> result;
    if (!(total > 0.0) || samples == 0) {
        return result;
    }
    num::categorical_sampler choose(weights);
    for (idx draw = 0; draw < samples; ++draw) {
        result[states[choose(random)]] += total / static_cast<real>(samples);
    }
    return result;
}

} // namespace detail

template <typename State, rate_oracle<State> Rates, typename StateSelection, typename Workspace>
requires first_exit_solver_for<Workspace, State> [[nodiscard]] sweep_sequence<State>
unordered_subsweep(const Rates &rates, const State &initial, idx sweeps,
                   StateSelection &states_for_sweep, Workspace &workspace, options settings = {},
                   matrix_structure<State> structure = {}, unsigned seed = 42) {
    if (settings.capacity == 0 || sweeps == 0) {
        throw std::invalid_argument("unordered subsweeping needs a capacity and sweep count");
    }
    sweep_sequence<State> sequence;
    table<State, idx> global_index_of;
    const auto global_index = [&](const State &state) {
        const auto [entry, added] = global_index_of.emplace(state, sequence.states.size());
        if (added) {
            sequence.states.push_back(state);
        }
        return entry->second;
    };

    num::rng random(seed);
    table<State, real> arrival{{initial, 1.0}};
    table<State, real> arrival_correction{{initial, 1.0}};
    std::optional<restriction<State>> previous;

    for (idx sweep = 0; sweep < sweeps; ++sweep) {
        array<weighted_state<State>> support;
        real total = 0.0;
        for (const auto &[state, mass] : arrival) {
            support.push_back({state, mass});
            total += mass;
        }
        if (!(total > settings.tuning.negligible_rate)) {
            break;
        }
        array<State> states = states_for_sweep(support);
        const restriction<State> local =
            select_subnetwork(rates, support, std::move(states), settings.capacity, settings.rule,
                              workspace, structure);
        num::vec rho(local.size(), 0.0);
        for (const auto &point : support) {
            rho[*local.find(point.state)] += point.weight / total;
        }

        swept_subnetwork recorded{local.matrix(), {}, {}, num::vec(local.size(), 0.0)};
        for (idx row = 0; row < local.size(); ++row) {
            recorded.global_state_index.push_back(global_index(local.state(row)));
            if (const auto found = arrival_correction.find(local.state(row));
                found != arrival_correction.end()) {
                recorded.arrival_correction[row] = found->second;
            }
        }
        if (previous) {
            for (idx from = 0; from < previous->size(); ++from) {
                for (const auto &edge : previous->boundary(from)) {
                    if (const auto to = local.find(edge.destination)) {
                        sequence.subnetworks.back().transitions_to_next.push_back(
                            {from, *to, edge.rate});
                    }
                }
            }
        } else {
            sequence.initial_row = *local.find(initial);
        }
        sequence.subnetworks.push_back(std::move(recorded));

        const first_exit_law law = solve_first_exit(local, std::move(rho), workspace, false);
        const table<State, real> boundary = sweep_distribution(local, law);
        previous = local;
        if (boundary.empty()) {
            break;
        }
        arrival = detail::resample_boundary(boundary, settings.sample_count(), random);
        real exact_total = 0.0, sampled_total = 0.0;
        for (const auto &[state, mass] : boundary) {
            exact_total += mass;
        }
        for (const auto &[state, mass] : arrival) {
            sampled_total += mass;
        }
        arrival_correction.clear();
        if (exact_total > 0.0 && sampled_total > 0.0) {
            for (const auto &[state, sampled_mass] : arrival) {
                arrival_correction[state] =
                    (sampled_mass / sampled_total) / (boundary.at(state) / exact_total);
            }
        }
    }
    return sequence;
}

template <typename State, rate_oracle<State> Rates>
[[nodiscard]] sweep_sequence<State>
unordered_subsweep(const Rates &rates, const State &initial, idx sweeps, options settings = {},
                   matrix_structure<State> structure = {}, unsigned seed = 42) {
    const auto states_for_sweep = [&](const array<weighted_state<State>> &current_distribution) {
        array<State> seeds;
        for (const auto &entry : current_distribution) {
            seeds.push_back(entry.state);
        }
        return enumerate_states(rates, seeds, settings.enumeration_depth);
    };
    auto select_states = states_for_sweep;
    first_exit_solver workspace(settings.regime, settings.tuning.probes);
    return unordered_subsweep(rates, initial, sweeps, select_states, workspace, settings,
                              std::move(structure), seed);
}

template <typename State>
distribution<State> sweep_sequence<State>::at(real time, idx modes, bool normalize) const {
    if (subnetworks.empty() || !(time > 0.0)) {
        throw std::invalid_argument("reconstruction needs a sequence and positive time");
    }
    array<num::auto_resolvent_solver> resolvent;
    for (const auto &local : subnetworks) {
        resolvent.emplace_back(num::scaled(num::transpose(local.matrix), -1.0));
    }
    table<idx, real> accumulated;
    num::inverse_laplace_accumulate(time, modes, [&](num::cplx shift, num::cplx weight) {
        array<num::cplx> arrival(subnetworks.front().matrix.n_rows(), num::cplx(0.0, 0.0));
        arrival[initial_row] = 1.0;
        for (idx sweep = 0; sweep < subnetworks.size(); ++sweep) {
            resolvent[sweep].factorize(shift);
            array<num::cplx> local;
            resolvent[sweep].solve(arrival, local);
            for (idx row = 0; row < local.size(); ++row) {
                accumulated[subnetworks[sweep].global_state_index[row]] +=
                    (weight * local[row]).real();
            }
            if (sweep + 1 == subnetworks.size()) {
                break;
            }
            arrival.assign(subnetworks[sweep + 1].matrix.n_rows(), num::cplx(0.0, 0.0));
            for (const transition_to_next_subnetwork &edge :
                 subnetworks[sweep].transitions_to_next) {
                arrival[edge.destination_row] += edge.rate * local[edge.source_row];
            }
            const num::vec &correction = subnetworks[sweep + 1].arrival_correction;
            for (idx row = 0; row < correction.size(); ++row) {
                arrival[row] *= correction[row];
            }
        }
    });

    distribution<State> result{states, num::vec(states.size(), 0.0)};
    real retained_mass = 0.0;
    for (const auto &[label, mass] : accumulated) {
        result.probability[label] = std::max(0.0, mass);
        retained_mass += result.probability[label];
    }
    if (normalize && retained_mass > 0.0) {
        for (real &mass : result.probability) {
            mass /= retained_mass;
        }
    }
    return result;
}

} // namespace subsweep
