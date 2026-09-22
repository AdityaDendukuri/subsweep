// Constructing and, when necessary, reducing the finite state set I.
#pragma once

#include "stats/selection.hpp"
#include "subsweep/shedding.hpp"
#include <limits>

namespace subsweep {

template <typename State>
struct weighted_state {
    State state;
    real weight = 0.0;
};

template <typename State, rate_oracle<State> Rates>
[[nodiscard]] array<State> enumerate_states(const Rates &rates, const array<State> &seeds,
                                            int depth) {
    array<State> states, frontier;
    key_set<State> included;
    for (const State &state : seeds) {
        if (included.insert(state).second) {
            states.push_back(state);
            frontier.push_back(state);
        }
    }
    for (int step = 0; step < depth && !frontier.empty(); ++step) {
        array<State> next;
        for (const State &state : frontier) {
            rates(state, [&](State destination, real rate) {
                if (rate > 0.0 && included.insert(destination).second) {
                    states.push_back(destination);
                    next.push_back(std::move(destination));
                }
            });
        }
        frontier = std::move(next);
    }
    return states;
}

template <typename State, rate_oracle<State> Rates, typename Workspace>
requires first_exit_solver_for<Workspace, State> [[nodiscard]] restriction<State>
select_subnetwork(const Rates &rates, const array<weighted_state<State>> &support,
                  array<State> states, idx capacity, shedding rule, Workspace &workspace,
                  matrix_structure<State> structure = {}) {
    if (support.empty()) {
        throw std::invalid_argument("subnetwork selection needs a nonempty support");
    }
    if (capacity < support.size()) {
        throw std::invalid_argument("capacity is smaller than the current support");
    }
    restriction<State> candidate = restrict_to(rates, std::move(states), structure);
    array<idx> protected_rows;
    num::vec rho(candidate.size(), 0.0);
    real total = 0.0;
    for (const auto &point : support) {
        const auto row = candidate.find(point.state);
        if (!row) {
            throw std::invalid_argument("the selected subnetwork omitted a current state");
        }
        protected_rows.push_back(*row);
        rho[*row] += point.weight;
        total += point.weight;
    }
    if (!(total > 0.0)) {
        throw std::invalid_argument("the current distribution has no mass");
    }
    for (real &mass : rho) {
        mass /= total;
    }
    if (candidate.size() <= capacity) {
        return candidate;
    }

    const first_exit_law law =
        solve_first_exit(candidate, std::move(rho), workspace, rule == shedding::cut_time);
    num::vec scores = rule == shedding::cut_time
                          ? cut_time_scores(law)
                          : expected_visit_scores(candidate.total_rates(), law);
    for (idx row : protected_rows) {
        scores[row] = std::numeric_limits<real>::infinity();
    }
    const array<idx> removed =
        num::smallest_indices(view<const real>(scores), candidate.size() - capacity);
    array<bool> drop(candidate.size(), false);
    for (idx row : removed) {
        drop[row] = true;
    }
    array<State> retained;
    for (idx row = 0; row < candidate.size(); ++row) {
        if (!drop[row]) {
            retained.push_back(candidate.state(row));
        }
    }
    return restrict_to(rates, std::move(retained), std::move(structure));
}

} // namespace subsweep
