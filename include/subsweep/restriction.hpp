// A finite restriction of a chain to a selected subnetwork I.
#pragma once

#include "linear/sparse/sparse.hpp"
#include "stochastic/categorical.hpp"
#include "subsweep/chain.hpp"
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace subsweep {

template <typename State>
struct boundary_transition {
    State destination;
    real rate = 0.0;
};

// This is a value, not a mutable state store. Its rows are in the order of
// `states`; numerical backends may permute them internally and always scatter
// their answers back to this order.
template <typename State>
class restriction {
  public:
    using state_type = State;

    // Construct the mathematical input to a sweep directly. `matrix` is
    // R_{I,I}, with positive diagonal and nonpositive off-diagonal entries.
    // Total rates are its diagonal and exit rates are its row sums.
    restriction(array<State> states, num::spmat matrix, array<idx> levels = {},
                num::vec symmetrizer = {})
        : states_(std::move(states)), matrix_(std::move(matrix)),
          symmetrizer_(std::move(symmetrizer)), levels_(std::move(levels)) {
        initialize_rows_and_rates();
    }

    restriction(array<State> states, num::spmat matrix, matrix_structure<State> structure)
        : restriction(std::move(states), std::move(matrix)) {
        if (structure.level) {
            levels_.resize(size());
        }
        if (structure.reversible_weight) {
            symmetrizer_ = num::vec(size(), 0.0);
        }
        for (idx row = 0; row < size(); ++row) {
            if (structure.level) {
                levels_[row] = structure.level(state(row));
            }
            if (structure.reversible_weight) {
                const real weight = structure.reversible_weight(state(row));
                if (!(weight > 0.0)) {
                    throw std::invalid_argument("a reversible weight must be positive on I");
                }
                symmetrizer_[row] = std::sqrt(weight);
            }
        }
    }

    restriction(array<State> states, table<State, idx> row_of, num::spmat matrix,
                num::vec total_rate, num::vec exit_rate,
                array<array<boundary_transition<State>>> boundary, array<idx> levels = {},
                num::vec symmetrizer = {})
        : states_(std::move(states)), row_of_(std::move(row_of)), matrix_(std::move(matrix)),
          total_rate_(std::move(total_rate)), exit_rate_(std::move(exit_rate)),
          symmetrizer_(std::move(symmetrizer)), levels_(std::move(levels)),
          boundary_(std::move(boundary)), has_enumerated_boundary_(true) {}

    [[nodiscard]] idx size() const { return states_.size(); }
    [[nodiscard]] const State &state(idx row) const { return states_[row]; }
    [[nodiscard]] view<const State> states() const { return states_; }
    [[nodiscard]] const num::spmat &matrix() const { return matrix_; }
    [[nodiscard]] view<const real> total_rates() const { return total_rate_; }
    [[nodiscard]] view<const real> exit_rates() const { return exit_rate_; }
    [[nodiscard]] view<const idx> levels() const { return levels_; }
    [[nodiscard]] view<const real> symmetrizer() const { return symmetrizer_; }
    [[nodiscard]] bool has_enumerated_boundary() const { return has_enumerated_boundary_; }

    [[nodiscard]] std::optional<idx> find(const State &x) const {
        const auto found = row_of_.find(x);
        return found == row_of_.end() ? std::nullopt : std::optional<idx>(found->second);
    }

    [[nodiscard]] const array<boundary_transition<State>> &boundary(idx row) const {
        if (!has_enumerated_boundary_) {
            throw std::logic_error(
                "this restriction was built from R_I,I and has no enumerated boundary");
        }
        return boundary_[row];
    }

    // Draw X_tau conditional on X_{tau-} being `last_inside`.
    template <typename RNG>
    [[nodiscard]] State sample_first_outside(idx last_inside, RNG &random) const {
        if (!has_enumerated_boundary_) {
            throw std::logic_error(
                "supply an exterior-state sampler for a directly built restriction");
        }
        const auto &edges = boundary_[last_inside];
        if (edges.empty()) {
            throw std::runtime_error("the selected last state has no exterior transition");
        }
        array<real> weights;
        weights.reserve(edges.size());
        for (const auto &edge : edges) {
            weights.push_back(edge.rate);
        }
        return edges[num::sample_categorical(view<const real>(weights), random)].destination;
    }

  private:
    void initialize_rows_and_rates() {
        const idx n = states_.size();
        if (n == 0) {
            throw std::invalid_argument("a subnetwork must contain at least one state");
        }
        if (matrix_.n_rows() != n || matrix_.n_cols() != n) {
            throw std::invalid_argument("R_I,I must have one row and column per state");
        }
        if (!levels_.empty() && levels_.size() != n) {
            throw std::invalid_argument("one level is required per state");
        }
        if (symmetrizer_.size() != 0 && symmetrizer_.size() != n) {
            throw std::invalid_argument("one symmetrizer entry is required per state");
        }

        for (idx row = 0; row < n; ++row) {
            if (!row_of_.emplace(states_[row], row).second) {
                throw std::invalid_argument("subnetwork states must be distinct");
            }
        }

        total_rate_ = num::vec(n, 0.0);
        exit_rate_ = num::vec(n, 0.0);
        const real tolerance = 64.0 * std::numeric_limits<real>::epsilon();
        for (idx row = 0; row < n; ++row) {
            real row_sum = 0.0;
            for (idx entry = matrix_.row_ptr()[row]; entry < matrix_.row_ptr()[row + 1]; ++entry) {
                const idx column = matrix_.col_idx()[entry];
                const real value = matrix_.values()[entry];
                row_sum += value;
                if (column == row) {
                    total_rate_[row] += value;
                } else if (value > tolerance) {
                    throw std::invalid_argument(
                        "off-diagonal entries of R_I,I must be nonpositive");
                }
            }
            if (!(total_rate_[row] > 0.0)) {
                throw std::invalid_argument("the diagonal of R_I,I must be positive");
            }
            const real scale = std::max(real{1.0}, total_rate_[row]);
            if (row_sum < -tolerance * scale) {
                throw std::invalid_argument("rows of R_I,I must have nonnegative sums");
            }
            exit_rate_[row] = std::max(real{0.0}, row_sum);
        }
        boundary_.resize(n);
    }

    array<State> states_;
    table<State, idx> row_of_;
    num::spmat matrix_;
    num::vec total_rate_, exit_rate_, symmetrizer_;
    array<idx> levels_;
    array<array<boundary_transition<State>>> boundary_;
    bool has_enumerated_boundary_ = false;
};

// Assemble the restriction only after the complete selected set is known. This
// makes insertion order irrelevant and removes incremental incoming-edge state.
template <typename State, rate_oracle<State> Rates>
[[nodiscard]] restriction<State> restrict_to(const Rates &rates, array<State> selected,
                                             matrix_structure<State> structure = {}) {
    array<State> states;
    table<State, idx> row_of;
    for (State &state : selected) {
        if (row_of.contains(state)) {
            continue;
        }
        row_of.emplace(state, states.size());
        states.push_back(std::move(state));
    }
    const idx n = states.size();
    if (n == 0) {
        throw std::invalid_argument("a subnetwork must contain at least one state");
    }

    num::vec total_rate(n, 0.0), exit_rate(n, 0.0), symmetrizer;
    array<array<boundary_transition<State>>> boundary(n);
    array<idx> levels;
    if (structure.level) {
        levels.resize(n);
    }
    if (structure.reversible_weight) {
        symmetrizer = num::vec(n, 0.0);
    }

    array<idx> rows, columns;
    array<real> values;
    for (idx row = 0; row < n; ++row) {
        const State &state = states[row];
        if (structure.level) {
            levels[row] = structure.level(state);
        }
        if (structure.reversible_weight) {
            const real weight = structure.reversible_weight(state);
            if (!(weight > 0.0)) {
                throw std::invalid_argument("a stationary measure must be positive on I");
            }
            symmetrizer[row] = std::sqrt(weight);
        }

        table<idx, real> internal;
        table<State, real> exterior;
        rates(state, [&](State destination, real rate) {
            if (rate < 0.0) {
                throw std::invalid_argument("transition rates must be nonnegative");
            }
            if (!(rate > 0.0)) {
                return;
            }
            if (destination == state) {
                throw std::invalid_argument("a transition must change the state");
            }
            total_rate[row] += rate;
            if (const auto found = row_of.find(destination); found != row_of.end()) {
                internal[found->second] += rate;
            } else {
                exterior[std::move(destination)] += rate;
                exit_rate[row] += rate;
            }
        });
        for (const auto &[column, rate] : internal) {
            rows.push_back(row);
            columns.push_back(column);
            values.push_back(-rate);
        }
        rows.push_back(row);
        columns.push_back(row);
        values.push_back(total_rate[row]);
        for (auto &[destination, rate] : exterior) {
            boundary[row].push_back({std::move(destination), rate});
        }
    }
    return restriction<State>(std::move(states), std::move(row_of),
                              num::spmat::from_triplets(n, n, rows, columns, values),
                              std::move(total_rate), std::move(exit_rate), std::move(boundary),
                              std::move(levels), std::move(symmetrizer));
}

} // namespace subsweep
