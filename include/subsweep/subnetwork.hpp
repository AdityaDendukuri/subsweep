// A finite subnetwork D and its truncated rate matrix R.
#pragma once

#include "linear/sparse/sparse.hpp"
#include "subsweep/chain.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>

namespace subsweep {

template <typename State, num::matrix_space Matrix = num::spmat>
class subnetwork {
  public:
    subnetwork(array<State> states, Matrix R) : states_(std::move(states)), R_(std::move(R)) {
        if (states_.empty()) {
            throw std::invalid_argument("a subnetwork must contain at least one state");
        }
        if (R_.rows() != states_.size() || R_.cols() != states_.size()) {
            throw std::invalid_argument("R must have one row and column per subnetwork state");
        }
        for (idx i = 0; i < states_.size(); ++i) {
            if (!row_.emplace(states_[i], i).second) {
                throw std::invalid_argument("subnetwork states must be distinct");
            }
        }
    }

    [[nodiscard]] idx size() const { return states_.size(); }
    [[nodiscard]] const State &state(idx i) const { return states_[i]; }
    [[nodiscard]] view<const State> states() const { return states_; }
    [[nodiscard]] const Matrix &matrix() const { return R_; }

    [[nodiscard]] std::optional<idx> find(const State &x) const {
        const auto found = row_.find(x);
        return found == row_.end() ? std::nullopt : std::optional<idx>(found->second);
    }

  private:
    array<State> states_;
    table<State, idx> row_;
    Matrix R_;
};

// Assemble the truncated matrix R after the states in D have been chosen.
// Transitions leaving D contribute only to the diagonal.
template <typename State, rate_oracle<State> Rates>
[[nodiscard]] subnetwork<State> make_subnetwork(const Rates &rates, array<State> states) {
    table<State, idx> row;
    array<State> unique;
    for (State &x : states) {
        if (row.emplace(x, unique.size()).second) {
            unique.push_back(std::move(x));
        }
    }
    if (unique.empty()) {
        throw std::invalid_argument("a subnetwork must contain at least one state");
    }

    array<idx> rows, columns;
    array<real> values;
    auto add_internal_rate = [&](idx i, State y, real rate) {
        if (rate < 0.0) {
            throw std::invalid_argument("transition rates must be nonnegative");
        }
        if (!(rate > 0.0)) {
            return;
        }
        if (y == unique[i]) {
            throw std::invalid_argument("a transition must change the state");
        }
        if (const auto found = row.find(y); found != row.end()) {
            rows.push_back(i);
            columns.push_back(found->second);
            values.push_back(-rate);
        }
    };

    for (idx i = 0; i < unique.size(); ++i) {
        real total = 0.0;
        if constexpr (rate_matrix_source<Rates, State>) {
            total = total_rate(rates, unique[i]);
            if (!(total >= 0.0)) {
                throw std::invalid_argument("total rates must be nonnegative");
            }
            real internal = 0.0;
            rates.internal_rates(unique[i], view<const State>(unique), [&](State y, real rate) {
                internal += rate;
                add_internal_rate(i, std::move(y), rate);
            });
            if (internal > total + 1e-12 * std::max(real{1.0}, total)) {
                throw std::invalid_argument("internal rates cannot exceed the total rate");
            }
        } else {
            rates(unique[i], [&](State y, real rate) {
                if (rate < 0.0) {
                    throw std::invalid_argument("transition rates must be nonnegative");
                }
                total += rate;
                if (row.contains(y)) {
                    add_internal_rate(i, std::move(y), rate);
                }
            });
        }
        rows.push_back(i);
        columns.push_back(i);
        values.push_back(total);
    }
    return {std::move(unique),
            num::spmat::from_triplets(row.size(), row.size(), rows, columns, values)};
}

} // namespace subsweep
