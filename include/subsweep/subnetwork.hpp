// a finite subnetwork D and its truncated rate matrix R
#pragma once

#include "linear/sparse/sparse.hpp"
#include "stats/selection.hpp"
#include "subsweep/chain.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace subsweep {

template <typename State>
class subnetwork;

template <typename State, rate_oracle<State> Rates>
void update_subnetwork(subnetwork<State> &D, array<State> next, const Rates &rates);

// D and its truncated rate matrix R. `make_subnetwork` builds one and
// `update_subnetwork` replaces its states. A state that stays keeps its slot
// and its entries of R, which is what lets a factorization of R be reused
template <typename State>
class subnetwork {
  public:
    [[nodiscard]] idx size() const {
        require_no_holes();
        return states_.size();
    }
    [[nodiscard]] const State &state(idx i) const { return states_[i]; }
    [[nodiscard]] view<const State> states() const {
        require_no_holes();
        return states_;
    }

    [[nodiscard]] std::optional<idx> find(const State &x) const {
        auto found = slot_.find(x);
        return found == slot_.end() ? std::nullopt : std::optional<idx>(found->second);
    }

    // R, with R_ij = -rate(i -> j) off the diagonal and R_ii the total rate out of i
    [[nodiscard]] const num::spmat &matrix() const;

    // the level of each slot, when the rate oracle has levels
    [[nodiscard]] view<const idx> levels() const { return level_; }

    // the slots whose state changed in the last update, which a factorization
    // of R uses to reuse the one before it
    [[nodiscard]] array<idx> changed() const {
        require_no_holes();
        return num::filter(size(), [&](idx i) {
            return i >= previous_.size() || !(states_[i] == previous_[i]);
        });
    }
    // whether slot i holds a state that entered D in the last update
    [[nodiscard]] bool entered(idx i) const { return !previous_set_.contains(states_[i]); }

  private:
    template <typename S, rate_oracle<S> Rates>
    friend void update_subnetwork(subnetwork<S> &D, array<S> next, const Rates &rates);

    // During an update, `remove(x)` drops x's row, column and diagonal of R and
    // leaves its slot empty. `add(x, rates)` puts x in the lowest empty slot, or
    // a new one, and fills its row, column and diagonal from the rate oracle.
    // `close_holes()` then moves the states past the new size into the empty slots
    template <rate_oracle<State> Rates>
    void add(State x, const Rates &rates);
    void remove(const State &x);
    void close_holes();
    // remember the current states, for `changed` and `entered`
    void remember_states() {
        previous_.assign(states_.begin(), states_.end());
        previous_set_ = unordered_set<State>(states_.begin(), states_.end());
    }

    void require_no_holes() const {
        if (!holes_.empty()) {
            throw std::logic_error("during an update a rate oracle may only call find");
        }
    }
    // R_ij += value for i != j
    void accumulate(idx i, idx j, real value);
    // rename slot `from` to `to` in every entry that refers to it
    void move_slot(idx from, idx to);

    array<State> states_;
    unordered_map<State, idx> slot_;
    // the off-diagonal entries (j, R_ij) of each row, the rows with an entry in
    // each column, and the diagonal
    array<array<std::pair<idx, real>>> row_;
    array<array<idx>> column_;
    array<real> diagonal_;
    array<idx> level_;
    // the empty slots, lowest first
    num::set<idx> holes_;
    array<State> previous_;
    unordered_set<State> previous_set_;
    mutable std::optional<num::spmat> R_;
};

template <typename State>
template <rate_oracle<State> Rates>
void subnetwork<State>::add(State x, const Rates &rates) {
    if (find(x)) {
        throw std::invalid_argument("the state is already in the subnetwork");
    }
    // the lowest empty slot, or a new one
    idx i = states_.size();
    if (!holes_.empty()) {
        i = *holes_.begin();
        holes_.erase(holes_.begin());
    } else {
        states_.emplace_back();
        row_.emplace_back();
        column_.emplace_back();
        diagonal_.push_back(0.0);
        if constexpr (leveled_oracle<Rates, State>) {
            level_.push_back(0);
        }
    }
    slot_[x] = i;
    states_[i] = std::move(x);
    R_.reset();

    real total = rates.total_rate(states_[i]);
    if (!(total >= 0.0)) {
        throw std::invalid_argument("total rates must be nonnegative");
    }
    diagonal_[i] = total;
    if constexpr (leveled_oracle<Rates, State>) {
        level_[i] = static_cast<idx>(rates.level(states_[i]));
    }

    // a transition between x and D[j] must change the level by at most one
    auto check_level = [&](idx j) {
        if constexpr (leveled_oracle<Rates, State>) {
            idx a = level_[i], b = level_[j];
            if ((a > b ? a - b : b - a) > 1) {
                throw std::invalid_argument("a transition changes the level by more than one");
            }
        }
    };
    auto check_rate = [&](idx j, real rate) {
        if (j >= states_.size() || holes_.contains(j)) {
            throw std::invalid_argument("the rate oracle returned a slot outside the subnetwork");
        }
        if (!(rate >= 0.0)) {
            throw std::invalid_argument("transition rates must be nonnegative");
        }
        if (j == i) {
            throw std::invalid_argument("a transition must change the state");
        }
        check_level(j);
    };

    // row i: the transitions x -> D[j]
    real inside = 0.0;
    for (auto [j, rate] : rates.outgoing(states_[i], *this)) {
        check_rate(j, rate);
        if (rate > 0.0) {
            accumulate(i, j, -rate);
            inside += rate;
        }
    }
    if (inside > total + 1e-12 * std::max(real{1.0}, total)) {
        throw std::invalid_argument("the rates into the subnetwork exceed the total rate");
    }
    // column i: the transitions D[j] -> x
    for (auto [j, rate] : rates.incoming(states_[i], *this)) {
        check_rate(j, rate);
        if (rate > 0.0) {
            accumulate(j, i, -rate);
        }
    }
}

template <typename State>
void subnetwork<State>::remove(const State &x) {
    auto found = find(x);
    if (!found) {
        throw std::invalid_argument("the state is not in the subnetwork");
    }
    idx i = *found;
    R_.reset();
    for (auto [j, value] : row_[i]) {
        std::erase(column_[j], i);
    }
    for (idx r : column_[i]) {
        std::erase_if(row_[r], [&](const auto &entry) { return entry.first == i; });
    }
    row_[i].clear();
    column_[i].clear();
    slot_.erase(x);
    holes_.insert(i);
}

template <typename State>
void subnetwork<State>::close_holes() {
    // the states past the new size fill the empty slots below it, both in ascending order
    idx n = states_.size() - holes_.size();
    array<idx> from =
        num::filter(states_.size(), [&](idx s) { return s >= n && !holes_.contains(s); });
    array<idx> to = num::filter(n, [&](idx s) { return holes_.contains(s); });
    for (idx k = 0; k < from.size(); ++k) {
        idx a = from[k], b = to[k];
        move_slot(a, b);
        states_[b] = std::move(states_[a]);
        slot_[states_[b]] = b;
        row_[b] = std::move(row_[a]);
        column_[b] = std::move(column_[a]);
        diagonal_[b] = diagonal_[a];
        if (!level_.empty()) {
            level_[b] = level_[a];
        }
    }
    states_.resize(n);
    row_.resize(n);
    column_.resize(n);
    diagonal_.resize(n);
    if (!level_.empty()) {
        level_.resize(n);
    }
    holes_.clear();
    R_.reset();
}

template <typename State>
const num::spmat &subnetwork<State>::matrix() const {
    require_no_holes();
    if (!R_) {
        array<idx> rows, columns;
        array<real> values;
        for (idx i = 0; i < states_.size(); ++i) {
            rows.push_back(i);
            columns.push_back(i);
            values.push_back(diagonal_[i]);
            for (auto [j, value] : row_[i]) {
                rows.push_back(i);
                columns.push_back(j);
                values.push_back(value);
            }
        }
        R_ = num::spmat::from_triplets(states_.size(), states_.size(), rows, columns, values);
    }
    return *R_;
}

template <typename State>
void subnetwork<State>::accumulate(idx i, idx j, real value) {
    for (auto &[column, existing] : row_[i]) {
        if (column == j) {
            existing += value;
            return;
        }
    }
    row_[i].push_back({j, value});
    column_[j].push_back(i);
}

template <typename State>
void subnetwork<State>::move_slot(idx from, idx to) {
    for (auto [j, value] : row_[from]) {
        std::replace(column_[j].begin(), column_[j].end(), from, to);
    }
    for (idx r : column_[from]) {
        for (auto &entry : row_[r]) {
            if (entry.first == from) {
                entry.first = to;
            }
        }
    }
}

// D becomes exactly `next`. The leaving states are removed, the entering states
// fill the slots they left in order, and the states past the new size fill the
// rest, so a state that stays keeps its slot whenever it can
template <typename State, rate_oracle<State> Rates>
void update_subnetwork(subnetwork<State> &D, array<State> next, const Rates &rates) {
    D.remember_states();
    unordered_set<State> wanted(next.begin(), next.end());
    array<idx> leaving =
        num::filter(D.size(), [&](idx i) { return !wanted.contains(D.state(i)); });
    array<State> leaving_states;
    for (idx i : leaving) {
        leaving_states.push_back(D.state(i));
    }
    for (const State &x : leaving_states) {
        D.remove(x);
    }
    for (State &x : next) {
        if (!D.find(x)) {
            D.add(std::move(x), rates);
        }
    }
    D.close_holes();
    if (D.size() == 0) {
        throw std::invalid_argument("a subnetwork must contain at least one state");
    }
}

// D and R for `states`, with every slot new
template <typename State, rate_oracle<State> Rates>
[[nodiscard]] subnetwork<State> make_subnetwork(const Rates &rates, array<State> states) {
    subnetwork<State> D;
    update_subnetwork(D, std::move(states), rates);
    return D;
}

} // namespace subsweep
