// Rate matrices as row callbacks for the paper's problems: reaction models
// and graph Laplacians.
#pragma once

#include "structures/containers/indexed_priority_queue.hpp"
#include "subsweep/subsweep.hpp"
#include <algorithm>
#include <functional>
#include <utility>

namespace subsweep::examples {

template <typename Model>
struct reaction_rate_source {
    const Model &model;

    template <typename Visit>
    void operator()(const auto &state, Visit &&visit) const {
        for (const auto &reaction : model.reactions) {
            real rate = reaction.rate(state);
            if (!(rate > 0.0)) {
                continue;
            }
            auto destination = state;
            bool representable = true;
            for (idx i = 0; i < reaction.change.size(); ++i) {
                destination[i] += reaction.change[i];
                representable = representable && destination[i] >= 0;
            }
            if (representable) {
                visit(std::move(destination), rate);
            }
        }
    }

    [[nodiscard]] real total_rate(const auto &state) const {
        real total = 0.0;
        (*this)(state, [&](const auto &, real rate) { total += rate; });
        return total;
    }

    template <typename State, typename Visit>
    void internal_rates(const State &state, view<const State> states, Visit &&visit) const {
        (*this)(state, [&](State destination, real rate) {
            if (std::find(states.begin(), states.end(), destination) != states.end()) {
                visit(std::move(destination), rate);
            }
        });
    }
};

// R from a list of stoichiometric changes and state-dependent reaction rates.
template <typename Model>
[[nodiscard]] reaction_rate_source<Model> reaction_rate_matrix(const Model &model) {
    return {model};
}

// A reversible R from a symmetric graph Laplacian L and h = sqrt(pi): the
// rate from a to b is -L(a,b) h_b / h_a.
template <typename State = num::multi_index>
[[nodiscard]] auto laplacian_rate_matrix(const num::spmat &laplacian, view<const real> h) {
    return [&laplacian, h](const State &state, auto &&visit) {
        idx a = static_cast<idx>(state[0]);
        for (auto k = laplacian.row_ptr()[a]; k < laplacian.row_ptr()[a + 1]; ++k) {
            idx b = static_cast<idx>(laplacian.col_idx()[k]);
            real rate = -static_cast<real>(laplacian.values()[k]) * h[b] / h[a];
            if (b != a && rate > 0.0) {
                visit(State{static_cast<int>(b)}, rate);
            }
        }
    };
}

// The `capacity` states nearest `origin` by stationary weight, grown from
// the origin one neighbor at a time.
[[nodiscard]] inline array<idx>
laplacian_neighborhood(const num::spmat &laplacian, view<const real> h, idx origin, idx capacity) {
    idx n = laplacian.n_rows();
    array<bool> selected(n, false);
    num::indexed_priority_queue<real, idx, std::greater<real>> frontier(n);
    array<idx> states;
    auto expose = [&](idx state) {
        for (auto k = laplacian.row_ptr()[state]; k < laplacian.row_ptr()[state + 1]; ++k) {
            idx neighbor = static_cast<idx>(laplacian.col_idx()[k]);
            if (neighbor != state && !selected[neighbor] && !frontier.contains(neighbor)) {
                frontier.push(neighbor, h[neighbor]);
            }
        }
    };
    selected[origin] = true;
    num::append(states, origin);
    expose(origin);
    while (states.size() < capacity && !frontier.empty()) {
        idx state = frontier.top_index();
        frontier.pop();
        selected[state] = true;
        num::append(states, state);
        expose(state);
    }
    return states;
}

} // namespace subsweep::examples
