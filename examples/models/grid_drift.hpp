#pragma once

#include "stochastic/categorical.hpp"
#include "subsweep/subnetwork.hpp"
#include <cmath>

namespace subsweep::examples {

// moves to each neighboring cell y of x at rate exp(-(U(y) - U(x)) / 2) in an
// n-by-n box, with wells at i = n/4 and i = 3n/4
class grid_drift {
  public:
    grid_drift(int n, real barrier) : n_(n), barrier_(barrier) {}

    [[nodiscard]] auto add_to_subnetwork(const state<2> &x, const subnetwork<state<2>> &D) const {
        real total = 0.0;
        array<std::pair<idx, real>> outgoing, incoming;
        for (auto y : neighbors(x)) {
            auto x_to_y = rate(x, y);
            total += x_to_y;
            if (auto j = D.find(y)) {
                outgoing.push_back({*j, x_to_y});
                incoming.push_back({*j, rate(y, x)});
            }
        }
        return std::tuple{total, std::move(outgoing), std::move(incoming)};
    }

    // a cell exterior to D that x moves to
    [[nodiscard]] state<2> sample_exterior(const state<2> &x, idx, const subnetwork<state<2>> &D,
                                           num::rng &random) const {
        array<state<2>> outside;
        array<real> weight;
        for (auto y : neighbors(x)) {
            if (!D.find(y)) {
                outside.push_back(y);
                weight.push_back(rate(x, y));
            }
        }
        return outside[num::sample_categorical(view<const real>(weight), random)];
    }

    // optional: every move changes i + j by one
    [[nodiscard]] idx level(const state<2> &x) const { return static_cast<idx>(x[0] + x[1]); }

    // optional: every move out of x
    [[nodiscard]] array<std::pair<state<2>, real>> transitions(const state<2> &x) const {
        array<std::pair<state<2>, real>> result;
        for (auto y : neighbors(x)) {
            result.push_back({y, rate(x, y)});
        }
        return result;
    }

  private:
    [[nodiscard]] real potential(const state<2> &x) const {
        real u = (x[0] - 0.5 * n_) / (0.25 * n_);
        real v = (x[1] - 0.5 * n_) / (0.25 * n_);
        return barrier_ * (u * u - 1.0) * (u * u - 1.0) + v * v;
    }

    [[nodiscard]] real rate(const state<2> &from, const state<2> &to) const {
        return std::exp(-(potential(to) - potential(from)) / 2.0);
    }

    // the four neighbors of x that lie in the box
    [[nodiscard]] array<state<2>> neighbors(const state<2> &x) const {
        array<state<2>> result;
        for (auto [di, dj] :
             {std::pair{1, 0}, std::pair{-1, 0}, std::pair{0, 1}, std::pair{0, -1}}) {
            state<2> y{x[0] + di, x[1] + dj};
            if (y[0] >= 0 && y[0] < n_ && y[1] >= 0 && y[1] < n_) {
                result.push_back(y);
            }
        }
        return result;
    }

    int n_;
    real barrier_;
};

static_assert(leveled_oracle<grid_drift, state<2>> && listed_oracle<grid_drift, state<2>>);

} // namespace subsweep::examples
