// The reaction systems of the paper's experiments, on markovkit's model type.
#pragma once

#include "markovkit/reaction_system.hpp"
#include "common/rate_matrix.hpp"
#include <type_traits>

namespace subsweep::examples {

using markovkit::state;

struct reaction_problem {
    markovkit::reaction_system system;
    array<real> rates;
    state initial;
};

// A subsweep reaction_model over a markovkit network: the propensity of a
// reaction is zero wherever it or its product would leave the non-negative
// octant, so the states of the sweep are always reachable ones. `Level`
// supplies the block regime's level when it is given.
template <typename Level = std::nullptr_t> struct markov_reactions {
    using state_type = state;
    const markovkit::reaction_system &system;
    const array<real> &rates;
    Level level_of{};

    [[nodiscard]] idx reactions() const { return system.changes.size(); }

    [[nodiscard]] real propensity(const state &x, idx r) const {
        for (idx i = 0; i < system.changes[r].size(); ++i)
            if (x[i] < 0 || x[i] + system.changes[r][i] < 0)
                return 0.0;
        return static_cast<real>(system.propensities[r](x, rates, real(0)));
    }

    [[nodiscard]] state product(const state &x, idx r) const { return shift(x, r, 1); }
    [[nodiscard]] state reactant(const state &x, idx r) const { return shift(x, r, -1); }

    [[nodiscard]] idx level(const state &x) const
        requires(!std::is_same_v<Level, std::nullptr_t>)
    {
        return static_cast<idx>(level_of(x));
    }

  private:
    [[nodiscard]] state shift(const state &x, idx r, int sign) const {
        state y = x;
        for (idx i = 0; i < system.changes[r].size(); ++i)
            y[i] += sign * system.changes[r][i];
        return y;
    }
};

template <typename Level = std::nullptr_t>
[[nodiscard]] auto reactions_of(const reaction_problem &problem, Level level = nullptr) {
    return markov_reactions<Level>{problem.system, problem.rates, level};
}

// Oregonator at y1 = 500, y2 = 1000, y3 = 2000; the level is half the total count.
inline reaction_problem oregonator() {
    const real y1 = 500.0, y2 = 1000.0, y3 = 2000.0, mu1 = 2000.0, mu2 = 50000.0;
    return {{.changes = {{1, -1, 0}, {-1, -1, 0}, {1, 0, 1}, {-2, 0, 0}, {0, 1, -1}},
             .propensities =
                 {
                     [](const state &x, const auto &r, double) { return r[0] * x[1]; },
                     [](const state &x, const auto &r, double) { return r[1] * x[0] * x[1]; },
                     [](const state &x, const auto &r, double) { return r[2] * x[0]; },
                     [](const state &x, const auto &r, double) {
                         return x[0] < 2 ? 0.0 : 0.5 * r[3] * x[0] * (x[0] - 1);
                     },
                     [](const state &x, const auto &r, double) { return r[4] * x[2]; },
                 }},
            {mu1 / y2, mu2 / (y1 * y2), (mu1 + mu2) / y1, 2.0 * mu1 / (y1 * y1), (mu1 + mu2) / y3},
            {500, 1000, 2000}};
}

inline idx oregonator_level(const state &x) { return static_cast<idx>((x[0] + x[1] + x[2]) / 2); }

// Genetic toggle switch with Hill repression at `scale`; the level is the U count.
inline reaction_problem toggle_switch(real scale, state initial) {
    const real alpha = 20.0 * scale, beta = 400.0 * scale, K3 = std::pow(100.0 * scale, 3);
    return {{.changes = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}},
             .propensities =
                 {
                     [](const state &x, const auto &r, double) {
                         return r[0] + r[1] * r[2] / (r[2] + std::pow(real(x[1]), 3));
                     },
                     [](const state &x, const auto &r, double) { return r[3] * x[0]; },
                     [](const state &x, const auto &r, double) {
                         return r[4] + r[5] * r[6] / (r[6] + std::pow(real(x[0]), 3));
                     },
                     [](const state &x, const auto &r, double) { return r[7] * x[1]; },
                 }},
            {alpha, beta, K3, 1.0 + 0.1 / 1.1, alpha, beta, K3, 1.0},
            initial};
}

// Substrate and enzyme bind, unbind, and form product.
inline reaction_problem michaelis_menten() {
    return {{.changes = {{-1, -1, 1, 0}, {1, 1, -1, 0}, {0, 1, -1, 1}},
             .propensities =
                 {
                     [](const state &x, const auto &r, double) { return r[0] * x[0] * x[1]; },
                     [](const state &x, const auto &r, double) { return r[1] * x[2]; },
                     [](const state &x, const auto &r, double) { return r[2] * x[2]; },
                 }},
            {0.01, 0.1, 0.1},
            {50, 10, 0, 0}};
}

} // namespace subsweep::examples
