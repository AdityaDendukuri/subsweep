#pragma once

#include <algorithm>
#include <array>
#include <subsweep.hpp>

namespace subsweep::examples {

using state = counts;

struct oregonator_rates {
    using propensity = real (*)(const state &);

    const std::array<state, 5> stoichvecs{state{1, -1, 0}, state{-1, -1, 0}, state{1, 0, 1},
                                          state{-2, 0, 0}, state{0, 1, -1}};
    const std::array<propensity, 5> propensities{
        [](const state &x) { return 2.0 * x[1]; }, [](const state &x) { return 0.1 * x[0] * x[1]; },
        [](const state &x) { return 104.0 * x[0]; },
        [](const state &x) { return x[0] < 2 ? 0.0 : 0.008 * x[0] * (x[0] - 1); },
        [](const state &x) { return 26.0 * x[2]; }};

    [[nodiscard]] state product(const state &x, idx reaction) const {
        state y = x;
        for (idx species = 0; species < y.size(); ++species) {
            y[species] += stoichvecs[reaction][species];
        }
        return y;
    }

    [[nodiscard]] real total_rate(const state &x) const {
        real total = 0.0;
        for (const propensity a : propensities) {
            total += a(x);
        }
        return total;
    }

    template <typename AddTransition>
    void internal_rates(const state &x, view<const state> D, AddTransition &&add_transition) const {
        for (idx reaction = 0; reaction < propensities.size(); ++reaction) {
            real a = propensities[reaction](x);
            if (!(a > 0.0)) {
                continue;
            }
            state y = product(x, reaction);
            if (std::find(D.begin(), D.end(), y) != D.end()) {
                add_transition(std::move(y), a);
            }
        }
    }

    template <typename AddTransition>
    void operator()(const state &x, AddTransition &&add_transition) const {
        for (idx reaction = 0; reaction < propensities.size(); ++reaction) {
            real a = propensities[reaction](x);
            if (a > 0.0) {
                add_transition(product(x, reaction), a);
            }
        }
    }
};

static_assert(rate_matrix_source<oregonator_rates, state>);

inline state oregonator_initial_state() {
    return {500, 1000, 2000};
}

inline idx oregonator_level(const state &x) {
    return static_cast<idx>((x[0] + x[1] + x[2]) / 2);
}

} // namespace subsweep::examples
