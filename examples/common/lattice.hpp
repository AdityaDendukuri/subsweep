#pragma once

#include <cmath>
#include <subsweep.hpp>

namespace subsweep::examples {

using site = counts;

inline int norm(const site &x) {
    return std::abs(x[0]) + std::abs(x[1]);
}

// Unit lattice steps with a drift toward the origin. States on the outer
// diamond are absorbing because they have no outgoing transitions.
struct lattice_rates {
    int radius;
    real drift;

    template <typename AddTransition>
    void operator()(const site &x, AddTransition &&add_transition) const {
        if (norm(x) >= radius) {
            return;
        }
        for (site y : {site{x[0] + 1, x[1]}, site{x[0] - 1, x[1]}, site{x[0], x[1] + 1},
                       site{x[0], x[1] - 1}}) {
            add_transition(std::move(y), norm(y) < norm(x) ? 1.0 + drift : 1.0);
        }
    }
};

static_assert(rate_oracle<lattice_rates, site>);

} // namespace subsweep::examples
