// the Oregonator as a reaction network
#pragma once

#include <subsweep.hpp>

namespace subsweep::examples {

using state = counts;

// five reactions; the level, half the total count, changes by at most one per reaction
inline auto oregonator() {
    return reaction_network{
        {reaction{{1, -1, 0}, [](const state &x) { return 2.0 * x[1]; }},
         reaction{{-1, -1, 0}, [](const state &x) { return 0.1 * x[0] * x[1]; }},
         reaction{{1, 0, 1}, [](const state &x) { return 104.0 * x[0]; }},
         reaction{{-2, 0, 0},
                  [](const state &x) { return x[0] < 2 ? 0.0 : 0.008 * x[0] * (x[0] - 1); }},
         reaction{{0, 1, -1}, [](const state &x) { return 26.0 * x[2]; }}},
        [](const state &x) { return (x[0] + x[1] + x[2]) / 2; }};
}

static_assert(leveled_oracle<decltype(oregonator()), state>);

inline state oregonator_initial_state() {
    return {500, 1000, 2000};
}

} // namespace subsweep::examples
