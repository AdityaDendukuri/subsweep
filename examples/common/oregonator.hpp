// the Oregonator as a reaction network
#pragma once

#include <subsweep.hpp>

namespace subsweep::examples {

// five reactions; the level, half the total count, changes by at most one per reaction
inline auto oregonator() {
    auto level = [](const state<3> &x) { return (x[0] + x[1] + x[2]) / 2; };
    return reaction_network<3, decltype(level)>{
        {reaction<3>{{1, -1, 0}, [](const state<3> &x) { return 2.0 * x[1]; }},
         reaction<3>{{-1, -1, 0}, [](const state<3> &x) { return 0.1 * x[0] * x[1]; }},
         reaction<3>{{1, 0, 1}, [](const state<3> &x) { return 104.0 * x[0]; }},
         reaction<3>{{-2, 0, 0},
                     [](const state<3> &x) { return x[0] < 2 ? 0.0 : 0.008 * x[0] * (x[0] - 1); }},
         reaction<3>{{0, 1, -1}, [](const state<3> &x) { return 26.0 * x[2]; }}},
        level};
}

static_assert(leveled_oracle<decltype(oregonator()), state<3>>);

inline state<3> oregonator_initial_state() {
    return {500, 1000, 2000};
}

} // namespace subsweep::examples
