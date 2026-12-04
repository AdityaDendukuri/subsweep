#pragma once

#include "subsweep/cme/reaction_network.hpp"

namespace subsweep::examples {

// half the total count, which every Oregonator reaction changes by at most one
inline idx oregonator_level(const state<3> &x) {
    return static_cast<idx>((x[0] + x[1] + x[2]) / 2);
}

// Oregonator at y1 = 500, y2 = 1000, y3 = 2000
inline reaction_network<3, decltype(&oregonator_level)> oregonator() {
    real y1 = 500.0, y2 = 1000.0, y3 = 2000.0, mu1 = 2000.0, mu2 = 50000.0;
    real k1 = mu1 / y2;
    real k2 = mu2 / (y1 * y2);
    real k3 = (mu1 + mu2) / y1;
    real k4 = 2.0 * mu1 / (y1 * y1);
    real k5 = (mu1 + mu2) / y3;
    return {{reaction<3>{{1, -1, 0}, [=](const state<3> &x) { return k1 * x[1]; }},
             reaction<3>{{-1, -1, 0}, [=](const state<3> &x) { return k2 * x[0] * x[1]; }},
             reaction<3>{{1, 0, 1}, [=](const state<3> &x) { return k3 * x[0]; }},
             reaction<3>{
                 {-2, 0, 0},
                 [=](const state<3> &x) { return x[0] < 2 ? 0.0 : 0.5 * k4 * x[0] * (x[0] - 1); }},
             reaction<3>{{0, 1, -1}, [=](const state<3> &x) { return k5 * x[2]; }}},
            oregonator_level};
}

inline const state<3> oregonator_initial{500, 1000, 2000};

// five reactions; the level, half the total count, changes by at most one per reaction
inline auto oregonator_inline_level() {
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

static_assert(leveled_oracle<decltype(oregonator_inline_level()), state<3>>);

inline state<3> oregonator_initial_state() {
    return oregonator_initial;
}

} // namespace subsweep::examples
