#pragma once

#include "subsweep/cme/reaction_network.hpp"
#include <cmath>

namespace subsweep::examples {

// the U count, which every toggle-switch reaction changes by at most one
inline idx u_count(const state<2> &x) {
    return static_cast<idx>(x[0]);
}

// genetic toggle switch with Hill repression at `scale`
inline reaction_network<2, decltype(&u_count)> toggle_switch(real scale) {
    real alpha = 20.0 * scale, beta = 400.0 * scale, K3 = std::pow(100.0 * scale, 3);
    return {{reaction<2>{{1, 0},
                         [=](const state<2> &x) {
                             return alpha + beta * K3 / (K3 + std::pow(real(x[1]), 3));
                         }},
             reaction<2>{{-1, 0}, [=](const state<2> &x) { return (1.0 + 0.1 / 1.1) * x[0]; }},
             reaction<2>{{0, 1},
                         [=](const state<2> &x) {
                             return alpha + beta * K3 / (K3 + std::pow(real(x[0]), 3));
                         }},
             reaction<2>{{0, -1}, [](const state<2> &x) { return real(x[1]); }}},
            u_count};
}

} // namespace subsweep::examples
